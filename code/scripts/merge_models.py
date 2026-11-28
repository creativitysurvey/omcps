#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
merge_models.py —— 跨模型汇总(实验 4)
=====================================
以后加 OpenAI / Anthropic / 别家模型时,每个模型跑一个 `results/model-<名字>/`,
然后本脚本把所有模型合并成一张表。

做三件事:
  1. 按 (提供商, 模型, 机制) 汇总 VPR / token / 验证调用
  2. **每个模型内部**做配对比较(MCTS − 朴素),看优势是否同号
  3. 输出跨模型对照表:同一个差值是稳定存在,还是只在某个模型上出现

去重:同一 (任务, 机制, seed, 模型) 只算一次,避免目录重叠导致重复计数。

用法:
  python3 merge_models.py --root results
  python3 merge_models.py --root results --out results/model_summary
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


def read_all(root: Path, include: str = "*") -> Tuple[List[Dict[str, Any]], List[str], int]:
    """按**目录**分组读取,并丢弃"根本没调到模型"的坏记录。

    两个坑(都踩过):
      1. 不能跨目录去重 —— 不同实验用同一批题、同样的 seed,去重会把它们合并成一条;
         之前因此把失败的旧实验和成功的实验合并,44.9% 被算成 1.85%。
      2. 余额不足/SSL 失败时留下的记录 token=0、验证=0,那不是"机制失败",
         是基础设施失败,必须排除并单独计数。
    """
    rows: List[Dict[str, Any]] = []
    dirs: List[str] = []
    dropped = 0
    for f in sorted(glob.glob(str(root / "**" / "runs.jsonl"), recursive=True)):
        d = os.path.dirname(f)
        if not re.search(include.replace("*", ".*"), os.path.basename(d)) and include != "*":
            continue
        seen = set()
        dirs.append(d)
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = (r["task_id"], r["mechanism"], r.get("seed"))
                if key in seen:
                    continue
                seen.add(key)
                if r.get("prompt_tokens", 0) == 0 and r.get("completion_tokens", 0) == 0 \
                        and r.get("verifier_calls", 0) == 0:
                    dropped += 1
                    continue
                r["_dir"] = d
                rows.append(r)
    return rows, dirs, dropped


def boot_ci(xs: Sequence[float], n_boot: int = 4000, alpha: float = 0.05,
            seed: int = 0) -> Tuple[float, float]:
    if not xs:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(xs)
    means = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return (means[int(alpha / 2 * n_boot)], means[int((1 - alpha / 2) * n_boot) - 1])


def paired(rows: Sequence[Dict[str, Any]], a: str, b: str) -> Dict[str, Any]:
    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        per[r["task_id"]][r["mechanism"]].append(1.0 if r["verified"] else 0.0)
    diffs, wins, loses, ties = [], 0, 0, 0
    for m in per.values():
        if a in m and b in m:
            d = sum(m[b]) / len(m[b]) - sum(m[a]) / len(m[a])
            diffs.append(d)
            wins += d > 1e-9
            loses += d < -1e-9
            ties += abs(d) <= 1e-9
    if not diffs:
        return {"tasks": 0}
    lo, hi = boot_ci(diffs)
    return {"tasks": len(diffs), "diff_pct": round(100 * sum(diffs) / len(diffs), 2),
            "ci_low": round(100 * lo, 2), "ci_high": round(100 * hi, 2),
            "sig": bool(lo > 0 or hi < 0), "wins": wins, "loses": loses, "ties": ties}


def agg(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows) or 1
    v = [1.0 if r["verified"] else 0.0 for r in rows]
    return {"runs": len(rows), "tasks": len({r["task_id"] for r in rows}),
            "VPR_pct": round(100 * sum(v) / n, 2),
            "mean_tokens": round(sum(r["prompt_tokens"] + r["completion_tokens"] for r in rows) / n, 1),
            "mean_verifier_calls": round(sum(r["verifier_calls"] for r in rows) / n, 2)}


def main() -> int:
    ap = argparse.ArgumentParser(description="跨模型汇总")
    ap.add_argument("--root", default="results")
    ap.add_argument("--out", default="results/model_summary")
    ap.add_argument("--a", default="naive_refine")
    ap.add_argument("--b", default="omcps_mcts")
    ap.add_argument("--include", default="*",
                    help="只读目录名匹配此模式的 runs.jsonl,例如 'model-*'")
    args = ap.parse_args()

    rows, dirs, dropped = read_all(Path(args.root), args.include)
    if not rows:
        print(f"{args.root} 下没有 runs.jsonl")
        return 1

    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[(r.get("backend", "") or "unknown", r.get("model", "") or "unknown")].append(r)

    L = ["# 跨模型汇总(实验 4)\n"]
    L.append(f"- 总运行数:**{len(rows)}**")
    L.append(f"- 模型数:**{len(groups)}**")
    L.append(f"- 配对:`{args.b}` − `{args.a}`")
    L.append(f"- 读取目录:{len(dirs)} 个")
    if dropped:
        L.append(f"- 已丢弃 {dropped} 条基础设施失败记录(token=0 且 验证=0)")
    L.append("")

    L.append("## 1. 各模型 × 机制\n")
    L.append("| 提供商 | 模型 | 机制 | VPR | 运行 | 任务 | 平均 token | 验证调用 |")
    L.append("|---|---|---|---|---|---|---|---|")
    table_rows: List[Dict[str, Any]] = []
    for (backend, model), sub in sorted(groups.items()):
        for mech in sorted({r["mechanism"] for r in sub}):
            g = agg([r for r in sub if r["mechanism"] == mech])
            table_rows.append({"backend": backend, "model": model, "mechanism": mech, **g})
            L.append(f"| {backend} | {model} | {mech} | {g['VPR_pct']}% | {g['runs']} | "
                     f"{g['tasks']} | {g['mean_tokens']} | {g['mean_verifier_calls']} |")

    L.append("\n## 2. 每个模型内部的配对比较\n")
    L.append("| 提供商 | 模型 | 任务 | 差值 | 95% CI | 显著 | 胜/负/平 |")
    L.append("|---|---|---|---|---|---|---|")
    pair_rows: List[Dict[str, Any]] = []
    for (backend, model), sub in sorted(groups.items()):
        p = paired(sub, args.a, args.b)
        if not p.get("tasks"):
            L.append(f"| {backend} | {model} | 0 | — | — | — | — |")
            continue
        pair_rows.append({"backend": backend, "model": model, **p})
        L.append(f"| {backend} | {model} | {p['tasks']} | {p['diff_pct']:+.2f} pp | "
                 f"[{p['ci_low']:.2f}, {p['ci_high']:.2f}] | "
                 f"{'是' if p['sig'] else '否'} | {p['wins']}/{p['loses']}/{p['ties']} |")

    L.append("\n## 3. 结论该怎么写\n")
    if len(pair_rows) < 2:
        L.append("**只有一个模型,还不能做跨模型结论。** 要支持"
                 "『结论不依赖特定模型』,至少需要两个不同提供商的模型。")
    else:
        signs = [1 if r["diff_pct"] > 0 else (-1 if r["diff_pct"] < 0 else 0) for r in pair_rows]
        pos = sum(1 for s in signs if s > 0)
        neg = sum(1 for s in signs if s < 0)
        if pos == len(signs) or neg == len(signs):
            L.append(f"所有 {len(signs)} 个模型上差值**同号**"
                     f"({'均为正' if pos else '均为负'}),方向上支持结论不依赖特定模型。")
        else:
            L.append(f"{pos} 个模型为正、{neg} 个为负:**方向不一致**,"
                     "不能声称结论模型无关。")
        L.append("\n注意:同号不等于显著。请看每个模型的 95% CI 是否排除 0。")

    L.append("\n## 4. 怎么加新模型\n")
    L.append("```bash")
    L.append("export OPENAI_API_KEY=...            # 或 ANTHROPIC_API_KEY")
    L.append("python3 evaluate.py --stratum high --limit 10 --seeds 2 --nmax 25 \\")
    L.append("  --backend openai --model gpt-4o-mini \\")
    L.append("  --dafny $OMCPS_DAFNY --out-dir results/model-gpt-4o-mini")
    L.append("python3 merge_models.py --root results")
    L.append("```")

    text = "\n".join(L) + "\n"
    print(text)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text(text, encoding="utf-8")
    with out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table_rows[0].keys()))
        w.writeheader()
        w.writerows(table_rows)
    print(f"已保存:{out.with_suffix('.md')} 与 {out.with_suffix('.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
