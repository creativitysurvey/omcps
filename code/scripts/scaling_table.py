#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scaling_table.py —— 把实验 2(预算扫描)汇总成一张表
===================================================
读取 results/scaling-*/runs.jsonl,按 Nmax 汇总:

  | Nmax | 机制 | VPR | 95% CI | 平均 token | 平均验证调用 |

同时输出配对差(OMCPS − 朴素)随预算的变化,并保存 CSV。

用法:
  python3 scaling_table.py --root results
  python3 scaling_table.py --root results --out results/scaling_summary
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


def read_runs(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def boot_ci(xs: Sequence[float], n_boot: int = 4000, alpha: float = 0.05,
            seed: int = 0) -> Tuple[float, float]:
    if not xs:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(xs)
    means = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return (means[int(alpha / 2 * n_boot)], means[int((1 - alpha / 2) * n_boot) - 1])


def paired(rows: Sequence[Dict[str, Any]], a="naive_refine", b="omcps_mcts"):
    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        per[r["task_id"]][r["mechanism"]].append(1.0 if r["verified"] else 0.0)
    diffs = []
    for m in per.values():
        if a in m and b in m:
            diffs.append(sum(m[b]) / len(m[b]) - sum(m[a]) / len(m[a]))
    if not diffs:
        return None
    lo, hi = boot_ci(diffs)
    return {"tasks": len(diffs), "diff": 100 * sum(diffs) / len(diffs),
            "lo": 100 * lo, "hi": 100 * hi,
            "sig": lo > 0 or hi < 0}


def main() -> int:
    ap = argparse.ArgumentParser(description="实验 2 预算扫描汇总")
    ap.add_argument("--root", default="results")
    ap.add_argument("--out", default="results/scaling_summary")
    a = ap.parse_args()

    dirs = []
    for d in glob.glob(os.path.join(a.root, "scaling-*")):
        m = re.search(r"scaling-(\d+)$", d)
        if m and os.path.isfile(os.path.join(d, "runs.jsonl")):
            dirs.append((int(m.group(1)), Path(d)))
    if not dirs:
        print(f"在 {a.root} 下没找到 scaling-* 目录")
        return 1
    dirs.sort()

    table: List[Dict[str, Any]] = []
    paired_rows: List[Dict[str, Any]] = []
    for nmax, d in dirs:
        rows = read_runs(d / "runs.jsonl")
        if not rows:
            continue
        mechs = sorted({r["mechanism"] for r in rows})
        tasks = len({r["task_id"] for r in rows})
        seeds = max((r.get("seed", 0) for r in rows), default=0) + 1
        # 完整性:应有 = 任务数 × 重复数 × 机制数
        expected = tasks * seeds * len(mechs)
        complete = len(rows) >= expected
        for m in mechs:
            sub = [r for r in rows if r["mechanism"] == m]
            vprs = [1.0 if r["verified"] else 0.0 for r in sub]
            lo, hi = boot_ci(vprs)
            table.append({
                "nmax": nmax, "mechanism": m, "runs": len(sub), "tasks": tasks,
                "expected_runs": expected,
                "complete": "是" if complete else f"否({len(rows)}/{expected})",
                "VPR_pct": round(100 * sum(vprs) / len(vprs), 2),
                "CI_low": round(100 * lo, 2), "CI_high": round(100 * hi, 2),
                "mean_tokens": round(sum(r["prompt_tokens"] + r["completion_tokens"]
                                         for r in sub) / len(sub), 1),
                "mean_verifier_calls": round(sum(r["verifier_calls"] for r in sub) / len(sub), 2),
            })
        p = paired(rows)
        if p:
            paired_rows.append({"nmax": nmax, "complete": complete, **p})

    if not table:
        print("没有可汇总的数据")
        return 1

    L = ["# 实验 2:预算扫描结果\n"]
    L.append("> ⚠️ **只有标『完整=是』的行才能当结论。** 不完整的行是跑到一半的状态,"
             "数字会随后续运行变化。\n")
    L.append("| Nmax | 机制 | 完整 | VPR | 95% CI | 平均 token | 平均验证调用 | 运行数 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in table:
        L.append(f"| {r['nmax']} | {r['mechanism']} | {r['complete']} | {r['VPR_pct']}% | "
                 f"[{r['CI_low']}, {r['CI_high']}] | {r['mean_tokens']} | "
                 f"{r['mean_verifier_calls']} | {r['runs']} |")

    L.append("\n## 配对差随预算的变化(OMCPS − 朴素)\n")
    L.append("| Nmax | 完整 | 任务数 | 差值 | 95% CI | 显著 |")
    L.append("|---|---|---|---|---|---|")
    for r in paired_rows:
        L.append(f"| {r['nmax']} | {'是' if r['complete'] else '**否**'} | {r['tasks']} | "
                 f"{r['diff']:+.2f} pp | [{r['lo']:.2f}, {r['hi']:.2f}] | "
                 f"{'是' if r['sig'] else '否'} |")

    incomplete = [r["nmax"] for r in paired_rows if not r["complete"]]
    if incomplete:
        L.append(f"\n> 未完成档位:{incomplete}。这些数字**不能引用**。")

    text = "\n".join(L) + "\n"
    print(text)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text(text, encoding="utf-8")
    with out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)
    print(f"已保存:{out.with_suffix('.md')} 和 {out.with_suffix('.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
