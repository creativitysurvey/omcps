#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
merge_results.py —— 把多个分层的运行合并成一张论文级表
=====================================================
读取一个 run 目录下所有 `*/runs.jsonl`(low / mid / high),
按分层聚合,并做跨分层的配对比较。

输出:
  merged_report.md   人读报告
  merged.json        机读数据
  merged_runs.csv    所有运行合并后的明细

用法:
  python3 merge_results.py --root results/run-20261017-193000
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ORDER = ["low", "mid", "high", "unknown"]


def read_runs(root: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for p in sorted(root.glob("*/runs.jsonl")):
        with p.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    return rows


def bootstrap_ci(xs: Sequence[float], n_boot: int = 4000, alpha: float = 0.05,
                 seed: int = 0) -> Tuple[float, float]:
    if not xs:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(xs)
    means = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return (round(means[int(alpha / 2 * n_boot)], 4),
            round(means[int((1 - alpha / 2) * n_boot) - 1], 4))


def agg(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows) or 1
    vprs = [1.0 if r["verified"] else 0.0 for r in rows]
    valid = [r for r in rows if r.get("outcome") != "unverifiable"]
    return {
        "runs": len(rows),
        "tasks": len({r["task_id"] for r in rows}),
        "VPR_pct": round(100 * sum(vprs) / n, 2),
        "VPR_std": round(statistics.pstdev(vprs), 4) if len(vprs) > 1 else 0.0,
        "VPR_excl_unverifiable_pct": (
            round(100 * sum(1 for r in valid if r["verified"]) / len(valid), 2)
            if valid else None),
        "mean_verifier_calls": round(sum(r["verifier_calls"] for r in rows) / n, 2),
        "mean_llm_calls": round(sum(r["llm_calls"] for r in rows) / n, 2),
        "mean_tokens": round(sum(r["prompt_tokens"] + r["completion_tokens"] for r in rows) / n, 1),
        "outcomes": dict(Counter(r.get("outcome", "failed") for r in rows)),
    }


def paired(rows: Sequence[Dict[str, Any]], a: str = "naive_refine",
           b: str = "omcps_mcts") -> Dict[str, Any]:
    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        per[r["task_id"]][r["mechanism"]].append(1.0 if r["verified"] else 0.0)
    diffs, wins, losses, ties = [], 0, 0, 0
    for m in per.values():
        if a not in m or b not in m:
            continue
        d = sum(m[b]) / len(m[b]) - sum(m[a]) / len(m[a])
        diffs.append(d)
        wins += d > 1e-9
        losses += d < -1e-9
        ties += abs(d) <= 1e-9
    if not diffs:
        return {"tasks": 0}
    lo, hi = bootstrap_ci(diffs)
    return {"tasks": len(diffs),
            "mean_diff_pct": round(100 * sum(diffs) / len(diffs), 2),
            "ci95": [round(100 * lo, 2), round(100 * hi, 2)],
            "ci_excludes_zero": bool(lo > 0 or hi < 0),
            "wins": wins, "losses": losses, "ties": ties}


def main() -> int:
    ap = argparse.ArgumentParser(description="合并分层结果")
    ap.add_argument("--root", required=True)
    a = ap.parse_args()
    root = Path(a.root)

    rows = read_runs(root)
    if not rows:
        print(f"在 {root} 下没有找到任何 runs.jsonl", flush=True)
        return 1

    by_stratum: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_stratum[r.get("complexity", "unknown")].append(r)
    strata = [s for s in ORDER if s in by_stratum]
    mechs = sorted({r["mechanism"] for r in rows})

    L: List[str] = []
    L.append("# OMCPS 合并报告(跨分层)\n")
    L.append(f"- 运行总数:**{len(rows)}**")
    L.append(f"- 任务数:**{len({r['task_id'] for r in rows})}**")
    L.append(f"- 机制:`{', '.join(mechs)}`")
    L.append(f"- 根目录:`{root}`\n")

    L.append("## 1. 分机制 × 分层\n")
    L.append("| 分层 | 机制 | 运行 | 任务 | VPR | 标准差 | 排除超时 VPR | 验证调用 | LLM 调用 | token |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    table: Dict[str, Dict[str, Any]] = {}
    for s in strata:
        for m in mechs:
            sub = [r for r in by_stratum[s] if r["mechanism"] == m]
            if not sub:
                continue
            g = agg(sub)
            table[f"{s}/{m}"] = g
            L.append(f"| {s} | {m} | {g['runs']} | {g['tasks']} | {g['VPR_pct']}% | "
                     f"{g['VPR_std']} | {g['VPR_excl_unverifiable_pct']} | "
                     f"{g['mean_verifier_calls']} | {g['mean_llm_calls']} | {g['mean_tokens']} |")

    L.append("\n## 2. 配对比较(按分层)\n")
    L.append("| 分层 | 任务 | 平均差(OMCPS−naive) | 95% CI | 显著 | 胜/负/平 |")
    L.append("|---|---|---|---|---|---|")
    pair_all: Dict[str, Any] = {}
    for s in strata:
        p = paired(by_stratum[s])
        if not p.get("tasks"):
            continue
        pair_all[s] = p
        L.append(f"| {s} | {p['tasks']} | {p['mean_diff_pct']:+.2f} 个百分点 | "
                 f"[{p['ci95'][0]:.2f}, {p['ci95'][1]:.2f}] | "
                 f"{'是' if p['ci_excludes_zero'] else '否'} | "
                 f"{p['wins']}/{p['losses']}/{p['ties']} |")

    overall = paired(rows)
    if overall.get("tasks"):
        L.append(f"\n**全体合并**:{overall['tasks']} 个任务,"
                 f"平均差 **{overall['mean_diff_pct']:+.2f} 个百分点**,"
                 f"95% CI `[{overall['ci95'][0]:.2f}, {overall['ci95'][1]:.2f}]`,"
                 f"{'显著' if overall['ci_excludes_zero'] else '**不显著**'};"
                 f"胜/负/平 = {overall['wins']}/{overall['losses']}/{overall['ties']}。")

    L.append("\n## 3. 结论\n")
    if not overall.get("tasks"):
        L.append("任务不足,无法比较。")
    elif not overall["ci_excludes_zero"]:
        L.append("合并后 95% CI 包含 0:**在本样本量下无法声称两种机制存在差异**。")
    elif overall["mean_diff_pct"] > 0:
        L.append(f"合并后 OMCPS 的 VPR 高 {overall['mean_diff_pct']:+.2f} 个百分点,"
                 "且 95% CI 排除 0:支持'搜索在复杂证明空间中有优势'。")
    else:
        L.append(f"合并后 OMCPS 的 VPR 低 {overall['mean_diff_pct']:+.2f} 个百分点,"
                 "且 95% CI 排除 0:不支持'搜索更优'。")

    L.append("\n## 4. 结果分布\n")
    L.append("| 分层 | 机制 | verified | failed | unverifiable | error |")
    L.append("|---|---|---|---|---|---|")
    for s in strata:
        for m in mechs:
            sub = [r for r in by_stratum[s] if r["mechanism"] == m]
            if not sub:
                continue
            o = dict(Counter(r.get("outcome", "failed") for r in sub))
            L.append(f"| {s} | {m} | {o.get('verified', 0)} | {o.get('failed', 0)} | "
                     f"{o.get('unverifiable', 0)} | {o.get('error', 0)} |")

    L.append("\n## 5. 限制\n")
    for x in [
        "槽位数由 ground_truth 给定(系统预先知道需要几条不变式),比论文宽松。",
        "骨架只处理单行不变式;跨行不变式解析不到。",
        "unverifiable = 验证器超时,已单列;它压低原始 VPR,但不代表机制失败。",
        "样本量有限,CI 宽度请与点估计一起引用。",
    ]:
        L.append(f"- {x}")

    (root / "merged_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (root / "merged.json").write_text(json.dumps(
        {"runs": len(rows), "by_stratum": table, "paired": pair_all,
         "overall": overall}, ensure_ascii=False, indent=2), encoding="utf-8")

    with (root / "merged_runs.csv").open("w", newline="", encoding="utf-8") as fh:
        cols = ["task_id", "complexity", "mechanism", "seed", "verified", "outcome",
                "n_slots", "matched_reference", "verifier_calls", "llm_calls",
                "prompt_tokens", "completion_tokens", "wall_s"]
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print(f"合并 {len(rows)} 次运行 → {root/'merged_report.md'}")
    if overall.get("tasks"):
        print(f"全体配对差 {overall['mean_diff_pct']:+.2f} pp, "
              f"CI [{overall['ci95'][0]:.2f}, {overall['ci95'][1]:.2f}], "
              f"{'显著' if overall['ci_excludes_zero'] else '不显著'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
