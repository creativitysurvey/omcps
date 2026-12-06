#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
aggregate_paper_tables.py —— 汇总 RQ1–RQ5 实验结果并输出论文 LaTeX 表与 pgfplots 坐标
======================================================================================
读取 `results/vllm_suite/` 下由 `run_rqs_vllm.sh` 产出的各目录 `results.json` / `runs.jsonl`，
自动生成：
  - Table 1 (RQ1 主对比，含全量与 Low/Mid/High 分层)
  - Table 2 (RQ2 单变量消融，全部相对 Full EL-MCTS 配对检验)
  - Figure 1 (RQ3 预算缩放与 Token Pareto 前沿 pgfplots 坐标 + 95% CI 误差棒)
  - Table 3 (RQ4 跨模型泛化)
  - Table 4 (RQ5 失败分类矩阵，自动取自 RQ1)

用法：
  python3 code/scripts/aggregate_paper_tables.py \
    --root results/vllm_suite --primary-tag qwen25-coder-32b
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from evaluate import bootstrap_ci, paired_compare, summarize_mechanism  # noqa: E402


def load_run_dir(d: Path) -> Optional[Dict[str, Any]]:
    res_p = d / "results.json"
    if res_p.exists():
        return json.loads(res_p.read_text(encoding="utf-8"))
    jl_p = d / "runs.jsonl"
    if jl_p.exists():
        rows = [json.loads(l) for l in jl_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        return {"runs": rows, "client": {}, "n_tasks": len({r["task_id"] for r in rows})}
    return None


def fmt_p(p: Optional[float]) -> str:
    if p is None:
        return "---"
    if p < 1e-4:
        return "$<10^{-4}$"
    return f"{p:.4f}"


def fmt_delta(pc: Dict[str, Any]) -> str:
    if not pc or not pc.get("tasks"):
        return "---"
    lo, hi = pc["ci95"]
    return f"{pc['mean_diff_pct']:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def vpr_ci_halfwidth_pct(rows: Sequence[Dict[str, Any]]) -> Tuple[float, float]:
    """Per-task mean VPR (%) and symmetric 95% bootstrap CI half-width (pp)."""
    by_task: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        by_task[r["task_id"]].append(100.0 if r.get("verified") else 0.0)
    if not by_task:
        return 0.0, 0.0
    xs = [sum(v) / len(v) for v in by_task.values()]
    mean = sum(xs) / len(xs)
    lo, hi = bootstrap_ci(xs)
    hw = max(mean - lo, hi - mean)
    return round(mean, 2), round(hw, 2)


def build_rq1_and_rq5(data: Dict[str, Any]) -> Tuple[List[str], List[str], Dict[str, Any]]:
    rows = data.get("runs", [])
    order = [
        ("one_shot", "One-Shot"),
        ("best_of_n", "Best-of-$N$"),
        ("iterative_repair", "Iterative-Repair"),
        ("random_hill_climb", "Random-Hill-Climb"),
        ("el_mcts", "\\textbf{EL-MCTS (Ours)}"),
    ]
    rq1_lines: List[str] = ["% --- Table 1: RQ1 Main Comparison ---"]
    rq5_lines: List[str] = ["% --- Table 4: RQ5 Failure Taxonomy ---"]
    summary: Dict[str, Any] = {"rq1": {}, "rq1_by_stratum": {}, "rq5": {}}

    for mech, label in order:
        m_rows = [r for r in rows if r["mechanism"] == mech]
        if not m_rows:
            continue
        s = summarize_mechanism(m_rows)
        pc = {} if mech == "iterative_repair" else paired_compare(rows, "iterative_repair", mech)
        delta_s = "---" if mech == "iterative_repair" else fmt_delta(pc)
        p_s = "---" if mech == "iterative_repair" else fmt_p(pc.get("sign_test_p"))
        tok_k = s["mean_tokens"] / 1000.0
        wall_s = f"{s['mean_wall_s']:.1f}s"
        if mech == "el_mcts":
            vpr_s = f"\\textbf{{{s['VPR_pct']:.1f}}}"
            delta_s = f"\\textbf{{{delta_s}}}"
        else:
            vpr_s = f"{s['VPR_pct']:.1f}"
        rq1_lines.append(
            f"{label} & {s['tasks']} & {s['runs']} & {vpr_s} & {delta_s} & {p_s} "
            f"& {s['mean_verifier_calls']:.1f} & {tok_k:.1f} & {wall_s} \\\\"
        )
        summary["rq1"][mech] = {"summary": s, "paired_vs_ir": pc}

        # Stratified breakdown
        for st in ("low", "mid", "high"):
            st_rows = [r for r in m_rows if r.get("complexity") == st]
            if st_rows:
                summary["rq1_by_stratum"].setdefault(st, {})[mech] = summarize_mechanism(st_rows)

        # RQ5 taxonomy (skip one_shot per Table 4 layout, or keep all)
        if mech != "one_shot":
            unv = [r for r in m_rows if not r.get("verified")]
            fc = Counter(r.get("failure_category", "failed") for r in unv)
            syn = fc.get("syntax", 0)
            typ = fc.get("type", 0)
            ent = fc.get("invariant_entry", 0)
            mnt = fc.get("invariant_maint", 0)
            pst = fc.get("postcondition", 0)
            ast_trm = fc.get("assertion", 0) + fc.get("termination", 0)
            tmo = fc.get("timeout", 0)
            lbl5 = "\\textbf{EL-MCTS}" if mech == "el_mcts" else label
            rq5_lines.append(
                f"{lbl5} & {syn} & {typ} & {ent} & {mnt} & {pst} & {ast_trm} & {tmo} \\\\"
            )
            summary["rq5"][mech] = dict(fc)

    return rq1_lines, rq5_lines, summary


def build_rq2(data: Dict[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
    rows = data.get("runs", [])
    order = [
        ("el_mcts", "\\textbf{EL-MCTS (Full)}"),
        ("mcts_uniform", "\\quad w/o UCB (\\texttt{MCTS-Uniform})"),
        ("el_mcts_no_loc", "\\quad w/o Error Localization"),
        ("el_mcts_no_pw", "\\quad w/o Progressive Widening"),
        ("el_mcts_raw_reward", "\\quad w/o Shaped Reward ($1/(1+E)$)"),
        ("el_mcts_no_joint", "\\quad w/o \\texttt{JointPatch} \\& \\texttt{Drop}"),
    ]
    lines = ["% --- Table 2: RQ2 Component Ablations ---"]
    out: Dict[str, Any] = {}
    for mech, label in order:
        m_rows = [r for r in rows if r["mechanism"] == mech]
        if not m_rows:
            continue
        s = summarize_mechanism(m_rows)
        pc = {} if mech == "el_mcts" else paired_compare(rows, "el_mcts", mech)
        delta_s = "---" if mech == "el_mcts" else fmt_delta(pc)
        p_s = "---" if mech == "el_mcts" else fmt_p(pc.get("sign_test_p"))
        lines.append(
            f"{label} & {s['VPR_pct']:.1f} & {delta_s} & {p_s} & {s['mean_max_depth']:.2f} "
            f"& {s['mean_verifier_calls']:.1f} & {s['mean_tokens']/1000.0:.1f} \\\\"
        )
        out[mech] = {"summary": s, "paired_vs_full": pc}
    return lines, out


def build_rq3(root: Path, primary_tag: str) -> Tuple[List[str], Dict[str, Any]]:
    budgets = [10, 25, 50, 100]
    mechs = ["el_mcts", "iterative_repair", "best_of_n"]
    left_coords: Dict[str, List[str]] = {m: [] for m in mechs}
    right_coords: Dict[str, List[str]] = {m: [] for m in mechs}
    out: Dict[str, Any] = {}

    for b in budgets:
        d = root / f"rq3_scaling_nmax{b}_{primary_tag}"
        data = load_run_dir(d)
        if not data:
            continue
        rows = data.get("runs", [])
        out[str(b)] = {}
        for m in mechs:
            m_rows = [r for r in rows if r["mechanism"] == m]
            if not m_rows:
                continue
            s = summarize_mechanism(m_rows)
            mean_vpr, hw = vpr_ci_halfwidth_pct(m_rows)
            tok_k = round(s["mean_tokens"] / 1000.0, 2)
            left_coords[m].append(f"({b}, {mean_vpr:.1f}) +- (0, {hw:.1f})")
            right_coords[m].append(f"({tok_k:.2f}, {mean_vpr:.1f})")
            out[str(b)][m] = {"VPR_pct": mean_vpr, "ci95_hw": hw, "tokens_k": tok_k, "summary": s}

    lines = ["% --- Figure 1: RQ3 pgfplots Coordinates ---"]
    for m in mechs:
        if left_coords[m]:
            lines.append(f"% Left (Budget vs VPR) {m}: {' '.join(left_coords[m])}")
            lines.append(f"% Right (Tokens_k vs VPR) {m}: {' '.join(right_coords[m])}")
    return lines, out


def build_rq4(root: Path) -> Tuple[List[str], Dict[str, Any]]:
    lines = ["% --- Table 3: RQ4 Cross-Model Generalization ---"]
    out: Dict[str, Any] = {}
    for d in sorted(root.glob("rq4_xmodel_*")):
        data = load_run_dir(d)
        if not data:
            continue
        rows = data.get("runs", [])
        if not rows:
            continue
        tag = d.name[len("rq4_xmodel_"):]
        model_id = (data.get("client") or {}).get("model") or tag
        bon = summarize_mechanism([r for r in rows if r["mechanism"] == "best_of_n"]) if any(r["mechanism"] == "best_of_n" for r in rows) else None
        ir = summarize_mechanism([r for r in rows if r["mechanism"] == "iterative_repair"]) if any(r["mechanism"] == "iterative_repair" for r in rows) else None
        el = summarize_mechanism([r for r in rows if r["mechanism"] == "el_mcts"]) if any(r["mechanism"] == "el_mcts" for r in rows) else None
        pc = paired_compare(rows, "iterative_repair", "el_mcts") if (ir and el) else {}

        bon_s = f"{bon['VPR_pct']:.1f}" if bon else "---"
        ir_s = f"{ir['VPR_pct']:.1f}" if ir else "---"
        el_s = f"\\textbf{{{el['VPR_pct']:.1f}}}" if el else "---"
        tok_s = f"{ir['mean_tokens']/1000:.1f}k / {el['mean_tokens']/1000:.1f}k" if (ir and el) else "---"
        esc_id = model_id.replace("_", "\\_")
        lines.append(
            f"\\texttt{{{esc_id}}} & {bon_s} & {ir_s} & {el_s} & {fmt_delta(pc)} & {fmt_p(pc.get('sign_test_p'))} & {tok_s} \\\\"
        )
        out[tag] = {"model": model_id, "best_of_n": bon, "iterative_repair": ir, "el_mcts": el, "paired": pc}
    return lines, out


def main() -> int:
    ap = argparse.ArgumentParser(description="Aggregate RQ1-RQ5 results into LaTeX tables and JSON.")
    ap.add_argument("--root", required=True, help="Directory containing rq1_*, rq2_*, rq3_*, rq4_* folders")
    ap.add_argument("--primary-tag", required=True, help="MODEL_TAG used for RQ1/RQ2/RQ3")
    ap.add_argument("--out-prefix", default=None, help="Output prefix (default: <root>/paper_tables)")
    a = ap.parse_args()

    root = Path(a.root)
    prefix = Path(a.out_prefix) if a.out_prefix else (root / "paper_tables")
    summary: Dict[str, Any] = {"root": str(root), "primary_tag": a.primary_tag}
    blocks: List[str] = []

    rq1_data = load_run_dir(root / f"rq1_loop_block_{a.primary_tag}")
    if rq1_data:
        rq1_l, rq5_l, rq1_s = build_rq1_and_rq5(rq1_data)
        blocks.extend(rq1_l + [""] + rq5_l + [""])
        summary.update(rq1_s)

    rq2_data = load_run_dir(root / f"rq2_ablation_{a.primary_tag}")
    if rq2_data:
        rq2_l, rq2_s = build_rq2(rq2_data)
        blocks.extend(rq2_l + [""])
        summary["rq2"] = rq2_s

    rq3_l, rq3_s = build_rq3(root, a.primary_tag)
    if rq3_s:
        blocks.extend(rq3_l + [""])
        summary["rq3"] = rq3_s

    rq4_l, rq4_s = build_rq4(root)
    if rq4_s:
        blocks.extend(rq4_l + [""])
        summary["rq4"] = rq4_s

    tex_path = Path(f"{prefix}.tex")
    json_path = Path(f"{prefix}.json")
    tex_path.write_text("\n".join(blocks) + "\n", encoding="utf-8")
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(blocks))
    print(f"\nSaved: {tex_path} and {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
