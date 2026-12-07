#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate.py —— OMCPS 正式测评程序(可当论文证据)
================================================
与 runner_bench.py 的区别:那个是"跑一次看看",这个是**能出证据的正式测评**。

它做六件事:
  1. **重复**:每个 (任务, 机制) 跑 `--seeds` 次,报均值 ± 标准差,而不是单次数字
  2. **分层**:按不变式条数分 low / mid / high,分别统计
  3. **配对比较**:同一任务上两种机制的差,做 bootstrap 置信区间与胜负计数
  4. **三态判定**:verified / failed / **unverifiable(验证器超时,不是失败)**
  5. **成本**:按 token 与单价折算美元(单价需你填,不猜)
  6. **可审计**:每次运行进 runs.jsonl、原始转录进 transcript.jsonl、Dafny 证据在 artifacts/

输出(默认 results/run-<时间>/):
  report.md      人读的报告(表格 + 结论 + 限制)
  results.json   机读的完整结果
  runs.csv       每次运行一行,便于自己用 Excel/R 再算
  runs.jsonl     断点续跑用的日志(也是审计轨迹)

用法:
  # 冒烟(不花钱,用离线夹具)
  python3 evaluate.py --stratum low --limit 2 --seeds 2 \
    --backend offline-fixture --fixture fixtures/offline_demo.json

  # 正式(需要真 key)
  python3 evaluate.py --stratum low --limit 10 --seeds 3 \
    --price-in 0.27 --price-out 1.10 --dafny /path/to/dafny

  # 高难度子集
  python3 evaluate.py --stratum high --limit 10 --seeds 3 --dafny /path/to/dafny
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dafny_engine import DafnyUnavailable, DafnyVerifier                 # noqa: E402
from dafnybench import load                                             # noqa: E402
from llm_client import LLMClient, Transcript                            # noqa: E402
from runner_bench import BenchRun, ModelCallFailed, run_task             # noqa: E402

STRATA: Dict[str, Tuple[int, int]] = {
    "low": (1, 2),
    "mid": (3, 4),
    "high": (5, 10),
    "all": (1, 10),
}


# ---------------------------------------------------------------------------
# 断点续跑
# ---------------------------------------------------------------------------

def load_done(path: Path) -> set:
    done = set()
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            done.add((r["task_id"], r["mechanism"], r["seed"]))
    return done


def append_run(path: Path, run: BenchRun, seed: int) -> None:
    row = asdict(run)
    row["seed"] = seed
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# 统计
# ---------------------------------------------------------------------------

def bootstrap_ci(xs: Sequence[float], n_boot: int = 4000, alpha: float = 0.05,
                 seed: int = 0) -> Tuple[float, float]:
    """均值差的分位数 bootstrap 置信区间。样本少时比正态近似稳。"""
    if not xs:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(xs)
    means = []
    for _ in range(n_boot):
        means.append(sum(xs[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = means[int(alpha / 2 * n_boot)]
    hi = means[int((1 - alpha / 2) * n_boot) - 1]
    return (round(lo, 4), round(hi, 4))


def exact_sign_test_pvalue(wins: int, losses: int) -> float:
    """Exact two-sided binomial sign-test p-value over discordant paired tasks."""
    import math
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return round(min(1.0, 2.0 * tail), 6)


def summarize_mechanism(
    rows: Sequence[Dict[str, Any]], price_in: float = 0.0, price_out: float = 0.0,
) -> Dict[str, Any]:
    n = len(rows) or 1
    vprs = [1.0 if r["verified"] else 0.0 for r in rows]
    outcomes = Counter(r.get("outcome", "failed") for r in rows)
    fail_cats = Counter(
        r.get("failure_category", "failed") for r in rows if not r.get("verified")
    )
    valid = [r for r in rows if r.get("outcome") != "unverifiable"]
    vpr_excl = (sum(1 for r in valid if r["verified"]) / len(valid)) if valid else None
    p_tok = sum(r.get("prompt_tokens", 0) for r in rows)
    c_tok = sum(r.get("completion_tokens", 0) for r in rows)
    mean_usd = None
    if price_in or price_out:
        mean_usd = round((p_tok / 1e6 * price_in + c_tok / 1e6 * price_out) / n, 6)
    return {
        "runs": len(rows),
        "tasks": len({r["task_id"] for r in rows}),
        "VPR": round(sum(vprs) / n, 4),
        "VPR_pct": round(100 * sum(vprs) / n, 2),
        "VPR_std": round(statistics.pstdev(vprs), 4) if len(vprs) > 1 else 0.0,
        "VPR_excl_unverifiable": round(vpr_excl, 4) if vpr_excl is not None else None,
        "mean_verifier_calls": round(sum(r["verifier_calls"] for r in rows) / n, 2),
        "mean_llm_calls": round(sum(r["llm_calls"] for r in rows) / n, 2),
        "mean_tokens": round((p_tok + c_tok) / n, 1),
        "mean_wall_s": round(sum(r.get("wall_s", 0.0) for r in rows) / n, 2),
        "mean_max_depth": round(sum(r.get("max_tree_depth", 0) for r in rows) / n, 2),
        "mean_usd": mean_usd,
        "outcomes": dict(outcomes),
        "failure_categories": dict(fail_cats),
    }


def paired_compare(rows: Sequence[Dict[str, Any]], a: str = "iterative_repair",
                   b: str = "el_mcts") -> Dict[str, Any]:
    """按任务配对:先对每个任务把 seeds 平均,再比较两种机制。"""
    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        per[r["task_id"]][r["mechanism"]].append(1.0 if r["verified"] else 0.0)
    diffs, wins, losses, ties = [], 0, 0, 0
    for tid, m in per.items():
        if a not in m or b not in m:
            continue
        va = sum(m[a]) / len(m[a])
        vb = sum(m[b]) / len(m[b])
        d = vb - va
        diffs.append(d)
        if d > 1e-9:
            wins += 1
        elif d < -1e-9:
            losses += 1
        else:
            ties += 1
    if not diffs:
        return {"tasks": 0}
    mean_d = sum(diffs) / len(diffs)
    lo, hi = bootstrap_ci(diffs)
    pval = exact_sign_test_pvalue(wins, losses)
    return {
        "tasks": len(diffs),
        "a": a, "b": b,
        "mean_diff": round(mean_d, 4),
        "mean_diff_pct": round(100 * mean_d, 2),
        "ci95": [round(100 * lo, 2), round(100 * hi, 2)],
        "ci_excludes_zero": bool(lo > 0 or hi < 0),
        "sign_test_p": pval,
        "wins_b": wins, "losses_b": losses, "ties": ties,
        "note": "diff = VPR(b) - VPR(a), averaged over seeds per task then paired",
    }


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------

def render_report(ctx: Dict[str, Any]) -> str:
    L: List[str] = []
    c = ctx["client"]
    L.append("# Verification-Guided Proof Synthesis Evaluation Report\n")
    L.append(f"- Time: `{ctx['started_at']}`")
    L.append(f"- Mode: `{ctx.get('mode', 'loop_block')}`")
    L.append(f"- Model: `{c.get('backend')}` / `{c.get('model')}` (temperature=`{c.get('temperature')}`)")
    L.append(f"- **is_real_model = {c.get('is_real_model')}**"
             + ("" if c.get("is_real_model") else "  ← **Not a real model; do not cite as empirical evidence**"))
    L.append(f"- Dafny: `{ctx['dafny_version']}`")
    L.append(f"- Dataset: stratum=`{ctx['stratum']}`, tasks={ctx['n_tasks']}, "
             f"seeds={ctx['seeds']}, Nmax={ctx['nmax']}, Lmax={ctx['lmax']}")
    L.append(f"- Total wall-clock: {ctx['wall_seconds']} s\n")

    L.append("## 1. Mechanism Summary\n")
    L.append("| Mechanism | Tasks | Runs | VPR (%) | Verif. Calls | LLM Calls | Tokens | Wall (s) | Max Depth | Mean USD |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for mech, s in ctx["by_mechanism"].items():
        usd_str = f"${s['mean_usd']:.5f}" if s.get("mean_usd") is not None else "—"
        L.append(
            f"| {mech} | {s['tasks']} | {s['runs']} | {s['VPR_pct']:.2f}% | "
            f"{s['mean_verifier_calls']:.2f} | {s['mean_llm_calls']:.2f} | "
            f"{s['mean_tokens']:.0f} | {s['mean_wall_s']:.2f} | "
            f"{s['mean_max_depth']:.2f} | {usd_str} |"
        )

    pc = ctx["paired"]
    L.append(f"\n## 2. Paired Comparison (`{pc.get('b')}` − `{pc.get('a')}`)\n")
    if pc.get("tasks", 0) == 0:
        L.append("Insufficient paired tasks.")
    else:
        L.append(f"- Paired tasks: **{pc['tasks']}**")
        L.append(f"- Mean difference: **{pc['mean_diff_pct']:+.2f} pp**")
        L.append(f"- 95% bootstrap CI: `[{pc['ci95'][0]}, {pc['ci95'][1]}]`")
        L.append(f"- CI excludes 0: **{'Yes' if pc['ci_excludes_zero'] else 'No'}**")
        L.append(f"- Exact sign-test $p$-value: `{pc.get('sign_test_p')}`")
        L.append(f"- Task W/L/T (`{pc.get('b')}`): **{pc['wins_b']} / {pc['losses_b']} / {pc['ties']}**")

    L.append("\n## 3. Outcomes & Failure Taxonomy\n")
    L.append("| Mechanism | verified | failed | unverifiable | error | Failure Categories |")
    L.append("|---|---:|---:|---:|---:|---|")
    for mech, s in ctx["by_mechanism"].items():
        o = s["outcomes"]
        fc = ", ".join(f"{k}:{v}" for k, v in sorted(s.get("failure_categories", {}).items())) or "—"
        L.append(f"| {mech} | {o.get('verified', 0)} | {o.get('failed', 0)} | "
                 f"{o.get('unverifiable', 0)} | {o.get('error', 0)} | {fc} |")

    L.append("\n## 4. Total Cost\n")
    cost = ctx["cost"]
    if cost["total_usd"] is None:
        L.append(f"- Total tokens: {cost['total_tokens']} (prompt {cost['prompt_tokens']} / completion {cost['completion_tokens']})")
        L.append("- USD cost not estimated (pass `--price-in` and `--price-out`).")
    else:
        L.append(f"- Total tokens: {cost['total_tokens']} (prompt {cost['prompt_tokens']} / completion {cost['completion_tokens']})")
        L.append(f"- Estimated cost: **${cost['total_usd']}** (`{cost['price_in']} / {cost['price_out']}` USD per 1M tokens)")

    L.append("\n## 5. Summary\n")
    L.append(ctx["conclusion"])

    L.append("\n## 6. Reproduce\n")
    L.append("```bash")
    L.append(ctx["reproduce"])
    L.append("```")
    return "\n".join(L) + "\n"


def make_conclusion(ctx: Dict[str, Any]) -> str:
    c = ctx["client"]
    if not c.get("is_real_model"):
        return ("> ⚠️ **Non-real model backend** "
                f"(`{c.get('backend')}`). Output is for harness verification only.")
    pc = ctx["paired"]
    if pc.get("tasks", 0) == 0:
        return "Insufficient paired tasks."
    diff = pc["mean_diff_pct"]
    sig = pc["ci_excludes_zero"]
    a_lbl, b_lbl = pc.get("a", "iterative_repair"), pc.get("b", "el_mcts")
    if diff > 0 and sig:
        return (f"Across {pc['tasks']} paired tasks, `{b_lbl}` outperforms `{a_lbl}` by "
                f"**{diff:+.2f} pp** (95% CI {pc['ci95']}, sign-test p={pc.get('sign_test_p')}).")
    if diff < 0 and sig:
        return (f"Across {pc['tasks']} paired tasks, `{b_lbl}` trails `{a_lbl}` by "
                f"**{abs(diff):.2f} pp** (95% CI {pc['ci95']}, sign-test p={pc.get('sign_test_p')}).")
    return (f"Across {pc['tasks']} paired tasks, VPR difference is {diff:+.2f} pp "
            f"(95% CI {pc['ci95']}, sign-test p={pc.get('sign_test_p')}); CI includes 0.")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Formal Verification Proof Synthesis Evaluation (NeurIPS/ICLR Protocol)")
    ap.add_argument("--mode", default="loop_block", choices=("loop_block", "oracle_slot"),
                    help="loop_block (zero-oracle free-form) or oracle_slot (fixed slots)")
    ap.add_argument("--stratum", default="low", choices=sorted(STRATA))
    ap.add_argument("--limit", type=int, default=10, help="Tasks to sample from stratum (0=all)")
    ap.add_argument("--task-ids", default="", help="Comma-separated task IDs (overrides limit)")
    ap.add_argument("--seeds", type=int, default=3, help="Replicates per (task, mechanism)")
    ap.add_argument("--mechanisms", default="iterative_repair,el_mcts")
    ap.add_argument("--compare", default="iterative_repair:el_mcts",
                    help="Paired comparison A:B (e.g., el_mcts:mcts_uniform for UCB ablation)")
    ap.add_argument("--nmax", type=int, default=25, help="Max Dafny verifier invocations")
    ap.add_argument("--lmax", type=int, default=10, help="Max LLM requests")
    ap.add_argument("--n-per-slot", type=int, default=3)
    ap.add_argument("--refine-cadence", type=int, default=5)
    ap.add_argument("--ucb-c", type=float, default=0.5)
    ap.add_argument("--pw-alpha", type=float, default=1.2)
    ap.add_argument("--pw-beta", type=float, default=0.5)
    ap.add_argument("--temperature", type=float, default=None,
                    help="Explicit sampling temperature (e.g. 0.7 for reproducible search)")
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--dafny", default=None)
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--model", default="")
    ap.add_argument("--fixture", default=None)
    ap.add_argument("--replay", default=None)
    ap.add_argument("--base-url", default="")
    ap.add_argument("--api-key-env", default="OMCPS_API_KEY")
    ap.add_argument("--data", default=None)
    ap.add_argument("--audit-json", default=None,
                    help="Path to audit_verifiability.py JSON; restricts pool to ground-truth verified tasks")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--price-in", type=float, default=0.0)
    ap.add_argument("--price-out", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=1,
                    help="Concurrent worker threads (e.g. 16-32 with local vLLM + multi-core CPU)")
    ap.add_argument("--shared-verifier-cache", action="store_true",
                    help="Share DafnyVerifier cache across runs (off by default to keep wall_s uncontaminated)")
    ap.add_argument("--no-artifacts", action="store_true",
                    help="Skip writing per-call Dafny artifact dirs (keeps runs.jsonl & transcript.jsonl)")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    from dafnybench import make_loop_scaffold

    started = time.strftime("%Y-%m-%d %H:%M:%S")
    out_dir = Path(a.out_dir or f"results/run-{time.strftime('%Y%m%d-%H%M%S')}")
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_jsonl = out_dir / "runs.jsonl"

    try:
        client = LLMClient(
            backend=a.backend, model=a.model, fixture_path=a.fixture,
            replay_path=a.replay, base_url=a.base_url,
            api_key_env=a.api_key_env, temperature=a.temperature,
            transcript=Transcript(str(out_dir / "transcript.jsonl")),
        )
    except Exception as exc:                                              # noqa: BLE001
        print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2
    try:
        verifier = DafnyVerifier(
            dafny=a.dafny, timeout_s=a.timeout,
            artifacts_dir=None if a.no_artifacts else str(out_dir / "artifacts"),
            use_cache=a.shared_verifier_cache,
        )
    except DafnyUnavailable as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2

    c = client.describe()
    workers = max(1, int(a.workers))
    print(f"Mode      : {a.mode}")
    print(f"Backend   : {c['backend']} / {c['model']} (temp={c.get('temperature')})")
    print(f"RealModel : {c['is_real_model']}")
    print(f"Dafny     : {verifier.version[:24]}")
    print(f"Workers   : {workers} (shared_cache={a.shared_verifier_cache})")
    print(f"OutDir    : {out_dir}\n")

    verified_gt_ids: Optional[set] = None
    if a.audit_json:
        audit_data = json.loads(Path(a.audit_json).read_text(encoding="utf-8"))
        verified_gt_ids = {
            str(r["task_id"]) for r in audit_data.get("rows", []) if r.get("kind") == "verified"
        }
        print(f"AuditFilter: {len(verified_gt_ids)} ground-truth-verified tasks from {a.audit_json}\n")

    lo, hi = STRATA[a.stratum]
    limit_val = None if a.limit <= 0 else a.limit
    all_pool = load(a.data, min_invariants=lo, max_invariants=hi, limit=None)
    if a.mode == "loop_block":
        # Exclude ghost tasks whose only `while` keywords live inside comments (e.g., task 228)
        all_pool = [t for t in all_pool if make_loop_scaffold(t).n_loops > 0]
    if verified_gt_ids is not None:
        all_pool = [t for t in all_pool if t.task_id in verified_gt_ids]
    if a.task_ids:
        want = {x.strip() for x in a.task_ids.split(",") if x.strip()}
        tasks = [t for t in all_pool if t.task_id in want]
        if not tasks:
            full = load(a.data, min_invariants=1, max_invariants=10, limit=None)
            if a.mode == "loop_block":
                full = [t for t in full if make_loop_scaffold(t).n_loops > 0]
            if verified_gt_ids is not None:
                full = [t for t in full if t.task_id in verified_gt_ids]
            tasks = [t for t in full if t.task_id in want]
    else:
        tasks = all_pool
        if limit_val is not None and len(tasks) > limit_val:
            random.Random(0).shuffle(tasks)
            tasks = tasks[:limit_val]
    if not tasks:
        print("No matching tasks found.", file=sys.stderr)
        return 1
    mechs = [m.strip() for m in a.mechanisms.split(",") if m.strip()]

    done = set() if a.no_resume else load_done(runs_jsonl)
    if done:
        print(f"Resuming: skipping {len(done)} completed runs\n")

    jobs: List[Tuple[int, Any, int, str]] = []
    total = len(tasks) * a.seeds * len(mechs)
    idx = 0
    for task in tasks:
        for seed in range(a.seeds):
            for mech in mechs:
                idx += 1
                key = (task.task_id, mech, seed)
                if key not in done:
                    jobs.append((idx, task, seed, mech))

    t0 = time.time()
    io_lock = threading.Lock()
    stop_event = threading.Event()
    completed_count = total - len(jobs)

    def _exec_one(job: Tuple[int, Any, int, str]) -> Optional[Tuple[Tuple[str, str, int], BenchRun]]:
        job_idx, task, seed, mech = job
        if stop_event.is_set():
            return None
        run = run_task(
            task, mech, client, verifier, nmax=a.nmax, lmax=a.lmax,
            n_per_slot=a.n_per_slot, timeout_s=a.timeout, seed=seed,
            mode=a.mode, refine_cadence=a.refine_cadence,
            ucb_c=a.ucb_c, pw_alpha=a.pw_alpha, pw_beta=a.pw_beta,
        )
        key = (task.task_id, mech, seed)
        with io_lock:
            append_run(runs_jsonl, run, seed)
            done.add(key)
            nonlocal completed_count
            completed_count += 1
            if not a.quiet:
                mark = "PASS" if run.verified else run.outcome.upper()
                print(
                    f"  [{completed_count}/{total}] {task.task_id} "
                    f"({task.complexity}, {task.n_invariants} inv) {mech} seed={seed} "
                    f"-> {mark} (v={run.verifier_calls}, l={run.llm_calls}, {run.wall_s:.1f}s)",
                    flush=True,
                )
        return key, run

    if workers == 1:
        for job in jobs:
            try:
                _exec_one(job)
            except ModelCallFailed as exc:
                print("\n" + "=" * 58, file=sys.stderr)
                print(f"Model call failed, aborting: {exc}", file=sys.stderr)
                print(f"Completed runs preserved in {runs_jsonl}", file=sys.stderr)
                print("=" * 58, file=sys.stderr)
                return 3
    else:
        first_fail: Optional[ModelCallFailed] = None
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_exec_one, job) for job in jobs]
            for fut in as_completed(futs):
                try:
                    fut.result()
                except ModelCallFailed as exc:
                    if first_fail is None:
                        first_fail = exc
                    stop_event.set()
        if first_fail is not None:
            print("\n" + "=" * 58, file=sys.stderr)
            print(f"Model call failed, aborting: {first_fail}", file=sys.stderr)
            print(f"Completed runs preserved in {runs_jsonl}", file=sys.stderr)
            print("=" * 58, file=sys.stderr)
            return 3

    dedup: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    if runs_jsonl.exists():
        with runs_jsonl.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    dedup[(r["task_id"], r["mechanism"], int(r.get("seed", 0)))] = r
    task_order = {t.task_id: i for i, t in enumerate(tasks)}
    mech_order = {m: i for i, m in enumerate(mechs)}
    rows: List[Dict[str, Any]] = sorted(
        dedup.values(),
        key=lambda r: (
            task_order.get(r["task_id"], 10**9),
            int(r.get("seed", 0)),
            mech_order.get(r["mechanism"], 10**9),
        ),
    )
    if not rows:
        print("No runs recorded.", file=sys.stderr)
        return 1

    by_mech = {
        m: summarize_mechanism(
            [r for r in rows if r["mechanism"] == m],
            price_in=a.price_in, price_out=a.price_out,
        )
        for m in mechs
    }
    by_stratum: Dict[str, Dict[str, Any]] = {}
    for st in ("low", "mid", "high"):
        st_rows = [r for r in rows if r.get("complexity") == st]
        if st_rows:
            by_stratum[st] = {
                m: summarize_mechanism(
                    [r for r in st_rows if r["mechanism"] == m],
                    price_in=a.price_in, price_out=a.price_out,
                )
                for m in mechs
            }
    cmp_a, _, cmp_b = a.compare.partition(":")
    cmp_a = cmp_a.strip() or "iterative_repair"
    cmp_b = cmp_b.strip() or "el_mcts"
    paired = (paired_compare(rows, cmp_a, cmp_b)
              if {cmp_a, cmp_b} <= set(mechs) else {})

    prompt_tokens = sum(r["prompt_tokens"] for r in rows)
    completion_tokens = sum(r["completion_tokens"] for r in rows)
    total_tokens = prompt_tokens + completion_tokens
    cost_usd = None
    if a.price_in or a.price_out:
        cost_usd = round(prompt_tokens / 1e6 * a.price_in
                         + completion_tokens / 1e6 * a.price_out, 4)

    ctx: Dict[str, Any] = {
        "started_at": started,
        "mode": a.mode,
        "client": c,
        "dafny_version": verifier.version,
        "stratum": a.stratum,
        "n_tasks": len(tasks),
        "task_ids": [t.task_id for t in tasks],
        "seeds": a.seeds,
        "nmax": a.nmax, "lmax": a.lmax,
        "workers": workers,
        "hyperparams": {
            "refine_cadence": a.refine_cadence,
            "ucb_c": a.ucb_c, "pw_alpha": a.pw_alpha, "pw_beta": a.pw_beta,
            "temperature": a.temperature,
        },
        "wall_seconds": round(time.time() - t0, 1),
        "by_mechanism": by_mech,
        "by_stratum": by_stratum,
        "paired": paired,
        "cost": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                 "total_tokens": total_tokens, "price_in": a.price_in,
                 "price_out": a.price_out, "total_usd": cost_usd},
        "caveats": [
            "Results depend on the exact Dafny/Z3 version and pinned sampling temperature.",
            "unverifiable (solver timeout) is separated from mechanism failure.",
        ],
    }
    ctx["conclusion"] = make_conclusion(ctx)
    ctx["reproduce"] = " ".join([sys.executable, "evaluate.py"] + sys.argv[1:])

    (out_dir / "results.json").write_text(
        json.dumps({**ctx, "runs": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(render_report(ctx), encoding="utf-8")

    with (out_dir / "runs.csv").open("w", newline="", encoding="utf-8") as fh:
        cols = ["task_id", "complexity", "mode", "mechanism", "seed", "verified", "outcome",
                "failure_category", "n_slots", "matched_reference", "verifier_calls",
                "llm_calls", "prompt_tokens", "completion_tokens", "max_tree_depth",
                "unique_states_verified", "wall_s"]
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print("\n" + "=" * 64)
    print(f"Mode: {a.mode}   Model: {c['backend']}/{c['model']} (temp={c.get('temperature')})")
    print(f"Tasks: {len(tasks)} × {a.seeds} seeds × {len(mechs)} mechs = {len(rows)} runs")
    print("-" * 64)
    for m, s in by_mech.items():
        print(f"{m:18} VPR={s['VPR_pct']:6.2f}%  verif={s['mean_verifier_calls']:5.2f}  "
              f"tok={s['mean_tokens']:6.0f}  wall={s['mean_wall_s']:5.2f}s  depth={s['mean_max_depth']:.2f}")
    if paired.get("tasks"):
        print("-" * 64)
        print(f"Paired ({paired.get('b')} - {paired.get('a')}): "
              f"{paired['mean_diff_pct']:+.2f} pp  "
              f"CI95=[{paired['ci95'][0]:.2f}, {paired['ci95'][1]:.2f}]  "
              f"p={paired.get('sign_test_p')}  "
              f"W/L/T={paired['wins_b']}/{paired['losses_b']}/{paired['ties']}")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
