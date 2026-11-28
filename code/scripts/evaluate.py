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
import time
from collections import Counter, defaultdict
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


def summarize_mechanism(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows) or 1
    vprs = [1.0 if r["verified"] else 0.0 for r in rows]
    outcomes = Counter(r.get("outcome", "failed") for r in rows)
    # 排除"验证器超时"后的 VPR:更接近机制的真实能力
    valid = [r for r in rows if r.get("outcome") != "unverifiable"]
    vpr_excl = (sum(1 for r in valid if r["verified"]) / len(valid)) if valid else None
    return {
        "runs": len(rows),
        "VPR": round(sum(vprs) / n, 4),
        "VPR_pct": round(100 * sum(vprs) / n, 2),
        "VPR_std": round(statistics.pstdev(vprs), 4) if len(vprs) > 1 else 0.0,
        "VPR_excl_unverifiable": round(vpr_excl, 4) if vpr_excl is not None else None,
        "mean_verifier_calls": round(sum(r["verifier_calls"] for r in rows) / n, 2),
        "mean_llm_calls": round(sum(r["llm_calls"] for r in rows) / n, 2),
        "mean_tokens": round(sum(r["prompt_tokens"] + r["completion_tokens"] for r in rows) / n, 1),
        "outcomes": dict(outcomes),
    }


def paired_compare(rows: Sequence[Dict[str, Any]], a: str = "naive_refine",
                   b: str = "omcps_mcts") -> Dict[str, Any]:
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
    lo, hi = bootstrap_ci(diffs)          # 注意:bootstrap_ci 返回的是**比例**
    return {
        "tasks": len(diffs),
        "a": a, "b": b,
        "mean_diff": round(mean_d, 4),
        "mean_diff_pct": round(100 * mean_d, 2),
        # 置信区间同样要换算成"百分点",否则和 mean_diff_pct 单位不一致
        "ci95": [round(100 * lo, 2), round(100 * hi, 2)],
        "ci_excludes_zero": bool(lo > 0 or hi < 0),
        "wins_b": wins, "losses_b": losses, "ties": ties,
        "note": "diff = VPR(b) - VPR(a),先按任务对 seeds 取平均再配对",
    }


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------

def render_report(ctx: Dict[str, Any]) -> str:
    L: List[str] = []
    c = ctx["client"]
    L.append("# OMCPS 测评报告\n")
    L.append(f"- 时间:`{ctx['started_at']}`")
    L.append(f"- 模型后端:`{c.get('backend')}` / `{c.get('model')}`")
    L.append(f"- **is_real_model = {c.get('is_real_model')}**"
             + ("" if c.get("is_real_model") else "  ← **不是真模型,本报告不得作为证据**"))
    L.append(f"- Dafny:`{ctx['dafny_version']}`")
    L.append(f"- 数据:stratum=`{ctx['stratum']}`,任务数={ctx['n_tasks']},"
             f"重复={ctx['seeds']} 次,Nmax={ctx['nmax']},Lmax={ctx['lmax']}")
    L.append(f"- 墙钟:{ctx['wall_seconds']} s\n")

    L.append("## 1. 总览(按机制)\n")
    L.append("| 机制 | 运行数 | VPR | 标准差 | 排除超时后 VPR | 平均验证调用 | 平均 LLM 调用 | 平均 token |")
    L.append("|---|---|---|---|---|---|---|---|")
    for mech, s in ctx["by_mechanism"].items():
        L.append(f"| {mech} | {s['runs']} | {s['VPR_pct']}% | {s['VPR_std']} | "
                 f"{s['VPR_excl_unverifiable']} | {s['mean_verifier_calls']} | "
                 f"{s['mean_llm_calls']} | {s['mean_tokens']} |")

    pc = ctx["paired"]
    L.append(f"\n## 2. 配对比较(同任务:`{pc.get('b')}` − `{pc.get('a')}`)\n")
    if pc.get("tasks", 0) == 0:
        L.append("任务不足,无法配对。")
    else:
        L.append(f"- 可比任务数:**{pc['tasks']}**")
        L.append(f"- 平均差(`{pc.get('b')}` − `{pc.get('a')}`):**{pc['mean_diff_pct']} 个百分点**")
        L.append(f"- bootstrap 95% CI:`[{pc['ci95'][0]}, {pc['ci95'][1]}]`")
        L.append(f"- CI 是否排除 0:**{'是' if pc['ci_excludes_zero'] else '否'}**")
        L.append(f"- 胜负平(`{pc.get('b')}` 胜 / 负 / 平):**{pc['wins_b']} / {pc['losses_b']} / {pc['ties']}**")
        L.append("\n> 若 CI 包含 0,则在这个样本量下**不能声称机制间有差异**。")

    L.append("\n## 3. 结果分布(每机制)\n")
    L.append("| 机制 | verified | failed | unverifiable | error |")
    L.append("|---|---|---|---|---|")
    for mech, s in ctx["by_mechanism"].items():
        o = s["outcomes"]
        L.append(f"| {mech} | {o.get('verified', 0)} | {o.get('failed', 0)} | "
                 f"{o.get('unverifiable', 0)} | {o.get('error', 0)} |")
    L.append("\n> `unverifiable` = 验证器超时(连参考答案也可能超时),不是机制失败。")

    L.append("\n## 4. 成本\n")
    cost = ctx["cost"]
    if cost["total_usd"] is None:
        L.append("未提供单价(`--price-in/--price-out`),不估算。")
    else:
        L.append(f"- 总 token:{cost['total_tokens']} (输入 {cost['prompt_tokens']} / 输出 {cost['completion_tokens']})")
        L.append(f"- 估算成本:**${cost['total_usd']}**"
                 f"(`{cost['price_in']} / {cost['price_out']}` 美元每百万 token)")

    L.append("\n## 5. 结论\n")
    L.append(ctx["conclusion"])

    L.append("\n## 6. 限制(必须与数字同时引用)\n")
    for x in ctx["caveats"]:
        L.append(f"- {x}")

    L.append("\n## 7. 复现\n")
    L.append("```bash")
    L.append(ctx["reproduce"])
    L.append("```")
    return "\n".join(L) + "\n"


def make_conclusion(ctx: Dict[str, Any]) -> str:
    c = ctx["client"]
    if not c.get("is_real_model"):
        return ("> ⚠️ **本次运行没有使用真实模型 API**(后端为 "
                f"`{c.get('backend')}`)。以下数字只能用于验证程序正确性,**不能作为实验证据**。")
    pc = ctx["paired"]
    if pc.get("tasks", 0) == 0:
        return "任务不足,无法比较。"
    diff = pc["mean_diff_pct"]
    sig = pc["ci_excludes_zero"]
    a_lbl, b_lbl = pc.get("a", "naive_refine"), pc.get("b", "omcps_mcts")
    if diff > 0 and sig:
        return (f"在 {pc['tasks']} 个任务上,`{b_lbl}` 的 VPR 比 `{a_lbl}` 高 **{diff} 个百分点**,"
                f"且 95% CI 排除 0。")
    if diff < 0 and sig:
        return (f"在 {pc['tasks']} 个任务上,`{b_lbl}` 的 VPR 比 `{a_lbl}` 低 **{abs(diff)} 个百分点**,"
                f"且 95% CI 排除 0。")
    return (f"在 {pc['tasks']} 个任务上,两种机制的 VPR 差为 {diff} 个百分点,"
            f"但 95% CI 包含 0 —— **在这个样本量下无法判定谁更好**(可能是噪声)。")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description="OMCPS 正式测评(重复 + 配对比较 + 可审计)")
    ap.add_argument("--stratum", default="low", choices=sorted(STRATA))
    ap.add_argument("--limit", type=int, default=10, help="该层取多少个任务")
    ap.add_argument("--task-ids", default="", help="指定任务 ID(逗号分隔),优先于 limit")
    ap.add_argument("--seeds", type=int, default=3, help="每个(任务,机制)重复次数")
    ap.add_argument("--mechanisms", default="naive_refine,omcps_mcts")
    ap.add_argument("--compare", default="naive_refine:omcps_mcts",
                    help="配对比较的两个机制,格式 A:B。消融实验用 omcps_mcts:random_search")
    ap.add_argument("--nmax", type=int, default=25, help="Dafny 验证调用上限")
    ap.add_argument("--lmax", type=int, default=10, help="LLM 调用上限")
    ap.add_argument("--n-per-slot", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--dafny", default=None)
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--model", default="")
    ap.add_argument("--fixture", default=None)
    ap.add_argument("--replay", default=None)
    ap.add_argument("--base-url", default="",
                    help="OpenAI 兼容服务的完整 URL(智谱/Kimi/Qwen 等)")
    ap.add_argument("--api-key-env", default="OMCPS_API_KEY",
                    help="从哪个环境变量读 key(配合 --base-url)")
    ap.add_argument("--data", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--price-in", type=float, default=0.0,
                    help="输入 token 单价(美元/百万),0=不估算")
    ap.add_argument("--price-out", type=float, default=0.0)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    started = time.strftime("%Y-%m-%d %H:%M:%S")
    out_dir = Path(a.out_dir or f"results/run-{time.strftime('%Y%m%d-%H%M%S')}")
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_jsonl = out_dir / "runs.jsonl"

    # --- 客户端与验证器(严格模式)---
    try:
        client = LLMClient(backend=a.backend, model=a.model, fixture_path=a.fixture,
                           replay_path=a.replay, base_url=a.base_url,
                           api_key_env=a.api_key_env,
                           transcript=Transcript(str(out_dir / "transcript.jsonl")))
    except Exception as exc:                                              # noqa: BLE001
        print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2
    try:
        verifier = DafnyVerifier(dafny=a.dafny, timeout_s=a.timeout,
                                 artifacts_dir=str(out_dir / "artifacts"))
    except DafnyUnavailable as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2

    c = client.describe()
    print(f"后端      : {c['backend']} / {c['model']}")
    print(f"真模型    : {c['is_real_model']}" + ("" if c["is_real_model"] else "  ← 不是真模型,结果不得当证据"))
    print(f"Dafny     : {verifier.version[:24]}")
    print(f"输出目录  : {out_dir}\n")

    # --- 任务 ---
    lo, hi = STRATA[a.stratum]
    tasks = load(a.data, min_invariants=lo, max_invariants=hi, limit=a.limit)
    if a.task_ids:
        want = {x.strip() for x in a.task_ids.split(",") if x.strip()}
        tasks = [t for t in tasks if t.task_id in want]
        if not tasks:
            tasks = [t for t in load(a.data, min_invariants=1, max_invariants=10)
                     if t.task_id in want]
    if not tasks:
        print("没有符合条件的任务", file=sys.stderr)
        return 1
    mechs = [m.strip() for m in a.mechanisms.split(",") if m.strip()]

    done = set() if a.no_resume else load_done(runs_jsonl)
    if done:
        print(f"续跑:已有 {len(done)} 条记录,跳过已完成项\n")

    total = len(tasks) * a.seeds * len(mechs)
    k = 0
    t0 = time.time()
    for task in tasks:
        for seed in range(a.seeds):
            for mech in mechs:
                k += 1
                key = (task.task_id, mech, seed)
                if key in done:
                    continue
                if not a.quiet:
                    print(f"  [{k}/{total}] {task.task_id} "
                          f"({task.complexity}, {task.n_invariants}槽) {mech} seed={seed}",
                          flush=True)
                try:
                    run = run_task(task, mech, client, verifier, nmax=a.nmax, lmax=a.lmax,
                                   n_per_slot=a.n_per_slot, timeout_s=a.timeout, seed=seed)
                except ModelCallFailed as exc:
                    # 模型挂了(余额不足/key 失效/网络不通)必须立刻停,不能继续产出假数据
                    print("\n" + "=" * 58, file=sys.stderr)
                    print("✗ 模型调用失败,实验已中止:", file=sys.stderr)
                    print(f"  {exc}", file=sys.stderr)
                    print("\n常见原因:", file=sys.stderr)
                    print("  · 余额不足(DeepSeek 需先充值)", file=sys.stderr)
                    print("  · key 无效或已删除", file=sys.stderr)
                    print("  · 模型名不对(DeepSeek 用 deepseek-chat)", file=sys.stderr)
                    print(f"\n已完成的运行保留在 {runs_jsonl},充值后重跑本命令会续跑。",
                          file=sys.stderr)
                    print("=" * 58, file=sys.stderr)
                    return 3
                append_run(runs_jsonl, run, seed)
                done.add(key)

    # --- 汇总 ---
    rows: List[Dict[str, Any]] = []
    with runs_jsonl.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        print("没有任何运行记录", file=sys.stderr)
        return 1

    by_mech = {m: summarize_mechanism([r for r in rows if r["mechanism"] == m]) for m in mechs}
    cmp_a, _, cmp_b = a.compare.partition(":")
    cmp_a = cmp_a.strip() or "naive_refine"
    cmp_b = cmp_b.strip() or "omcps_mcts"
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
        "client": c,
        "dafny_version": verifier.version,
        "stratum": a.stratum,
        "n_tasks": len(tasks),
        "seeds": a.seeds,
        "nmax": a.nmax, "lmax": a.lmax,
        "wall_seconds": round(time.time() - t0, 1),
        "by_mechanism": by_mech,
        "paired": paired,
        "cost": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                 "total_tokens": total_tokens, "price_in": a.price_in,
                 "price_out": a.price_out, "total_usd": cost_usd},
        "caveats": [
            "槽位数由 ground_truth 给定:系统预先知道需要几条不变式,比论文宽松。",
            "骨架只处理单行不变式;跨行不变式解析不到。",
            "少数任务空不变式也能通过,会让 VPR 略虚高。",
            "unverifiable(验证器超时)已单列,不计入机制失败,但会压低原始 VPR。",
            "VPR_std 是运行间标准差,不是置信区间;配对比较的 CI 见第 2 节。",
        ],
    }
    ctx["conclusion"] = make_conclusion(ctx)
    ctx["reproduce"] = " ".join([sys.executable, "evaluate.py"] + sys.argv[1:])

    (out_dir / "results.json").write_text(
        json.dumps({**ctx, "runs": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(render_report(ctx), encoding="utf-8")

    with (out_dir / "runs.csv").open("w", newline="", encoding="utf-8") as fh:
        cols = ["task_id", "complexity", "mechanism", "seed", "verified", "outcome",
                "n_slots", "matched_reference", "verifier_calls", "llm_calls",
                "prompt_tokens", "completion_tokens", "wall_s"]
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # --- 终端摘要 ---
    print("\n" + "=" * 58)
    print(f"真模型: {c['is_real_model']}   后端: {c['backend']}/{c['model']}")
    print(f"任务: {len(tasks)} 个 × {a.seeds} 次 × {len(mechs)} 机制 = {len(rows)} 次运行")
    print("-" * 58)
    for m, s in by_mech.items():
        print(f"{m:14} VPR={s['VPR_pct']:6.2f}%  ±{s['VPR_std']:.3f}  "
              f"验证={s['mean_verifier_calls']:.2f}  token={s['mean_tokens']:.0f}")
        print(f"{'':14} 结果分布 {s['outcomes']}")
    if paired.get("tasks"):
        print("-" * 58)
        print(f"配对差({paired.get('b')}−{paired.get('a')}): "
              f"{paired['mean_diff_pct']:+.2f} 个百分点  "
              f"CI95=[{paired['ci95'][0]:.2f}, {paired['ci95'][1]:.2f}]  "
              f"{'显著' if paired['ci_excludes_zero'] else '不显著'}")
        print(f"胜负平: {paired['wins_b']}/{paired['losses_b']}/{paired['ties']}")
    print("=" * 58)
    print(f"报告: {out_dir/'report.md'}")
    print(f"数据: {out_dir/'results.json'}   {out_dir/'runs.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
