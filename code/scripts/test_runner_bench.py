#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_runner_bench.py —— 不用模型的正确性测试
===========================================
把 ground_truth 的不变式当作"模型给出的候选"喂进运行器,然后看:

  1. 运行器能否用这些候选拼出**验证通过**的程序?
     -> 这是 VPR 的**上限**:模型全答对时最好能到多少
  2. 需要多少次验证调用才找到?
  3. 两个机制(MCTS / 逐槽贪婪)表现是否一致?

这一测试**不需要任何 API key**,因为它绕过了 LLM,直接注入候选。
它验证的是 harness 的正确性,不是模型能力。

用法:
  python3 test_runner_bench.py --min-inv 1 --max-inv 2 --limit 6
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# Dafny 引擎:优先同目录(skill 包自带),其次 v1
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
_BASE = os.environ.get("OMCPS_BASE", str(HERE.parent / "omcps"))
if _BASE not in sys.path:
    sys.path.append(_BASE)

from dafny_engine import DafnyVerifier                                   # noqa: E402
from dafnybench import load, make_scaffold                              # noqa: E402
from llm_client import LLMClient, Transcript                            # noqa: E402
from runner_bench import run_task, _agg                                 # noqa: E402

BASE = str(HERE.parent)


def make_dummy_client() -> LLMClient:
    """一个**不会被用到**的客户端。测试走 precomputed 通道,不触发任何模型调用。

    仍用 offline-fixture 而不是留空,是为了让 LLMClient 能在严格模式下构造出来;
    若代码意外调用了模型,fixture 会返回空内容,测试会立刻暴露这一点。
    """
    fx = HERE / "fixtures" / "empty.json"
    fx.parent.mkdir(parents=True, exist_ok=True)
    if not fx.exists():
        fx.write_text("{}", encoding="utf-8")
    return LLMClient(backend="offline-fixture", fixture_path=str(fx),
                     transcript=Transcript(None))


def reference_pool(task) -> Dict[int, List[str]]:
    """把 ground_truth 的不变式当作候选池。"""
    sc = make_scaffold(task)
    return {i: [expr] for i, expr in enumerate(sc.reference)}


def main() -> int:
    ap = argparse.ArgumentParser(description="DafnyBench 运行器无模型正确性测试")
    ap.add_argument("--min-inv", type=int, default=1)
    ap.add_argument("--max-inv", type=int, default=2)
    ap.add_argument("--limit", type=int, default=6)
    ap.add_argument("--nmax", type=int, default=40)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--dafny", default=None)
    a = ap.parse_args()

    tasks = load(min_invariants=a.min_inv, max_invariants=a.max_inv, limit=a.limit, seed=0)
    if not tasks:
        print("没有符合条件的任务")
        return 1

    verifier = DafnyVerifier(dafny=a.dafny, timeout_s=a.timeout,
                             artifacts_dir=str(HERE / "artifacts" / "selftest"))
    client = make_dummy_client()

    print(f"任务 {len(tasks)} 个(不变式 {a.min_inv}~{a.max_inv} 条),"
          f"Nmax={a.nmax},Dafny={verifier.version[:12]}\n")
    print(f"{'ID':8}{'槽':4}{'机制':14}{'验过':6}{'验证调用':9}{'命中参考':9}{'耗时s':7}")

    rows = []
    t0 = time.time()
    for t in tasks:
        pool = reference_pool(t)
        for mech in ("naive_refine", "omcps_mcts"):
            r = run_task(t, mech, client, verifier, nmax=a.nmax,
                         n_per_slot=1, timeout_s=a.timeout, precomputed=pool)
            rows.append(r)
            print(f"{t.task_id:8}{r.n_slots:<4}{mech:14}{str(r.verified):6}"
                  f"{r.verifier_calls:<9}{r.matched_reference}/{r.n_slots:<7}{r.wall_s:<7.1f}")

    print(f"\n总耗时 {time.time()-t0:.0f}s")
    for mech in ("naive_refine", "omcps_mcts"):
        sub = [r for r in rows if r.mechanism == mech]
        agg = _agg(sub)
        print(f"  {mech:14} VPR={agg['VPR_pct']:5.1f}%  "
              f"平均验证调用={agg['mean_verifier_calls']:5.2f}  "
              f"LLM 调用={agg['mean_llm_calls']}")

    ok = all(r.verified for r in rows)
    print(f"\n结论: 参考答案全部通过 = {ok}   ← 若不通过,说明 harness 有 bug")
    print("(本测试未调用任何真实模型;LLM 调用数应为 0)")
    bad = [r for r in rows if r.llm_calls > 0]
    if bad:
        print(f"⚠️ 意外触发了 {len(bad)} 次模型调用,precomputed 通道有漏洞")
    return 0 if ok and not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
