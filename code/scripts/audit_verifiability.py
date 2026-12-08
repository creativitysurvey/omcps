#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
audit_verifiability.py —— 用参考答案审计数据集的可验证性
=======================================================
回答一个必须量化的问题:**有多少任务,连 ground_truth 都验不过?**

这不是学术好奇心。如果 VPR 的分母里混着"用参考答案都验不过去"的任务,
那么任何机制的 VPR 上限都被压住了,机制之间的比较就失真。

三种结果要分开统计:
  verified    参考答案通过
  invalid     参考答案被拒(有真实反例)—— 数据或环境问题,要单独看
  unverifiable 验证器超时 —— 不是证明失败,是求解器解决不了

用法:
  python3 audit_verifiability.py --min-inv 5 --limit 12 --timeout 90
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_BASE = os.environ.get("OMCPS_BASE", str(HERE.parent / "omcps"))
if _BASE not in sys.path:
    sys.path.append(_BASE)

from dafny_engine import DafnyVerifier                                     # noqa: E402
from dafnybench import load, make_scaffold                                 # noqa: E402


def judge(task, verifier: DafnyVerifier) -> dict:
    sc = make_scaffold(task)
    src = sc.fill(sc.reference)
    res = verifier.verify(src, label=f"audit_{task.task_id}")
    if res.clean:
        kind = "verified"
    elif res.timed_out or any("timed out" in (e.message or "") for e in res.errors):
        kind = "unverifiable"
    elif res.status == "unknown":
        kind = "unknown"
    else:
        kind = "invalid"
    return {"task_id": task.task_id, "n_invariants": task.n_invariants,
            "kind": kind, "status": res.status, "errors": res.error_count,
            "elapsed_s": round(res.elapsed_s, 1),
            "first_error": (res.errors[0].message[:110] if res.errors else None)}


def main() -> int:
    ap = argparse.ArgumentParser(description="用参考答案审计数据集可验证性")
    ap.add_argument("--min-inv", type=int, default=1)
    ap.add_argument("--max-inv", type=int, default=4)
    ap.add_argument("--limit", type=int, default=12, help="Tasks to audit (0=all)")
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dafny", default=None)
    ap.add_argument("--out", default="results/verifiability_audit.json")
    a = ap.parse_args()

    limit_val = None if a.limit <= 0 else a.limit
    tasks = load(min_invariants=a.min_inv, max_invariants=a.max_inv, limit=limit_val, seed=0)
    print(f"审计 {len(tasks)} 个任务(不变式 {a.min_inv}~{a.max_inv} 条),"
          f"外部超时 {a.timeout}s\n")
    v = DafnyVerifier(dafny=a.dafny, timeout_s=a.timeout, use_cache=False)
    print(f"Dafny {v.version[:16]}\n")
    print(f"{'ID':8}{'槽':4}{'耗时s':8}{'判定':14}首错")
    t0 = time.time()
    rows = []
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(lambda t: judge(t, v), tasks):
            rows.append(r)
            print(f"{r['task_id']:8}{r['n_invariants']:<4}{r['elapsed_s']:<8}"
                  f"{r['kind']:14}{(r['first_error'] or '')[:60]}")

    c = Counter(r["kind"] for r in rows)
    print(f"\n总耗时 {time.time()-t0:.0f}s")
    print("判定分布:", dict(c))
    n = len(rows)
    print(f"  verified      {c['verified']:3}/{n}  ({100*c['verified']/n:.0f}%)")
    print(f"  unverifiable  {c['unverifiable']:3}/{n}  ({100*c['unverifiable']/n:.0f}%) ← 超时,非拒绝")
    print(f"  invalid       {c['invalid']:3}/{n}  ({100*c['invalid']/n:.0f}%) ← 有真实反例")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(
        {"params": vars(a), "rows": rows, "counts": dict(c)},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入 {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
