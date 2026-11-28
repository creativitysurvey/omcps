#!/usr/bin/env python3
"""验收骨架机制:填参考答案 == ground_truth?填空 == 失败?再用真 Dafny 各验一次。"""
import os, re, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
from dafnybench import load, make_scaffold

BASE = os.environ.get("OMCPS_BASE_DIR") or str(Path(os.path.dirname(os.path.abspath(__file__))).parents[1])
DAFNY = f"{BASE}/tools/dafny/dafny"


def verify(src):
    fd, p = tempfile.mkstemp(suffix=".dfy")
    os.close(fd)
    open(p, "w").write(src)
    try:
        r = subprocess.run([DAFNY, "verify", p], capture_output=True, text=True, timeout=120)
        out = (r.stdout or "") + (r.stderr or "")
        m = re.findall(r"finished with (\d+) verified, (\d+) error", out)
        if not m:
            return "unknown", 0
        return ("verified" if int(m[-1][1]) == 0 else "fail"), int(m[-1][1])
    except subprocess.TimeoutExpired:
        return "timeout", 0
    finally:
        try:
            os.unlink(p)
        except OSError:
            pass


tasks = load(min_invariants=1, max_invariants=4, limit=12, seed=0)
print(f"抽 {len(tasks)} 个任务做骨架验收\n")
print(f"{'ID':8}{'槽位':6}{'骨架==gt':10}{'填参考/验证':16}{'填空/验证':14}")
identical = ok_ref = ok_empty_fail = 0
for t in tasks:
    sc = make_scaffold(t)
    filled = sc.fill(sc.reference)
    same = filled.strip() == t.ground_truth.strip()
    identical += same
    st_ref, e_ref = verify(filled)
    st_emp, e_emp = verify(sc.fill([]))
    ok_ref += (st_ref == "verified")
    ok_empty_fail += (st_emp != "verified")
    print(f"{t.task_id:8}{sc.n_slots:<6}{str(same):10}{f'{st_ref}/{e_ref}err':16}{f'{st_emp}/{e_emp}err':14}")

print(f"\n骨架与 ground_truth 逐字相同 : {identical}/{len(tasks)}")
print(f"填参考答案 -> 真 Dafny 验过   : {ok_ref}/{len(tasks)}")
print(f"填空       -> 验证失败       : {ok_empty_fail}/{len(tasks)}")
