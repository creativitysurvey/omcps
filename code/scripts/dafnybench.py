#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dafnybench.py —— 把 DafnyBench 接成 v2 的任务源
==============================================
数据:`data/dafnybench/test.json`,**782 个真实 Dafny 任务**。
每个条目三个字段:

  ground_truth  完整正确解(含不变式)—— 已验证 24/24 在 Dafny 4.11 下通过
  hints_removed 去掉提示的版本(给模型做的题)—— 实测 22/24 通不过,说明题目有真难度
  test_file     原始文件名

难度分层:用 `ground_truth` 里的不变式条数当"证明深度"的代理(这就是 v1 普查
得出的判据 —— 搜索能不能够着,取决于需要几条不变式同时在场)。

真实分布(782 个任务):
    0 条   : 282 (36.1%)   不含不变式,对本实验无意义
    1-2 条 : 177 (22.6%)   搜索能覆盖
    3-4 条 : 177 (22.6%)   边界带
    5-9 条 : 108 (13.8%)   搜索够不着
    ≥10 条 :  38 ( 4.9%)   搜索完全够不着
含 while 循环:416 (53.2%)

**为什么这个数据集比 HumanEval 更适合本实验:**
  HumanEval 是 Python 题,要做实验必须先让 LLM 把它形式化成 Dafny —— 多一道
  花钱且不可控的工序。DafnyBench 本身就是 Dafny,可以**直接验证**,
  难度也能从 ground_truth 里**客观量出来**,不需要任何模型。
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

DEFAULT_PATH = Path(__file__).resolve().parent / "data" / "dafnybench" / "test.json"

_INV = re.compile(r"^\s*invariant\b", re.M)
_WHILE = re.compile(r"\bwhile\b")
_ASSERT = re.compile(r"^\s*assert\b", re.M)


@dataclass
class BenchTask:
    """一个 DafnyBench 任务。"""
    task_id: str
    test_file: str
    hintless: str                # 给模型做的题(不含不变式)
    ground_truth: str            # 参考答案
    n_invariants: int            # ground_truth 里的不变式条数 = 证明深度代理
    has_while: bool
    n_asserts: int = 0
    stratum: str = "unknown"     # low / mid / high / extreme / no-loop

    @property
    def complexity(self) -> str:
        """
        分层。判据来自 v1 的普查结论:
          搜索的深度上界 ≈ 枚举预算能覆盖的子集大小(实测约 3)。
        """
        if not self.has_while:
            return "no-loop"
        if self.n_invariants <= 2:
            return "low"          # 搜索能覆盖
        if self.n_invariants <= 4:
            return "mid"          # 边界带
        return "high"             # 搜索够不着

    def as_dict(self) -> Dict[str, Any]:
        return {"task_id": self.task_id, "test_file": self.test_file,
                "n_invariants": self.n_invariants, "has_while": self.has_while,
                "n_asserts": self.n_asserts, "complexity": self.complexity,
                "hintless_chars": len(self.hintless),
                "ground_truth_chars": len(self.ground_truth)}


def load(path: Optional[str] = None, only_with_loop: bool = True,
         min_invariants: int = 0, max_invariants: Optional[int] = None,
         limit: Optional[int] = None, seed: int = 0) -> List[BenchTask]:
    p = Path(path) if path else DEFAULT_PATH
    if not p.exists():
        raise FileNotFoundError(
            f"找不到 DafnyBench 数据:{p}\n"
            "下载方式:\n"
            "  curl -sSL -o data/dafnybench/test.json \\\n"
            "    https://raw.githubusercontent.com/sun-wendy/DafnyBench/main/DafnyBench/test.json"
        )
    raw = json.loads(p.read_text(encoding="utf-8"))
    out: List[BenchTask] = []
    for e in raw:
        gt = e.get("ground_truth", "") or ""
        hl = e.get("hints_removed", "") or ""
        if not gt.strip() or not hl.strip():
            continue
        n = len(_INV.findall(gt))
        has_w = bool(_WHILE.search(gt))
        a = len(_ASSERT.findall(gt))
        t = BenchTask(task_id=str(e.get("test_ID", "")), test_file=str(e.get("test_file", "")),
                      hintless=hl, ground_truth=gt, n_invariants=n, has_while=has_w,
                      n_asserts=a, stratum="")
        t.stratum = t.complexity
        if only_with_loop and not has_w:
            continue
        if n < min_invariants:
            continue
        if max_invariants is not None and n > max_invariants:
            continue
        out.append(t)
    if limit is not None and len(out) > limit:
        import random
        random.Random(seed).shuffle(out)
        out = out[:limit]
    return out


def census(tasks: Sequence[BenchTask]) -> Dict[str, Any]:
    from collections import Counter
    c = Counter(t.complexity for t in tasks)
    return {"total": len(tasks), "by_complexity": dict(c),
            "invariant_hist": dict(sorted(Counter(t.n_invariants for t in tasks).items()))}


# ---------------------------------------------------------------------------
# 骨架:把 ground_truth 的不变式挖成空槽,供搜索填充
# ---------------------------------------------------------------------------
#
# 设计说明(这是一个有意的取舍,必须写清楚):
#
#   搜索的对象是"每个空槽填什么表达式",所以**槽位数是给定的**。
#   也就是说,系统预先知道"这个循环需要 N 条不变式"。
#   这比论文宽松 —— 论文里模型连"需要几条"都得自己判断。
#
#   为什么还这么设计:
#     让结构固定,可以把变量隔离成"表达式的质量",而不是混入"结构猜得对不对"。
#     若不加这个约束,模型输出与参考解的行数都对不齐,验证失败的原因会变得无法归因。
#
#   代价必须写进结果里:本实验测的是"填不变式"的能力,不是"从零写证明"的能力。

_SLOT_MARK = "    // @@SLOT_{i}@@\n"


@dataclass
class Scaffold:
    """一个可搜索的程序骨架。"""
    task: BenchTask
    template: str                 # 带 @@SLOT_i@@ 标记的源码
    n_slots: int
    reference: List[str]          # ground_truth 里的不变式表达式(参考答案)
    indents: List[str] = field(default_factory=list)   # 每个槽位原有的缩进
    tails: List[str] = field(default_factory=list)     # 行尾空白(有的题面确实带,要还原)

    def fill(self, exprs: Sequence[str]) -> str:
        """把 exprs 填进骨架。少于槽位数时,缺的槽位留空(必然验证失败)。

        缩进按原样还原 —— 这样"填参考答案"应当与 ground_truth **逐字相同**,
        便于用等价性做验收(而不是只能靠语义验证)。
        """
        out = self.template
        for i in range(self.n_slots):
            e = (exprs[i] if i < len(exprs) else "").strip().rstrip(";")
            ind = self.indents[i] if i < len(self.indents) else "    "
            tail = self.tails[i] if i < len(self.tails) else ""
            body = f"{ind}invariant {e}{tail}\n" if e else ""
            out = out.replace(f"    // @@SLOT_{i}@@\n", body)
        return out


def make_scaffold(task: BenchTask) -> Scaffold:
    """从 ground_truth 生成骨架 + 参考答案。"""
    lines = task.ground_truth.splitlines(keepends=True)
    template: List[str] = []
    reference: List[str] = []
    indents: List[str] = []
    tails: List[str] = []
    i = 0
    for ln in lines:
        m = re.match(r"^(\s*)invariant\s+(.*?)([^\S\n]*)$", ln)
        if m:
            reference.append(m.group(2))
            indents.append(m.group(1))
            tails.append(m.group(3))
            template.append(_SLOT_MARK.format(i=i))
            i += 1
        else:
            template.append(ln)
    return Scaffold(task=task, template="".join(template), n_slots=i,
                    reference=reference, indents=indents, tails=tails)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="DafnyBench 加载器自检")
    ap.add_argument("--path", default=None)
    ap.add_argument("--min-inv", type=int, default=0)
    ap.add_argument("--max-inv", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--show", type=int, default=0, help="打印前 N 个任务的题面片段")
    a = ap.parse_args()
    ts = load(a.path, min_invariants=a.min_inv, max_invariants=a.max_inv, limit=a.limit)
    print(json.dumps(census(ts), ensure_ascii=False, indent=2))
    for t in ts[:a.show]:
        print(f"\n=== {t.task_id} ({t.test_file}) 不变式={t.n_invariants} 分层={t.complexity} ===")
        print(t.hintless[:600])
