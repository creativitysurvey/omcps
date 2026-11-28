#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
runner_bench.py —— DafnyBench 实验运行器(骨架驱动,真实 LLM 在环)
=================================================================
替代 runner.py 里的 v1 单方法任务。核心变化:

  v1 任务 : 手写 18 条候选不变式,搜索在其中挑子集
  本运行器 : 真实 DafnyBench 程序 -> 挖出 N 个**空槽** -> 搜索决定每个槽填什么

数据流:
    题面(去掉提示的真实 Dafny 程序)
      └─[1] 生成骨架(把 ground_truth 的不变式挖成 @@SLOT_i@@)
          └─[2] LLM 为每个槽提候选表达式
              └─[3] 搜索:给每个槽选一个表达式 -> 真 Dafny 验证
                  └─[4] 把 Dafny 报错喂回 LLM -> 新候选 -> 回到 [3]
                      └─ 验过 或 预算耗尽

两个机制:
    omcps_mcts    树搜索 + UCB;节点可请求 LLM 精化
    naive_refine  逐槽贪婪填;每轮失败后把报错喂回 LLM

三个预算:验证调用 / LLM 调用 / token

诚实边界(会写进输出):
  * **槽位数是给定的**(来自 ground_truth 的不变式条数)。也就是说系统预先知道
    "需要几条不变式"。论文里模型连这个都要自己判断 —— 本实验比论文宽松。
  * 骨架只处理**单行**不变式;跨行的那种解析不到(实测逐字还原率 76~82%)。
  * 少数任务**空不变式也能验证通过**(实测 mid 层 2/8),会让 VPR 略虚高。
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

# 真 Dafny 引擎:优先同目录(skill 包自带),其次 v1 目录
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
_BASE = os.environ.get("OMCPS_BASE", str(_HERE.parent / "omcps"))
if _BASE not in sys.path:
    sys.path.append(_BASE)
try:
    from dafny_engine import DafnyUnavailable, DafnyResult, DafnyVerifier, scan_backdoors
except ModuleNotFoundError as exc:                                          # pragma: no cover
    raise SystemExit(f"找不到 v1 的 Dafny 引擎({_BASE});用 OMCPS_BASE 指定。原始错误:{exc}")

from llm_client import LLMClient, Transcript
from proposer import parse_proposals, _norm
from dafnybench import BenchTask, Scaffold, load, make_scaffold

if "dafnybench" not in sys.modules:                                          # pragma: no cover
    raise SystemExit("dafnybench 模块未加载")


# ---------------------------------------------------------------------------
# 提示词
# ---------------------------------------------------------------------------

SYSTEM = """You are an expert Dafny programmer.

You are given a Dafny program in which some loop invariants have been REMOVED and
replaced by slot markers of the form `// @@SLOT_k@@`. Each marker sits exactly where an
`invariant` clause must go.

Your task: propose, for each slot, Dafny boolean expressions that could serve as that
loop invariant.

Rules:
1. Answer with a JSON object mapping slot index (as a string) to a LIST of candidate
   expressions: {"0": ["expr A", "expr B"], "1": ["expr C"]}
2. Each expression must be a complete boolean expression in terms of the variables in
   scope at that point (parameters, locals, fields, and any function/predicate defined
   in the file).
3. Do NOT include the keyword `invariant`. Do NOT include `requires`/`ensures`.
4. NEVER use `assume`, `{:axiom}`, `{:verify false}` or `{:extern}` — these are
   verification bypasses and will be rejected.
5. Give 2-4 genuinely different candidates per slot.
6. No prose, no markdown fences.
"""


def build_prompt(task: BenchTask, scaffold: Scaffold, n_per_slot: int = 3,
                 feedback: str = "") -> str:
    src = scaffold.template
    if len(src) > 6000:
        # 太长的程序截断中段,保留含槽位的部分
        slots = [m.start() for m in re.finditer(r"@@SLOT_\d+@@", src)]
        if slots:
            lo, hi = max(0, slots[0] - 2500), min(len(src), slots[-1] + 1500)
            src = ("// ...(程序开头已省略)...\n" if lo > 0 else "") + src[lo:hi] + \
                  ("\n// ...(程序结尾已省略)..." if hi < len(src) else "")
    lines = [
        f"## Program (file: {task.test_file})",
        "```dafny", src.strip(), "```",
        "",
        f"## Slots to fill: {scaffold.n_slots}",
        f"Propose {n_per_slot} candidate expression(s) for EACH slot.",
    ]
    if feedback:
        lines += ["", "## Previous attempt failed", "```", feedback.strip()[:2000], "```"]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 每个槽的候选池
# ---------------------------------------------------------------------------

@dataclass
class SlotPool:
    """每个槽位若干候选表达式。搜索在这些候选里组合。"""
    n_slots: int
    cands: List[List[str]] = field(default_factory=list)
    seen: List[set] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.cands:
            self.cands = [[] for _ in range(self.n_slots)]
        if not self.seen:
            self.seen = [set() for _ in range(self.n_slots)]

    def add(self, slot: int, exprs: Sequence[str]) -> int:
        """加入候选,去重。返回新增数量。"""
        if not (0 <= slot < self.n_slots):
            return 0
        added = 0
        for e in exprs:
            k = _norm(e)
            if not k or len(k) > 300:
                continue
            if re.search(r"assume\b|\{:\s*axiom|\{:\s*verify\s+false|\{:\s*extern", k, re.I):
                continue
            if k in self.seen[slot]:
                continue
            self.seen[slot].add(k)
            self.cands[slot].append(k)
            added += 1
        return added

    def total(self) -> int:
        return sum(len(c) for c in self.cands)

    def describe(self) -> Dict[str, Any]:
        return {"n_slots": self.n_slots, "per_slot": [len(c) for c in self.cands],
                "total": self.total()}


def parse_slot_proposals(text: str, n_slots: int) -> Dict[int, List[str]]:
    """解析形如 {"0": ["expr"], "1": [...]} 的模型输出。

    容错:若模型给了 JSON 数组,按顺序分配给各槽。
    """
    if not text or not text.strip():
        return {}
    cleaned = re.sub(r"```(?:json)?", "", text).replace("```", "")
    out: Dict[int, List[str]] = {}

    m = re.search(r"\{.*\}", cleaned, re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            if isinstance(data, dict):
                for k, v in data.items():
                    try:
                        idx = int(str(k).strip())
                    except ValueError:
                        continue
                    if isinstance(v, str):
                        v = [v]
                    if isinstance(v, list):
                        out[idx] = [str(x) for x in v if str(x).strip()]
                if out:
                    return out
        except json.JSONDecodeError:
            pass

    # 退化:当成数组,按顺序分配
    items, _ = parse_proposals(cleaned)
    if items:
        per = max(1, len(items) // max(1, n_slots))
        for i in range(n_slots):
            chunk = items[i * per:(i + 1) * per]
            if chunk:
                out[i] = [c["expr"] for c in chunk]
    return out


# ---------------------------------------------------------------------------
# 奖励
# ---------------------------------------------------------------------------

def reward(res: DafnyResult) -> float:
    if res.status == "unknown":
        return 0.0
    if res.clean:
        return 1.0
    return 1.0 / (1.0 + max(0, res.error_count))


def error_text(res: Optional[DafnyResult]) -> str:
    if res is None:
        return ""
    if res.errors:
        return "\n".join(f"{e.file}({e.line},{e.col}): {e.kind}: {e.message}"
                         for e in res.errors[:6])
    return (res.stdout or res.stderr or "")[:1200]


# ---------------------------------------------------------------------------
# 预算
# ---------------------------------------------------------------------------

@dataclass
class Budget:
    nmax: int = 25
    lmax: int = 10
    tmax: int = 0
    verifier_used: int = 0
    llm_used: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def can_verify(self) -> bool:
        return self.verifier_used < self.nmax

    def can_ask(self) -> bool:
        if self.llm_used >= self.lmax:
            return False
        if self.tmax and self.total_tokens >= self.tmax:
            return False
        return True

    def as_dict(self) -> Dict[str, Any]:
        return {"nmax": self.nmax, "lmax": self.lmax, "tmax": self.tmax,
                "verifier_used": self.verifier_used, "llm_used": self.llm_used,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens}


# ---------------------------------------------------------------------------
# 状态与缓存
# ---------------------------------------------------------------------------

# 状态 = 每个槽的候选下标;-1 表示该槽还没填
State = Tuple[int, ...]


def fill_state(scaffold: Scaffold, pool: SlotPool, state: State) -> str:
    exprs = []
    for i, idx in enumerate(state):
        if 0 <= idx < len(pool.cands[i]):
            exprs.append(pool.cands[i][idx])
        else:
            exprs.append("")
    return scaffold.fill(exprs)


class VerifyCache:
    def __init__(self, verifier: DafnyVerifier, timeout_s: float, budget: Budget):
        self.v = verifier
        self.timeout_s = float(timeout_s)
        self.budget = budget
        self.store: Dict[Tuple[str, State], DafnyResult] = {}
        self.hits = 0

    def get(self, key_task: str, src: str, state: State) -> DafnyResult:
        key = (key_task, state)
        if key in self.store:
            self.hits += 1
            return self.store[key]
        self.budget.verifier_used += 1
        res = self.v.verify(src, timeout_s=self.timeout_s, label=f"bench_{key_task}")
        self.store[key] = res
        return res


# ---------------------------------------------------------------------------
# 询问模型
# ---------------------------------------------------------------------------

class ModelCallFailed(RuntimeError):
    """模型调用本身失败(HTTP 错误、余额不足、key 无效、网络不通)。

    必须**立刻中止实验**,不能继续跑出"全 0%"的假结果 ——
    早期版本把这类错误吞掉,导致一次余额不足被显示成"VPR=0%,实验完成"。
    """


def ask_model(client: LLMClient, task: BenchTask, scaffold: Scaffold, pool: SlotPool,
              budget: Budget, feedback: str = "", n_per_slot: int = 3
              ) -> Tuple[Dict[int, List[str]], Dict[str, Any]]:
    if getattr(client, "fixture", False):
        # 离线夹具(client 或 test 脚本)不充当策略模型:直接返回空,不计数、不写转录。
        return {}, {"fixture": True, "note": "夹具客户端不参与精化"}
    prompt = build_prompt(task, scaffold, n_per_slot, feedback)
    res = client.complete(prompt, system=SYSTEM, kind="propose_invariants")
    budget.llm_used += 1
    budget.prompt_tokens += res.prompt_tokens
    budget.completion_tokens += res.completion_tokens
    if res.error:
        # 失败必须炸出来,不能当成"这题没做出来"
        raise ModelCallFailed(f"{client.backend}/{client.model}: {res.error}")
    got = parse_slot_proposals(res.text, scaffold.n_slots)
    return got, res.as_dict()


# ---------------------------------------------------------------------------
# 一次运行
# ---------------------------------------------------------------------------

@dataclass
class BenchRun:
    task_id: str
    test_file: str
    complexity: str
    n_slots: int
    mechanism: str
    model: str
    verified: bool
    filled: List[str]
    reference: List[str]
    matched_reference: int
    verifier_calls: int
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    wall_s: float
    backend: str = ""                          # 提供商:deepseek / openai / anthropic
    claimed_slots: Optional[int] = None        # 模型实际给了几个槽的建议
    outcome: str = "failed"                    # verified | failed | unverifiable | error
    verifier_status: str = ""
    timed_out: bool = False
    errors: List[str] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def as_dict(self) -> Dict[str, Any]:
        d = dict(self.__dict__)
        d["total_tokens"] = self.total_tokens
        return d


def run_task(task: BenchTask, mechanism: str, client: LLMClient, verifier: DafnyVerifier,
             nmax: int = 25, lmax: int = 10, n_per_slot: int = 3,
             timeout_s: float = 60.0, seed: int = 0,
             precomputed: Optional[Dict[int, List[str]]] = None
             ) -> BenchRun:
    t0 = time.time()
    scaffold = make_scaffold(task)
    pool = SlotPool(scaffold.n_slots)
    budget = Budget(nmax=nmax, lmax=lmax)
    cache = VerifyCache(verifier, timeout_s, budget)
    errs: List[str] = []

    # ---- 阶段 1:模型为每个槽提候选 ----
    if precomputed:
        for k, v in precomputed.items():
            pool.add(int(k), v)
    else:
        got, meta = ask_model(client, task, scaffold, pool, budget, "", n_per_slot)
        if meta.get("error"):
            errs.append(str(meta["error"]))
        for k, v in got.items():
            pool.add(k, v)
    if pool.total() == 0:
        return BenchRun(task.task_id, task.test_file, task.complexity, scaffold.n_slots,
                        mechanism, client.model, False, [], scaffold.reference, 0,
                        budget.verifier_used, budget.llm_used, budget.prompt_tokens,
                        budget.completion_tokens, round(time.time() - t0, 3),
                        errors=errs + ["模型没有产出任何可用候选"])

    # ---- 阶段 2:搜索 ----
    # 状态初始:全空槽
    start: State = tuple([-1] * scaffold.n_slots)
    src0 = fill_state(scaffold, pool, start)
    res0 = cache.get(task.task_id, src0, start)
    best_state, best_score, best_res = start, reward(res0), res0

    if mechanism == "naive_refine":
        best_state, best_score, best_res = _naive(task, scaffold, pool, cache, budget,
                                                  client, best_state, best_score, best_res,
                                                  errs, n_per_slot, timeout_s)
    elif mechanism == "omcps_mcts":
        best_state, best_score, best_res = _mcts(task, scaffold, pool, cache, budget,
                                                 client, best_state, best_score, best_res,
                                                 errs, n_per_slot, seed)
    elif mechanism == "random_search":
        best_state, best_score, best_res = _random_search(task, scaffold, pool, cache, budget,
                                                          client, best_state, best_score,
                                                          best_res, errs, n_per_slot, seed)
    else:
        raise ValueError(f"未知机制:{mechanism}")

    filled = [pool.cands[i][best_state[i]] if 0 <= best_state[i] < len(pool.cands[i]) else ""
              for i in range(scaffold.n_slots)]
    ref_norm = [_norm(r) for r in scaffold.reference]
    matched = sum(1 for i, f in enumerate(filled) if _norm(f) in ref_norm)

    verified = bool(best_res and best_res.clean)
    if verified:
        outcome = "verified"
    elif best_res is not None and (
            getattr(best_res, "timed_out", False)
            or any("timed out" in (e.message or "") for e in (best_res.errors or []))):
        # 验证器超时 != 证明失败:必须单列,否则会压住 VPR 上限
        outcome = "unverifiable"
    elif best_res is None:
        outcome = "error"
    else:
        outcome = "failed"
    return BenchRun(
        task_id=task.task_id, test_file=task.test_file, complexity=task.complexity,
        n_slots=scaffold.n_slots, mechanism=mechanism, model=client.model,
        verified=verified, filled=filled,
        reference=scaffold.reference, matched_reference=matched,
        verifier_calls=budget.verifier_used, llm_calls=budget.llm_used,
        prompt_tokens=budget.prompt_tokens, completion_tokens=budget.completion_tokens,
        wall_s=round(time.time() - t0, 3), backend=getattr(client, "backend", ""),
        claimed_slots=pool.n_slots,
        outcome=outcome,
        verifier_status=(getattr(best_res, "status", "") if best_res else ""),
        timed_out=bool(getattr(best_res, "timed_out", False) if best_res else False),
        errors=errs[:5],
    )


# ---------------------------------------------------------------------------
# 机制 1:逐槽贪婪 + 报错反馈
# ---------------------------------------------------------------------------

def _try_state(task: BenchTask, scaffold: Scaffold, pool: SlotPool, cache: VerifyCache,
               state: State) -> Tuple[float, DafnyResult]:
    src = fill_state(scaffold, pool, state)
    res = cache.get(task.task_id, src, state)
    return reward(res), res


def _naive(task: BenchTask, scaffold: Scaffold, pool: SlotPool, cache: VerifyCache,
           budget: Budget, client: LLMClient, best_state: State, best_score: float,
           best_res: Optional[DafnyResult], errs: List[str], n_per_slot: int,
           timeout_s: float) -> Tuple[State, float, Optional[DafnyResult]]:
    """对照条件:逐槽填充,只接受**不倒退**的候选;失败后把报错喂回模型要新候选。

    关键教训(踩过两次):接受判据不能用"严格变好"。
    空洞的骨架与"只填对一条"的候选,奖励常常相同(都剩 1 个错误),
    严格判据会让基线下任何一步都迈不出去,表现为"一个槽都没填就退出"。
    真实实验里那会把基线做残,比出来的差距不诚实。
    """
    def try_state(state: State) -> Tuple[float, DafnyResult]:
        src = fill_state(scaffold, pool, state)
        res = cache.get(task.task_id, src, state)
        return reward(res), res

    def filling_neighbors(state: State) -> List[State]:
        """尽量一次填更多槽:先给全部空槽各填一个候选;不够再逐槽补。"""
        out: List[State] = []
        empty = [i for i, v in enumerate(state) if v < 0]
        for order in ([empty] if len(empty) > 3 else [empty, empty[:1]]):
            cur = list(state)
            for slot in order:
                if pool.cands[slot]:
                    cur[slot] = 0
            out.append(tuple(cur))
        for slot in empty:
            for ci in range(len(pool.cands[slot])):
                cand = list(state)
                cand[slot] = ci
                out.append(tuple(cand))
        return out

    while budget.can_verify():
        improved = False
        for cand in filling_neighbors(best_state):
            if not budget.can_verify():
                break
            if cand == best_state:
                continue
            sc, res = try_state(cand)
            # 不倒退即可接受(>=)。严格要求变好会让基线在平地上卡死。
            if sc >= best_score - 1e-9 and sum(1 for v in cand if v >= 0) > sum(1 for v in best_state if v >= 0):
                best_state, best_score, best_res = cand, sc, res
                improved = True
                break
            if sc > best_score + 1e-9:
                best_state, best_score, best_res = cand, sc, res
                improved = True
                break
        if best_res is not None and best_res.clean:
            return best_state, best_score, best_res
        if not improved:
            # 槽都填满了还不过 -> 请模型带着报错提新候选
            if not budget.can_ask():
                break
            got, meta = ask_model(client, task, scaffold, pool, budget,
                                  error_text(best_res), n_per_slot)
            if meta.get("error"):
                errs.append(str(meta["error"]))
            added = sum(pool.add(int(k), v) for k, v in got.items() if str(k).isdigit())
            if added == 0:
                break
    return best_state, best_score, best_res


# ---------------------------------------------------------------------------
# 机制 2:MCTS + 报错反馈
# ---------------------------------------------------------------------------

def _mcts(task: BenchTask, scaffold: Scaffold, pool: SlotPool, cache: VerifyCache,
          budget: Budget, client: LLMClient, best_state: State, best_score: float,
          best_res: Optional[DafnyResult], errs: List[str], n_per_slot: int,
          seed: int) -> Tuple[State, float, Optional[DafnyResult]]:
    """MCTS:**从 LLM 给的完整提案出发**,动作 = 替换某个槽的候选。

    为什么不能从"全空槽"出发(实测教训):
      槽数是问题深度。5~8 个槽意味着树要爬到第 5~8 层才可能出现完整候选,
      而每次扩展要花一次真 Dafny 验证(0.9~30 s)。实测 Nmax=80 时它只填满 3 个槽,
      而"一次填满再改"只用 2 次就验过。
      论文里 MCTS 也是**在 LLM 给出的完整提案上做变异**,不是从零爬。

    LLM 后续精化产生的新候选会追加进池子,成为新的可选动作。
    """
    import math
    import random
    rng = random.Random(seed)

    def full_fill(state: State) -> State:
        """把还没填的槽各填上第一个候选,得到一个**完整**状态。"""
        cur = list(state)
        for i in range(scaffold.n_slots):
            if cur[i] < 0 and pool.cands[i]:
                cur[i] = 0
        return tuple(cur)

    def neighbors(state: State) -> List[State]:
        out = []
        for slot in range(scaffold.n_slots):
            for ci in range(len(pool.cands[slot])):
                if ci == state[slot]:
                    continue
                cand = list(state)
                cand[slot] = ci
                out.append(tuple(cand))
        return out

    class N:
        __slots__ = ("state", "parent", "children", "untried", "n", "w", "res")

        def __init__(self, state, parent, untried):
            self.state, self.parent, self.children = state, parent, []
            self.untried, self.n, self.w, self.res = untried, 0, 0.0, None

    def ucb(node: N, c: float = 1.2) -> float:
        if node.n == 0:
            return float("inf")
        pn = node.parent.n if node.parent else node.n
        return node.w / node.n + c * math.sqrt(math.log(pn + 1) / node.n)

    # 根 = LLM 完整提案(所有槽都填上)
    root_state = full_fill(best_state)
    if root_state != best_state:
        sc0, res0 = _try_state(task, scaffold, pool, cache, root_state)
        best_state, best_score, best_res = root_state, sc0, res0
        if res0.clean:
            return best_state, best_score, best_res

    root = N(best_state, None, neighbors(best_state))
    since_ask = 0
    while budget.can_verify():
        node = root
        while not node.untried and node.children:
            node = max(node.children, key=lambda x: ucb(x))
        moved = False
        while node.untried:
            cs = node.untried.pop(0)
            child = N(cs, node, neighbors(cs))
            node.children.append(child)
            node = child
            moved = True
            break
        if not moved and not node.children:
            break
        sc, res = _try_state(task, scaffold, pool, cache, node.state)
        node.res = res
        nd: Optional[N] = node
        while nd is not None:
            nd.n += 1
            nd.w += sc
            nd = nd.parent
        if sc > best_score + 1e-9:
            best_state, best_score, best_res = node.state, sc, res
        if res.clean:
            return best_state, best_score, best_res
        since_ask += 1
        if since_ask >= 5 and budget.can_ask():
            since_ask = 0
            got, meta = ask_model(client, task, scaffold, pool, budget,
                                  error_text(best_res), n_per_slot)
            if meta.get("error"):
                errs.append(str(meta["error"]))
            added = 0
            for k, v in got.items():
                if str(k).isdigit():
                    added += pool.add(int(k), v)
            if added:
                node.untried = [ns for ns in neighbors(node.state) if ns not in node.untried]
    return best_state, best_score, best_res


# ---------------------------------------------------------------------------
# 机制 3:随机搜索(消融对照)
# ---------------------------------------------------------------------------

def _random_search(task: BenchTask, scaffold: Scaffold, pool: SlotPool, cache: VerifyCache,
                   budget: Budget, client: LLMClient, best_state: State, best_score: float,
                   best_res: Optional[DafnyResult], errs: List[str], n_per_slot: int,
                   seed: int) -> Tuple[State, float, Optional[DafnyResult]]:
    """消融对照:和 MCTS **同起点、同动作集、同预算**,只把 UCB 换成随机选择。

    公平性要求(这是这个实验能不能成立的关键):
      · 起点相同:都从"每槽填第一个候选"的完整提案出发
      · 动作相同:都是"改一个槽的候选"
      · 预算相同:同样的 Nmax 与 Lmax
      · 精化节奏相同:同样每 5 次验证问一次模型
    唯一的区别就是:选哪个槽、换成哪个候选 —— 随机,而不是 UCB。

    若这样跑出来和 MCTS 差不多,说明收益来自"多采样",不是"树搜索"。
    """
    import random
    rng = random.Random(seed + 7919)

    def full_fill(state: State) -> State:
        cur = list(state)
        for i in range(scaffold.n_slots):
            if cur[i] < 0 and pool.cands[i]:
                cur[i] = 0
        return tuple(cur)

    cur_state = full_fill(best_state)
    if cur_state != best_state:
        sc0, res0 = _try_state(task, scaffold, pool, cache, cur_state)
        best_state, best_score, best_res = cur_state, sc0, res0
        if res0.clean:
            return best_state, best_score, best_res
    cur_score = best_score
    since_ask = 0

    while budget.can_verify():
        slot = rng.randrange(scaffold.n_slots)
        if not pool.cands[slot]:
            continue
        ci = rng.randrange(len(pool.cands[slot]))
        cand = list(cur_state)
        cand[slot] = ci
        cand = tuple(cand)
        if cand == cur_state:
            continue

        sc, res = _try_state(task, scaffold, pool, cache, cand)
        if sc > best_score + 1e-9:
            best_state, best_score, best_res = cand, sc, res
        if res.clean:
            return best_state, best_score, best_res
        # 随机游走:不倒退就走过去(与 MCTS 的"扩展后回填"不同,这里没有树)
        if sc >= cur_score - 1e-9:
            cur_state, cur_score = cand, sc

        since_ask += 1
        if since_ask >= 5 and budget.can_ask():
            since_ask = 0
            got, meta = ask_model(client, task, scaffold, pool, budget,
                                  error_text(best_res), n_per_slot)
            if meta.get("error"):
                errs.append(str(meta["error"]))
            for k, v in got.items():
                if str(k).isdigit():
                    pool.add(int(k), v)
    return best_state, best_score, best_res


# ---------------------------------------------------------------------------
# 实验编排
# ---------------------------------------------------------------------------

def _agg(rows: Sequence[BenchRun]) -> Dict[str, Any]:
    n = len(rows) or 1
    vpr = sum(1 for r in rows if r.verified) / n
    return {"trials": len(rows),
            "VPR": round(vpr, 4), "VPR_pct": round(100 * vpr, 2),
            "mean_verifier_calls": round(sum(r.verifier_calls for r in rows) / n, 2),
            "mean_llm_calls": round(sum(r.llm_calls for r in rows) / n, 2),
            "mean_total_tokens": round(sum(r.total_tokens for r in rows) / n, 1),
            "mean_slots": round(sum(r.n_slots for r in rows) / n, 2),
            "mean_wall_s": round(sum(r.wall_s for r in rows) / n, 2)}


def run_benchmark(task_ids: Optional[Sequence[str]] = None,
                  min_inv: int = 1, max_inv: int = 2, limit: int = 8,
                  mechanisms: Sequence[str] = ("naive_refine", "omcps_mcts"),
                  client: Optional[LLMClient] = None,
                  verifier: Optional[DafnyVerifier] = None,
                  nmax: int = 25, lmax: int = 10, n_per_slot: int = 3,
                  timeout_s: float = 60.0, data_path: Optional[str] = None,
                  progress=None) -> Dict[str, Any]:
    tasks = load(data_path, min_invariants=min_inv, max_invariants=max_inv, limit=limit)
    if task_ids:
        tasks = [t for t in tasks if t.task_id in set(task_ids)]
    rows: List[BenchRun] = []
    t0 = time.time()
    for t in tasks:
        for mech in mechanisms:
            if progress:
                progress(f"{t.task_id} ({t.complexity}, {t.n_invariants} 槽) / {mech}")
            rows.append(run_task(t, mech, client, verifier, nmax=nmax, lmax=lmax,
                                 n_per_slot=n_per_slot, timeout_s=timeout_s))
    out = {
        "tool": "omcps_v2_dafnybench",
        "client": client.describe() if client else None,
        "params": {"min_inv": min_inv, "max_inv": max_inv, "limit": limit,
                   "mechanisms": list(mechanisms), "nmax": nmax, "lmax": lmax},
        "runs": [r.as_dict() for r in rows],
        "aggregate": {m: _agg([r for r in rows if r.mechanism == m]) for m in mechanisms},
        "wall_seconds": round(time.time() - t0, 2),
        "caveats": [
            "槽位数由 ground_truth 给定:系统预先知道需要几条不变式(比论文宽松)。",
            "骨架只处理单行不变式;跨行不变式解析不到。",
            "少数任务空不变式也能通过,会使 VPR 略虚高。",
            "策略模型若未真实配置,结果不得作为实验证据。",
        ],
    }
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="DafnyBench 实验(骨架驱动)")
    ap.add_argument("--min-inv", type=int, default=1)
    ap.add_argument("--max-inv", type=int, default=2)
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--mechanisms", default="naive_refine,omcps_mcts")
    ap.add_argument("--nmax", type=int, default=25)
    ap.add_argument("--lmax", type=int, default=10)
    ap.add_argument("--n-per-slot", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--dafny", default=None)
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--model", default="")
    ap.add_argument("--fixture", default=None)
    ap.add_argument("--replay", default=None)
    ap.add_argument("--data", default=None)
    ap.add_argument("--transcript", default="artifacts/transcript_bench.jsonl")
    ap.add_argument("--out", default="results/benchmark_v2.json")
    a = ap.parse_args()

    try:
        client = LLMClient(backend=a.backend, model=a.model, fixture_path=a.fixture,
                           replay_path=a.replay, transcript=Transcript(a.transcript))
    except Exception as exc:                                                # noqa: BLE001
        print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2))
        raise SystemExit(2)
    try:
        v = DafnyVerifier(dafny=a.dafny, timeout_s=a.timeout, artifacts_dir="artifacts")
    except DafnyUnavailable as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2))
        raise SystemExit(2)

    res = run_benchmark(mechanisms=a.mechanisms.split(","), client=client, verifier=v,
                        min_inv=a.min_inv, max_inv=a.max_inv, limit=a.limit,
                        nmax=a.nmax, lmax=a.lmax, n_per_slot=a.n_per_slot,
                        timeout_s=a.timeout, data_path=a.data,
                        progress=lambda m: print(f"  · {m}", flush=True))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({k: res[k] for k in
                                       ("client", "params", "aggregate", "wall_seconds", "caveats")},
                                      ensure_ascii=False, indent=2), encoding="utf-8")
    Path(a.out + ".full").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"aggregate": res["aggregate"], "wall_seconds": res["wall_seconds"],
                      "out": a.out}, ensure_ascii=False, indent=2))
