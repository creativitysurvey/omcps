#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
runner_bench.py —— DafnyBench Verification-Guided Proof Synthesis Engine (v3 / EL-MCTS)
=======================================================================================
Supports two evaluation modes:
  1. `loop_block` (Zero-Oracle Free-Form Mode — primary NeurIPS/ICLR setting):
     Operates strictly on `hints_removed` with one `// @@LOOP_k@@` marker per `while`
     loop. The system never sees the ground-truth invariant count. States are canonical
     sets of invariant clauses per loop; actions are Add, Replace, Drop, and JointPatch.
  2. `oracle_slot` (Controlled Fixed-Slot Mode — multi-line safe):
     Uses ground-truth slot count/positions extracted cleanly via multi-line parser.

Supported mechanisms (all share identical verifier, backdoor filter, and budgets):
  - `one_shot`          : Single initial LLM proposal verified once.
  - `best_of_n`         : Independent LLM resampling up to Lmax (no error feedback).
  - `iterative_repair`  : True revising error-feedback loop (alias: `naive_refine`).
  - `random_hill_climb` : Non-decreasing random local search (alias: `random_search`).
  - `el_mcts`           : Error-Localized Progressive-Widening MCTS (alias: `omcps_mcts`).
  - `mcts_uniform`      : Strict single-variable UCB ablation (same tree/PW/loc/dedup,
                          only replacing UCB child selection with uniform random choice).
  - `el_mcts_no_loc`    : Ablation disabling error-localized action prioritization.
  - `el_mcts_no_pw`     : Ablation disabling progressive widening (full-width root first).
  - `el_mcts_raw_reward`: Ablation using raw 1/(1+E) instead of shaped reward.
  - `el_mcts_no_joint`  : Ablation disabling multi-slot/multi-clause JointPatch (& Drop).
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple, Union

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
_BASE = os.environ.get("OMCPS_BASE", str(_HERE.parent / "omcps"))
if _BASE not in sys.path:
    sys.path.append(_BASE)

try:
    from dafny_engine import DafnyUnavailable, DafnyResult, DafnyVerifier, scan_backdoors
except ModuleNotFoundError as exc:                                          # pragma: no cover
    raise SystemExit(f"找不到 Dafny 引擎({_BASE});用 OMCPS_BASE 指定。原始错误:{exc}")

from llm_client import LLMClient, Transcript
from proposer import parse_proposals, _norm
from dafnybench import BenchTask, LoopScaffold, Scaffold, load, make_loop_scaffold, make_scaffold

if "dafnybench" not in sys.modules:                                          # pragma: no cover
    raise SystemExit("dafnybench 模块未加载")


# ---------------------------------------------------------------------------
# 提示词
# ---------------------------------------------------------------------------

SYSTEM_SLOT = """You are an expert Dafny programmer.

You are given a Dafny program in which loop invariants have been REMOVED and
replaced by slot markers of the form `// @@SLOT_k@@`. Each marker sits exactly
where an `invariant` clause must go.

Your task: propose, for each slot, Dafny boolean expressions that could serve as
that loop invariant.

Rules:
1. Answer with a JSON object mapping slot index (as a string) to a LIST of candidate
   expressions: {"0": ["expr A", "expr B"], "1": ["expr C"]}
2. Order each slot's list from MOST likely to LEAST likely.
3. Each expression must be a complete boolean expression in terms of the variables in
   scope at that point (parameters, locals, fields, and any function/predicate defined
   in the file).
4. Do NOT include the keyword `invariant`. Do NOT include `requires`/`ensures`.
5. NEVER use `assume`, `{:axiom}`, `{:verify false}` or `{:extern}` — these are
   verification bypasses and will be rejected.
6. Give 2-4 genuinely different candidates per slot.
7. No prose, no markdown fences.
"""

SYSTEM_LOOP = """You are an expert Dafny programmer.

You are given a Dafny program whose `while` loop invariants have been REMOVED and
marked with `// @@LOOP_k@@` right before each loop body `{`. You are NOT told how
many invariants each loop needs.

Your task: for each loop marker `k`, propose:
  - `primary`: a complete ordered LIST of Dafny boolean expressions that TOGETHER
    form a sufficient loop invariant set for loop `k`;
  - `alternatives`: additional candidate boolean expressions (strengthenings,
    boundary conditions, quantifiers, or alternative formulations) that could help
    repair verification failures.

Rules:
1. Answer with a JSON object mapping loop index (string) to an object:
   {"0": {"primary": ["expr 1", "expr 2"], "alternatives": ["expr 3", "expr 4"]}}
   (A flat list {"0": ["expr 1", "expr 2"]} is also accepted as `primary`.)
2. Do NOT include the keyword `invariant`. Do NOT include `requires`/`ensures`.
3. NEVER use `assume`, `{:axiom}`, `{:verify false}` or `{:extern}`.
4. Keep expressions concise, syntactically valid Dafny boolean expressions in scope.
5. No prose, no markdown fences.
"""

# Backward compatibility alias
SYSTEM = SYSTEM_SLOT

_BYPASS_RE = re.compile(r"assume\b|\{:\s*axiom|\{:\s*verify\s+false|\{:\s*extern", re.I)


def _truncate_source(src: str, marker_pat: str, max_chars: int = 6000) -> str:
    if len(src) <= max_chars:
        return src
    hits = [m.start() for m in re.finditer(marker_pat, src)]
    if not hits:
        return src[:max_chars]
    lo = max(0, hits[0] - 2500)
    hi = min(len(src), hits[-1] + 1800)
    prefix = "// ...(program head omitted)...\n" if lo > 0 else ""
    suffix = "\n// ...(program tail omitted)..." if hi < len(src) else ""
    return prefix + src[lo:hi] + suffix


def build_prompt(task: BenchTask, scaffold: Scaffold, n_per_slot: int = 3,
                 feedback: str = "", current_code: str = "") -> str:
    src = _truncate_source(scaffold.template, r"@@SLOT_\d+@@")
    lines = [
        f"## Program (file: {task.test_file})",
        "```dafny", src.strip(), "```",
        "",
        f"## Slots to fill: {scaffold.n_slots}",
        f"Propose {n_per_slot} candidate expression(s) for EACH slot.",
    ]
    if current_code:
        lines += [
            "",
            "## Current candidate program (failed verification)",
            "```dafny", _truncate_source(current_code, r"\binvariant\b", 4500).strip(), "```",
        ]
    if feedback:
        lines += [
            "",
            "## Dafny verifier errors",
            "```", feedback.strip()[:2200], "```",
            "Revise failing slots and propose improved candidates (ordered best-first).",
        ]
    return "\n".join(lines)


def build_loop_prompt(task: BenchTask, scaffold: LoopScaffold, n_alts: int = 4,
                      feedback: str = "", current_code: str = "") -> str:
    src = _truncate_source(scaffold.template, r"@@LOOP_\d+@@")
    lines = [
        f"## Program (file: {task.test_file})",
        "```dafny", src.strip(), "```",
        "",
        f"## Loops to annotate: {scaffold.n_loops} (indices 0..{max(0, scaffold.n_loops - 1)})",
        f"For each loop, provide `primary` (sufficient invariant set) and up to {n_alts} `alternatives`.",
    ]
    if current_code:
        lines += [
            "",
            "## Current candidate program (failed verification)",
            "```dafny", _truncate_source(current_code, r"\binvariant\b", 4500).strip(), "```",
        ]
    if feedback:
        lines += [
            "",
            "## Dafny verifier errors",
            "```", feedback.strip()[:2200], "```",
            "Repair the failing invariants: remove or fix invariants that fail entry/maintenance, "
            "and add missing invariants needed to prove the postcondition.",
        ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 候选池与解析
# ---------------------------------------------------------------------------

def _clean_expr(expr: str) -> str:
    k = _norm(expr)
    k = re.sub(r"^invariant\s+", "", k, flags=re.I).strip().rstrip(";")
    if not k or len(k) > 360:
        return ""
    if _BYPASS_RE.search(k):
        return ""
    return k


@dataclass
class SlotPool:
    """Candidate expressions per slot (used in `oracle_slot` mode)."""
    n_slots: int
    cands: List[List[str]] = field(default_factory=list)
    seen: List[set] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.cands:
            self.cands = [[] for _ in range(self.n_slots)]
        if not self.seen:
            self.seen = [set() for _ in range(self.n_slots)]

    def add(self, slot: int, exprs: Sequence[str]) -> int:
        if not (0 <= slot < self.n_slots):
            return 0
        added = 0
        for e in exprs:
            k = _clean_expr(e)
            if not k or k in self.seen[slot]:
                continue
            self.seen[slot].add(k)
            self.cands[slot].append(k)
            added += 1
        return added

    def index_of(self, slot: int, expr: str) -> Optional[int]:
        k = _clean_expr(expr)
        if not k or not (0 <= slot < self.n_slots):
            return None
        try:
            return self.cands[slot].index(k)
        except ValueError:
            return None

    def total(self) -> int:
        return sum(len(c) for c in self.cands)

    def describe(self) -> Dict[str, Any]:
        return {"n_slots": self.n_slots, "per_slot": [len(c) for c in self.cands],
                "total": self.total()}


@dataclass
class LoopPool:
    """Candidate invariant clauses per `while` loop (used in `loop_block` mode)."""
    n_loops: int
    cands: List[List[str]] = field(default_factory=list)
    seen: List[set] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.cands:
            self.cands = [[] for _ in range(self.n_loops)]
        if not self.seen:
            self.seen = [set() for _ in range(self.n_loops)]

    def add_and_get_indices(self, loop_idx: int, exprs: Sequence[str]) -> Tuple[List[int], int]:
        if not (0 <= loop_idx < self.n_loops):
            return [], 0
        idxs: List[int] = []
        added = 0
        for e in exprs:
            k = _clean_expr(e)
            if not k:
                continue
            if k not in self.seen[loop_idx]:
                self.seen[loop_idx].add(k)
                self.cands[loop_idx].append(k)
                added += 1
            idx = self.cands[loop_idx].index(k)
            if idx not in idxs:
                idxs.append(idx)
        return idxs, added

    def total(self) -> int:
        return sum(len(c) for c in self.cands)


def parse_slot_proposals(text: str, n_slots: int) -> Dict[int, List[str]]:
    """Parse JSON object `{"0": ["expr A", ...], ...}` with graceful fallbacks."""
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
                    if isinstance(v, dict):
                        v = list(v.get("primary", [])) + list(v.get("alternatives", []))
                    elif isinstance(v, str):
                        v = [v]
                    if isinstance(v, list):
                        out[idx] = [str(x) for x in v if str(x).strip()]
                if out:
                    return out
        except json.JSONDecodeError:
            pass

    items, _ = parse_proposals(cleaned)
    if items:
        per = max(1, len(items) // max(1, n_slots))
        for i in range(n_slots):
            chunk = items[i * per:(i + 1) * per]
            if chunk:
                out[i] = [c["expr"] for c in chunk]
    return out


def parse_loop_proposals(text: str, n_loops: int) -> Dict[int, Dict[str, List[str]]]:
    """Parse `{"0": {"primary": [...], "alternatives": [...]}}` (or flat list fallback)."""
    if not text or not text.strip():
        return {}
    cleaned = re.sub(r"```(?:json)?", "", text).replace("```", "")
    out: Dict[int, Dict[str, List[str]]] = {}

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
                    if isinstance(v, dict):
                        prim = v.get("primary", [])
                        alts = v.get("alternatives", [])
                        if isinstance(prim, str):
                            prim = [prim]
                        if isinstance(alts, str):
                            alts = [alts]
                        out[idx] = {
                            "primary": [str(x) for x in prim if str(x).strip()],
                            "alternatives": [str(x) for x in alts if str(x).strip()],
                        }
                    elif isinstance(v, list):
                        out[idx] = {
                            "primary": [str(x) for x in v if str(x).strip()],
                            "alternatives": [],
                        }
                    elif isinstance(v, str) and v.strip():
                        out[idx] = {"primary": [v.strip()], "alternatives": []}
                if out:
                    return out
        except json.JSONDecodeError:
            pass

    items, _ = parse_proposals(cleaned)
    if items and n_loops > 0:
        per = max(1, len(items) // n_loops)
        for i in range(n_loops):
            chunk = items[i * per:(i + 1) * per]
            if chunk:
                out[i] = {"primary": [c["expr"] for c in chunk], "alternatives": []}
    return out


# ---------------------------------------------------------------------------
# 奖励、错误格式化与预算
# ---------------------------------------------------------------------------

def reward(res: DafnyResult, shaped: bool = True) -> float:
    return res.shaped_reward() if shaped else res.error_score()


def error_text(res: Optional[DafnyResult]) -> str:
    if res is None:
        return ""
    if res.errors:
        return "\n".join(
            f"{e.file}({e.line},{e.col}) [{e.category}]: {e.kind}: {e.message}"
            for e in res.errors[:8]
        )
    return (res.stdout or res.stderr or "")[:1200]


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

SlotState = Tuple[int, ...]
LoopState = Tuple[Tuple[int, ...], ...]
State = Union[SlotState, LoopState]


def canonical_loop_state(loops: Sequence[Sequence[int]]) -> LoopState:
    """Canonicalize each loop's clause set as a sorted deduplicated tuple of indices."""
    return tuple(tuple(sorted(set(c for c in grp if c >= 0))) for grp in loops)


def fill_slot_state(scaffold: Scaffold, pool: SlotPool, state: SlotState) -> Tuple[str, Dict[int, int]]:
    exprs = [
        pool.cands[i][idx] if 0 <= idx < len(pool.cands[i]) else ""
        for i, idx in enumerate(state)
    ]
    return scaffold.fill_with_map(exprs)


def fill_loop_state(
    scaffold: LoopScaffold, pool: LoopPool, state: LoopState
) -> Tuple[str, Dict[int, Tuple[int, int]], Dict[int, Tuple[int, int]]]:
    clauses_per_loop = [
        [pool.cands[k][ci] for ci in state[k] if 0 <= ci < len(pool.cands[k])]
        for k in range(scaffold.n_loops)
    ]
    return scaffold.fill_with_map(clauses_per_loop)


# Backward-compatible helper
def fill_state(scaffold: Scaffold, pool: SlotPool, state: SlotState) -> str:
    src, _ = fill_slot_state(scaffold, pool, state)
    return src


class VerifyCache:
    def __init__(self, verifier: DafnyVerifier, timeout_s: float, budget: Budget):
        self.v = verifier
        self.timeout_s = float(timeout_s)
        self.budget = budget
        self.store: Dict[Tuple[str, Any], Tuple[DafnyResult, Any]] = {}
        self.hits = 0

    def get(self, key_task: str, src: str, state: Any, meta: Any = None) -> Tuple[DafnyResult, Any]:
        key = (key_task, state)
        if key in self.store:
            self.hits += 1
            return self.store[key]
        self.budget.verifier_used += 1
        res = self.v.verify(src, timeout_s=self.timeout_s, label=f"bench_{key_task}")
        self.store[key] = (res, meta)
        return res, meta


# ---------------------------------------------------------------------------
# 询问模型
# ---------------------------------------------------------------------------

class ModelCallFailed(RuntimeError):
    """模型调用本身失败(HTTP 错误、余额不足、key 无效、网络不通)。"""


def ask_model_slots(
    client: LLMClient, task: BenchTask, scaffold: Scaffold, budget: Budget,
    feedback: str = "", n_per_slot: int = 3, current_code: str = "",
) -> Tuple[Dict[int, List[str]], Dict[str, Any]]:
    if getattr(client, "fixture", False):
        return {}, {"fixture": True, "note": "fixture client does not refine"}
    prompt = build_prompt(task, scaffold, n_per_slot, feedback, current_code=current_code)
    res = client.complete(prompt, system=SYSTEM_SLOT, kind="propose_invariants")
    budget.llm_used += 1
    budget.prompt_tokens += res.prompt_tokens
    budget.completion_tokens += res.completion_tokens
    if res.error:
        raise ModelCallFailed(f"{client.backend}/{client.model}: {res.error}")
    got = parse_slot_proposals(res.text, scaffold.n_slots)
    return got, res.as_dict()


def ask_model_loops(
    client: LLMClient, task: BenchTask, scaffold: LoopScaffold, budget: Budget,
    feedback: str = "", n_alts: int = 4, current_code: str = "",
) -> Tuple[Dict[int, Dict[str, List[str]]], Dict[str, Any]]:
    if getattr(client, "fixture", False):
        return {}, {"fixture": True, "note": "fixture client does not refine"}
    prompt = build_loop_prompt(task, scaffold, n_alts, feedback, current_code=current_code)
    res = client.complete(prompt, system=SYSTEM_LOOP, kind="propose_loop_invariants")
    budget.llm_used += 1
    budget.prompt_tokens += res.prompt_tokens
    budget.completion_tokens += res.completion_tokens
    if res.error:
        raise ModelCallFailed(f"{client.backend}/{client.model}: {res.error}")
    got = parse_loop_proposals(res.text, scaffold.n_loops)
    return got, res.as_dict()


# ---------------------------------------------------------------------------
# 领域适配器:统一 oracle_slot 与 loop_block 两种搜索空间
# ---------------------------------------------------------------------------

class SearchDomain:
    """Abstracts state rendering, error localization, neighbor generation, and LLM refinement."""

    def initial_state(self) -> Any:
        raise NotImplementedError

    def render(self, state: Any) -> Tuple[str, Any]:
        raise NotImplementedError

    def neighbors(
        self, state: Any, res: Optional[DafnyResult], render_meta: Any,
        rng: random.Random, use_error_loc: bool = True, use_drop: bool = True,
    ) -> List[Any]:
        raise NotImplementedError

    def refine_pool(
        self, best_state: Any, best_res: Optional[DafnyResult], budget: Budget,
        errs: List[str],
    ) -> Tuple[int, Optional[Any]]:
        """Query LLM with best state's code + error trace; return (n_added, joint_patch_state)."""
        raise NotImplementedError

    def independent_proposal_state(self, budget: Budget, errs: List[str]) -> Optional[Any]:
        """Independent sample without error feedback (for best_of_n)."""
        raise NotImplementedError

    def format_filled(self, state: Any) -> List[str]:
        raise NotImplementedError


class OracleSlotDomain(SearchDomain):
    def __init__(
        self, task: BenchTask, scaffold: Scaffold, pool: SlotPool,
        client: LLMClient, n_per_slot: int,
    ):
        self.task = task
        self.scaffold = scaffold
        self.pool = pool
        self.client = client
        self.n_per_slot = n_per_slot

    def initial_state(self) -> SlotState:
        return tuple(0 if self.pool.cands[i] else -1 for i in range(self.scaffold.n_slots))

    def render(self, state: SlotState) -> Tuple[str, Dict[int, int]]:
        return fill_slot_state(self.scaffold, self.pool, state)

    def _errored_slots(self, res: Optional[DafnyResult], line_to_slot: Optional[Dict[int, int]]) -> Set[int]:
        if res is None or not line_to_slot:
            return set()
        hits: Set[int] = set()
        for d in res.errors:
            if d.line in line_to_slot:
                hits.add(line_to_slot[d.line])
            elif (d.line - 1) in line_to_slot:
                hits.add(line_to_slot[d.line - 1])
            elif (d.line + 1) in line_to_slot:
                hits.add(line_to_slot[d.line + 1])
        return hits

    def neighbors(
        self, state: SlotState, res: Optional[DafnyResult], render_meta: Any,
        rng: random.Random, use_error_loc: bool = True, use_drop: bool = True,
    ) -> List[SlotState]:
        errored = self._errored_slots(res, render_meta) if use_error_loc else set()
        priority: List[SlotState] = []
        regular: List[SlotState] = []
        for slot in range(self.scaffold.n_slots):
            for ci in range(len(self.pool.cands[slot])):
                if ci == state[slot]:
                    continue
                cand = list(state)
                cand[slot] = ci
                st = tuple(cand)
                if slot in errored:
                    priority.append(st)
                else:
                    regular.append(st)
        rng.shuffle(priority)
        rng.shuffle(regular)
        return priority + regular

    def refine_pool(
        self, best_state: SlotState, best_res: Optional[DafnyResult], budget: Budget,
        errs: List[str],
    ) -> Tuple[int, Optional[SlotState]]:
        if not budget.can_ask():
            return 0, None
        cur_src, _ = self.render(best_state)
        got, meta = ask_model_slots(
            self.client, self.task, self.scaffold, budget,
            feedback=error_text(best_res), n_per_slot=self.n_per_slot,
            current_code=cur_src,
        )
        if meta.get("error"):
            errs.append(str(meta["error"]))
        added = 0
        patch = list(best_state)
        changed = False
        for k, exprs in got.items():
            if not (0 <= k < self.scaffold.n_slots):
                continue
            added += self.pool.add(k, exprs)
            if exprs:
                first_idx = self.pool.index_of(k, exprs[0])
                if first_idx is not None and first_idx != patch[k]:
                    patch[k] = first_idx
                    changed = True
        return added, (tuple(patch) if changed else None)

    def independent_proposal_state(self, budget: Budget, errs: List[str]) -> Optional[SlotState]:
        if not budget.can_ask():
            return None
        got, meta = ask_model_slots(
            self.client, self.task, self.scaffold, budget,
            feedback="", n_per_slot=self.n_per_slot,
        )
        if meta.get("error"):
            errs.append(str(meta["error"]))
        st = [-1] * self.scaffold.n_slots
        for k, exprs in got.items():
            if not (0 <= k < self.scaffold.n_slots):
                continue
            self.pool.add(k, exprs)
            if exprs:
                idx = self.pool.index_of(k, exprs[0])
                if idx is not None:
                    st[k] = idx
        # Fill any missing slot with existing candidate 0 if available
        for i in range(self.scaffold.n_slots):
            if st[i] < 0 and self.pool.cands[i]:
                st[i] = 0
        return tuple(st)

    def format_filled(self, state: SlotState) -> List[str]:
        return [
            self.pool.cands[i][state[i]] if 0 <= state[i] < len(self.pool.cands[i]) else ""
            for i in range(self.scaffold.n_slots)
        ]


class LoopBlockDomain(SearchDomain):
    """Zero-oracle free-form invariant set synthesis per `while` loop."""

    def __init__(
        self, task: BenchTask, scaffold: LoopScaffold, pool: LoopPool,
        initial_sets: List[List[int]], client: LLMClient, n_alts: int = 4,
        max_clauses_per_loop: int = 10,
    ):
        self.task = task
        self.scaffold = scaffold
        self.pool = pool
        self._init_state = canonical_loop_state(initial_sets)
        self.client = client
        self.n_alts = n_alts
        self.max_clauses_per_loop = max_clauses_per_loop

    def initial_state(self) -> LoopState:
        return self._init_state

    def render(self, state: LoopState) -> Tuple[str, Tuple[Dict[int, Tuple[int, int]], Dict[int, Tuple[int, int]]]]:
        src, line_to_clause, loop_lines = fill_loop_state(self.scaffold, self.pool, state)
        return src, (line_to_clause, loop_lines)

    def _localize_errors(
        self, res: Optional[DafnyResult], render_meta: Any,
    ) -> Tuple[Set[Tuple[int, int]], Set[int], bool]:
        """Return (failing_(loop, clause_pos), failing_loops, has_postcondition_err)."""
        if res is None or not render_meta:
            return set(), set(), False
        line_to_clause, _ = render_meta
        bad_clauses: Set[Tuple[int, int]] = set()
        bad_loops: Set[int] = set()
        has_post = False
        for d in res.errors:
            if d.category in ("postcondition", "assertion"):
                has_post = True
            for ln in (d.line, d.line - 1, d.line + 1):
                if ln in line_to_clause:
                    lp, cpos = line_to_clause[ln]
                    bad_clauses.add((lp, cpos))
                    bad_loops.add(lp)
                    break
        return bad_clauses, bad_loops, has_post

    def neighbors(
        self, state: LoopState, res: Optional[DafnyResult], render_meta: Any,
        rng: random.Random, use_error_loc: bool = True, use_drop: bool = True,
    ) -> List[LoopState]:
        bad_clauses, bad_loops, has_post = (
            self._localize_errors(res, render_meta) if use_error_loc
            else (set(), set(), False)
        )
        priority: List[LoopState] = []
        regular: List[LoopState] = []
        seen_local: Set[LoopState] = {state}

        def emit(new_loops: List[List[int]], is_prio: bool) -> None:
            st = canonical_loop_state(new_loops)
            if st in seen_local:
                return
            seen_local.add(st)
            (priority if is_prio else regular).append(st)

        for k in range(self.scaffold.n_loops):
            cur = list(state[k])
            cur_set = set(cur)
            pool_size = len(self.pool.cands[k])

            # 1. Drop failing / over-constraining clauses
            if use_drop and len(cur) > 0:
                for pos, ci in enumerate(cur):
                    nxt = [list(x) for x in state]
                    nxt[k] = [x for x in cur if x != ci]
                    emit(nxt, is_prio=(k, pos) in bad_clauses)

            # 2. Replace an existing clause with an unused candidate
            unused = [ci for ci in range(pool_size) if ci not in cur_set]
            for pos, ci in enumerate(cur):
                is_bad = (k, pos) in bad_clauses
                for alt in unused:
                    nxt = [list(x) for x in state]
                    nxt[k] = [alt if x == ci else x for x in cur]
                    emit(nxt, is_prio=is_bad)

            # 3. Add a new candidate clause to strengthen the invariant set
            if len(cur) < self.max_clauses_per_loop:
                add_prio = has_post or (k in bad_loops) or len(cur) == 0
                for alt in unused:
                    nxt = [list(x) for x in state]
                    nxt[k] = cur + [alt]
                    emit(nxt, is_prio=add_prio)

        rng.shuffle(priority)
        rng.shuffle(regular)
        return priority + regular

    def refine_pool(
        self, best_state: LoopState, best_res: Optional[DafnyResult], budget: Budget,
        errs: List[str],
    ) -> Tuple[int, Optional[LoopState]]:
        if not budget.can_ask():
            return 0, None
        cur_src, _ = self.render(best_state)
        got, meta = ask_model_loops(
            self.client, self.task, self.scaffold, budget,
            feedback=error_text(best_res), n_alts=self.n_alts,
            current_code=cur_src,
        )
        if meta.get("error"):
            errs.append(str(meta["error"]))
        added = 0
        patch_loops = [list(x) for x in best_state]
        changed = False
        for k, bundle in got.items():
            if not (0 <= k < self.scaffold.n_loops):
                continue
            prim_idxs, a1 = self.pool.add_and_get_indices(k, bundle.get("primary", []))
            _, a2 = self.pool.add_and_get_indices(k, bundle.get("alternatives", []))
            added += a1 + a2
            if prim_idxs:
                new_set = sorted(set(prim_idxs[:self.max_clauses_per_loop]))
                if new_set != list(best_state[k]):
                    patch_loops[k] = new_set
                    changed = True
        patch_state = canonical_loop_state(patch_loops) if changed else None
        return added, patch_state

    def independent_proposal_state(self, budget: Budget, errs: List[str]) -> Optional[LoopState]:
        if not budget.can_ask():
            return None
        got, meta = ask_model_loops(
            self.client, self.task, self.scaffold, budget,
            feedback="", n_alts=self.n_alts,
        )
        if meta.get("error"):
            errs.append(str(meta["error"]))
        loops: List[List[int]] = [[] for _ in range(self.scaffold.n_loops)]
        for k, bundle in got.items():
            if not (0 <= k < self.scaffold.n_loops):
                continue
            prim_idxs, _ = self.pool.add_and_get_indices(k, bundle.get("primary", []))
            self.pool.add_and_get_indices(k, bundle.get("alternatives", []))
            loops[k] = prim_idxs[:self.max_clauses_per_loop]
        return canonical_loop_state(loops)

    def format_filled(self, state: LoopState) -> List[str]:
        out: List[str] = []
        for k in range(self.scaffold.n_loops):
            for ci in state[k]:
                if 0 <= ci < len(self.pool.cands[k]):
                    out.append(self.pool.cands[k][ci])
        return out


# ---------------------------------------------------------------------------
# 一次运行结果结构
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
    backend: str = ""
    mode: str = "oracle_slot"
    temperature: Optional[float] = None
    claimed_slots: Optional[int] = None
    outcome: str = "failed"                    # verified | failed | unverifiable | error
    verifier_status: str = ""
    failure_category: str = "failed"
    error_taxonomy: Dict[str, int] = field(default_factory=dict)
    max_tree_depth: int = 0
    unique_states_verified: int = 0
    cache_hits: int = 0
    timed_out: bool = False
    errors: List[str] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def as_dict(self) -> Dict[str, Any]:
        d = dict(self.__dict__)
        d["total_tokens"] = self.total_tokens
        return d


# ---------------------------------------------------------------------------
# 搜索机制实现
# ---------------------------------------------------------------------------

def _eval_state(
    task_id: str, domain: SearchDomain, cache: VerifyCache, state: Any, shaped: bool = True,
) -> Tuple[float, DafnyResult, Any]:
    src, meta = domain.render(state)
    res, cached_meta = cache.get(task_id, src, state, meta=meta)
    return reward(res, shaped=shaped), res, cached_meta


def _run_one_shot(
    task_id: str, domain: SearchDomain, cache: VerifyCache, budget: Budget,
    best_state: Any, best_score: float, best_res: DafnyResult,
) -> Tuple[Any, float, DafnyResult, int]:
    return best_state, best_score, best_res, 0


def _run_best_of_n(
    task_id: str, domain: SearchDomain, cache: VerifyCache, budget: Budget,
    best_state: Any, best_score: float, best_res: DafnyResult, errs: List[str],
    shaped: bool = True,
) -> Tuple[Any, float, DafnyResult, int]:
    """Independent resampling baseline: queries LLM without error feedback up to budget."""
    while budget.can_verify() and budget.can_ask():
        if best_res.clean:
            break
        cand = domain.independent_proposal_state(budget, errs)
        if cand is None:
            break
        sc, res, _ = _eval_state(task_id, domain, cache, cand, shaped=shaped)
        if sc > best_score + 1e-9 or res.clean:
            best_state, best_score, best_res = cand, sc, res
        if res.clean:
            break
    return best_state, best_score, best_res, 0


def _run_iterative_repair(
    task_id: str, domain: SearchDomain, cache: VerifyCache, budget: Budget,
    best_state: Any, best_score: float, best_res: DafnyResult, best_meta: Any,
    errs: List[str], rng: random.Random, shaped: bool = True,
) -> Tuple[Any, float, DafnyResult, int]:
    """True revising error-feedback baseline (fixes the broken empty-slot-only `_naive`).

    Each round:
      1. Queries LLM with the current failing code + localized Dafny error trace.
      2. Verifies the LLM's revised joint proposal directly (replacing existing invariants!).
      3. If still failing and the candidate pool grew, greedily accepts the first improving
         error-localized single-move edit before requesting the next LLM revision.
      4. Terminates cleanly when verified, budget exhausted, or LLM adds zero new candidates
         and proposes no unseen revision state.
    """
    visited: Set[Any] = {best_state}
    cur_state, cur_score, cur_res, cur_meta = best_state, best_score, best_res, best_meta
    depth = 0

    while budget.can_verify() and not best_res.clean:
        if not budget.can_ask():
            break
        added, patch_state = domain.refine_pool(cur_state, cur_res, budget, errs)
        progressed = False

        # Step 1: Test the LLM's revised joint proposal (can overwrite filled slots/clauses!)
        if patch_state is not None and patch_state not in visited and budget.can_verify():
            visited.add(patch_state)
            sc, res, meta = _eval_state(task_id, domain, cache, patch_state, shaped=shaped)
            depth += 1
            if sc >= cur_score - 1e-9 or res.clean:
                cur_state, cur_score, cur_res, cur_meta = patch_state, sc, res, meta
                progressed = True
            if sc > best_score + 1e-9 or res.clean:
                best_state, best_score, best_res = patch_state, sc, res
            if res.clean:
                return best_state, best_score, best_res, depth

        # Step 2: Try a small greedy pass over up to 2 error-localized single-move revisions
        if not best_res.clean and budget.can_verify():
            tried = 0
            for nb in domain.neighbors(cur_state, cur_res, cur_meta, rng, use_error_loc=True):
                if nb in visited or not budget.can_verify() or tried >= 2:
                    continue
                visited.add(nb)
                tried += 1
                sc, res, meta = _eval_state(task_id, domain, cache, nb, shaped=shaped)
                if sc > cur_score + 1e-9 or res.clean:
                    cur_state, cur_score, cur_res, cur_meta = nb, sc, res, meta
                    depth += 1
                    progressed = True
                    if sc > best_score + 1e-9 or res.clean:
                        best_state, best_score, best_res = nb, sc, res
                    break
            if best_res.clean:
                return best_state, best_score, best_res, depth

        # Stop cleanly instead of burning tokens in an empty loop
        if added == 0 and not progressed:
            break

    return best_state, best_score, best_res, depth


def _run_random_hill_climb(
    task_id: str, domain: SearchDomain, cache: VerifyCache, budget: Budget,
    best_state: Any, best_score: float, best_res: DafnyResult, best_meta: Any,
    errs: List[str], rng: random.Random, refine_cadence: int = 5, shaped: bool = True,
) -> Tuple[Any, float, DafnyResult, int]:
    """Tree-free random local search (non-decreasing hill climbing) with periodic LLM refresh."""
    cur_state, cur_score, cur_res, cur_meta = best_state, best_score, best_res, best_meta
    visited: Set[Any] = {best_state}
    since_ask = 0
    steps = 0

    while budget.can_verify() and not best_res.clean:
        nbs = [
            s for s in domain.neighbors(cur_state, cur_res, cur_meta, rng, use_error_loc=False)
            if s not in visited
        ]
        if not nbs:
            if not budget.can_ask():
                break
            added, patch = domain.refine_pool(best_state, best_res, budget, errs)
            since_ask = 0
            if patch is not None and patch not in visited and budget.can_verify():
                visited.add(patch)
                sc, res, meta = _eval_state(task_id, domain, cache, patch, shaped=shaped)
                if sc > best_score + 1e-9 or res.clean:
                    best_state, best_score, best_res = patch, sc, res
                if sc >= cur_score - 1e-9:
                    cur_state, cur_score, cur_res, cur_meta = patch, sc, res, meta
                    steps += 1
                if res.clean:
                    return best_state, best_score, best_res, steps
            if added == 0:
                break
            continue

        cand = rng.choice(nbs)
        visited.add(cand)
        sc, res, meta = _eval_state(task_id, domain, cache, cand, shaped=shaped)
        if sc > best_score + 1e-9 or res.clean:
            best_state, best_score, best_res = cand, sc, res
        if res.clean:
            return best_state, best_score, best_res, steps + 1
        if sc >= cur_score - 1e-9:
            cur_state, cur_score, cur_res, cur_meta = cand, sc, res, meta
            steps += 1

        since_ask += 1
        if since_ask >= refine_cadence and budget.can_ask():
            since_ask = 0
            domain.refine_pool(best_state, best_res, budget, errs)

    return best_state, best_score, best_res, steps


def _run_el_mcts(
    task_id: str, domain: SearchDomain, cache: VerifyCache, budget: Budget,
    best_state: Any, best_score: float, best_res: DafnyResult, best_meta: Any,
    errs: List[str], rng: random.Random,
    *,
    ucb_c: float = 0.5,
    max_mix: float = 0.5,
    uniform_select: bool = False,
    use_error_loc: bool = True,
    use_pw: bool = True,
    pw_min: int = 2,
    pw_alpha: float = 1.2,
    pw_beta: float = 0.5,
    use_shaped_reward: bool = True,
    use_joint_patch: bool = True,
    use_drop: bool = True,
    refine_cadence: int = 5,
    frontier_refresh_k: int = 4,
) -> Tuple[Any, float, DafnyResult, int]:
    """Error-Localized Progressive-Widening MCTS (EL-MCTS) for deterministic proof search.

    Key algorithmic improvements over legacy `_mcts`:
      1. Progressive Widening (`len(children) < max(pw_min, ceil(pw_alpha * n**pw_beta))`)
         with sub-linear branching (`pw_alpha=1.2, pw_beta=0.5`) allows descending to
         depth >= 3..5 within tight verifier budgets (e.g. Nmax=25) even on 8-10 invariant
         tasks instead of stalling at depth 1.
      2. Max-Mean hybrid backup (`Q(v) = (1 - λ) W(v)/N(v) + λ V_max(v)`) suited to
         deterministic proof MDPs where finding a single verified leaf succeeds regardless
         of sibling dead ends.
      3. Error-localized action ordering prioritizes mutations on Dafny-errored slots/clauses
         and shuffles equal-priority actions using `rng` (seeded by `seed`).
      4. Global canonical `visited` set prevents duplicate state expansions across the tree.
      5. Periodic error-conditioned LLM refinement injects JointPatch macro-actions and
         refreshes `untried` across the root + top-K active frontier nodes.
      6. Setting `uniform_select=True` yields the strict single-variable UCB ablation
         (`mcts_uniform`) sharing every other line of code.
    """

    class Node:
        __slots__ = ("state", "parent", "children", "untried", "n", "w", "max_r", "depth", "res", "meta")

        def __init__(self, state: Any, parent: Optional["Node"], depth: int,
                     res: Optional[DafnyResult], meta: Any, untried: List[Any],
                     init_r: float = 0.0):
            self.state = state
            self.parent = parent
            self.children: List["Node"] = []
            self.untried = untried
            self.n = 1 if parent is None else 0
            self.w = init_r if parent is None else 0.0
            self.max_r = init_r
            self.depth = depth
            self.res = res
            self.meta = meta

    def q_value(node: Node) -> float:
        mean_r = node.w / max(1, node.n)
        return (1.0 - max_mix) * mean_r + max_mix * node.max_r

    def ucb(node: Node) -> float:
        if node.n == 0:
            return float("inf")
        pn = node.parent.n if node.parent else node.n
        return q_value(node) + ucb_c * math.sqrt(math.log(pn + 1.0) / node.n)

    def can_widen(node: Node) -> bool:
        if not node.untried:
            return False
        if not use_pw:
            return True
        if not node.children:
            return True
        limit = max(pw_min, int(math.ceil(pw_alpha * (max(1, node.n) ** pw_beta))))
        return len(node.children) < limit

    def pop_unvisited(node: Node, global_visited: Set[Any]) -> Optional[Any]:
        while node.untried:
            st = node.untried.pop(0)
            if st not in global_visited:
                return st
        return None

    global_visited: Set[Any] = {best_state}
    root_nbs = domain.neighbors(
        best_state, best_res, best_meta, rng,
        use_error_loc=use_error_loc, use_drop=use_drop,
    )
    root = Node(best_state, None, 0, best_res, best_meta, root_nbs, init_r=best_score)
    all_nodes: List[Node] = [root]
    max_depth = 0
    since_ask = 0

    def refresh_frontier(joint_patch: Optional[Any]) -> None:
        ranked = sorted(all_nodes, key=q_value, reverse=True)
        targets: List[Node] = [root]
        for nd in ranked:
            if nd is not root and len(targets) < frontier_refresh_k:
                targets.append(nd)
        for nd in targets:
            existing = set(nd.untried)
            fresh = [
                s for s in domain.neighbors(
                    nd.state, nd.res, nd.meta, rng,
                    use_error_loc=use_error_loc, use_drop=use_drop,
                )
                if s not in global_visited and s not in existing
            ]
            nd.untried = fresh + nd.untried
        if use_joint_patch and joint_patch is not None and joint_patch not in global_visited:
            if joint_patch not in root.untried:
                root.untried.insert(0, joint_patch)

    while budget.can_verify() and not best_res.clean:
        # 1. Selection + Progressive Widening
        node = root
        while not can_widen(node) and node.children:
            if uniform_select:
                node = rng.choice(node.children)
            else:
                node = max(node.children, key=ucb)

        # 2. Expansion (skipping any globally visited state)
        next_state = pop_unvisited(node, global_visited)
        if next_state is None:
            expanded = False
            while node.children:
                node = rng.choice(node.children) if uniform_select else max(node.children, key=ucb)
                next_state = pop_unvisited(node, global_visited)
                if next_state is not None:
                    expanded = True
                    break
            if not expanded:
                for nd in sorted(all_nodes, key=q_value, reverse=True):
                    next_state = pop_unvisited(nd, global_visited)
                    if next_state is not None:
                        node = nd
                        expanded = True
                        break
            if not expanded:
                if budget.can_ask():
                    since_ask = 0
                    added, patch = domain.refine_pool(best_state, best_res, budget, errs)
                    refresh_frontier(patch)
                    if added == 0 and (patch is None or patch in global_visited):
                        break
                    continue
                break

        global_visited.add(next_state)

        # 3. Deterministic Verification Evaluation
        sc, res, meta = _eval_state(
            task_id, domain, cache, next_state, shaped=use_shaped_reward,
        )
        child_depth = node.depth + 1
        max_depth = max(max_depth, child_depth)
        child_nbs = [
            s for s in domain.neighbors(
                next_state, res, meta, rng,
                use_error_loc=use_error_loc, use_drop=use_drop,
            )
            if s not in global_visited
        ]
        child = Node(next_state, node, child_depth, res, meta, child_nbs, init_r=sc)
        node.children.append(child)
        all_nodes.append(child)

        # 4. Max-Mean Backpropagation
        nd_cur: Optional[Node] = child
        while nd_cur is not None:
            nd_cur.n += 1
            nd_cur.w += sc
            if sc > nd_cur.max_r:
                nd_cur.max_r = sc
            nd_cur = nd_cur.parent

        if sc > best_score + 1e-9 or res.clean:
            best_state, best_score, best_res = next_state, sc, res
        if res.clean:
            return best_state, best_score, best_res, max_depth

        # 5. Periodic Error-Conditioned Refinement
        since_ask += 1
        if since_ask >= refine_cadence and budget.can_ask():
            since_ask = 0
            _, patch = domain.refine_pool(best_state, best_res, budget, errs)
            refresh_frontier(patch)

    return best_state, best_score, best_res, max_depth


# ---------------------------------------------------------------------------
# 机制调度表
# ---------------------------------------------------------------------------

SUPPORTED_MECHANISMS = (
    "one_shot",
    "best_of_n",
    "iterative_repair",
    "naive_refine",       # Alias -> iterative_repair (fixed revising baseline)
    "random_hill_climb",
    "random_search",      # Alias -> random_hill_climb
    "el_mcts",
    "omcps_mcts",         # Alias -> el_mcts
    "mcts_uniform",       # Strict single-variable UCB ablation
    "el_mcts_no_loc",     # Ablation: w/o error localization
    "el_mcts_no_pw",      # Ablation: w/o progressive widening
    "el_mcts_raw_reward", # Ablation: raw 1/(1+E) reward
    "el_mcts_no_joint",   # Ablation: w/o JointPatch & Drop
)


def run_task(
    task: BenchTask, mechanism: str, client: LLMClient, verifier: DafnyVerifier,
    nmax: int = 25, lmax: int = 10, n_per_slot: int = 3,
    timeout_s: float = 60.0, seed: int = 0,
    precomputed: Optional[Dict[int, List[str]]] = None,
    mode: str = "oracle_slot",
    refine_cadence: int = 5,
    ucb_c: float = 0.5,
    pw_alpha: float = 1.2,
    pw_beta: float = 0.5,
) -> BenchRun:
    t0 = time.time()
    if mechanism not in SUPPORTED_MECHANISMS:
        raise ValueError(f"Unknown mechanism: {mechanism}. Choose from {SUPPORTED_MECHANISMS}")
    if mode not in ("oracle_slot", "loop_block"):
        raise ValueError(f"Unknown mode: {mode}. Choose from ('oracle_slot', 'loop_block')")

    budget = Budget(nmax=nmax, lmax=lmax)
    cache = VerifyCache(verifier, timeout_s, budget)
    errs: List[str] = []
    rng = random.Random(seed)
    shaped = (mechanism != "el_mcts_raw_reward")

    # ---- Phase 1: Construct domain & seed initial proposals ----
    if mode == "oracle_slot":
        scaffold = make_scaffold(task)
        n_units = scaffold.n_slots
        reference = scaffold.reference
        pool = SlotPool(scaffold.n_slots)
        if precomputed is not None:
            for k, v in precomputed.items():
                pool.add(int(k), v)
        else:
            got, meta = ask_model_slots(client, task, scaffold, budget, "", n_per_slot)
            if meta.get("error"):
                errs.append(str(meta["error"]))
            for k, v in got.items():
                pool.add(k, v)
        if pool.total() == 0:
            return BenchRun(
                task.task_id, task.test_file, task.complexity, n_units,
                mechanism, client.model, False, [], reference, 0,
                budget.verifier_used, budget.llm_used, budget.prompt_tokens,
                budget.completion_tokens, round(time.time() - t0, 3),
                backend=getattr(client, "backend", ""), mode=mode,
                temperature=getattr(client, "temperature", None),
                outcome="failed", failure_category="no_candidates",
                errors=errs + ["Model produced no valid candidate expressions"],
            )
        domain: SearchDomain = OracleSlotDomain(task, scaffold, pool, client, n_per_slot)
    else:
        loop_sc = make_loop_scaffold(task)
        ref_sc = make_scaffold(task)
        n_units = loop_sc.n_loops
        reference = ref_sc.reference
        if loop_sc.n_loops == 0:
            return BenchRun(
                task.task_id, task.test_file, task.complexity, 0,
                mechanism, client.model, False, [], reference, 0,
                0, 0, 0, 0, round(time.time() - t0, 3),
                backend=getattr(client, "backend", ""), mode=mode,
                temperature=getattr(client, "temperature", None),
                outcome="error", failure_category="no_while_loop",
                errors=["No active while loop found in hints_removed"],
            )
        lpool = LoopPool(loop_sc.n_loops)
        init_sets: List[List[int]] = [[] for _ in range(loop_sc.n_loops)]
        if precomputed is not None:
            for k, v in precomputed.items():
                idxs, _ = lpool.add_and_get_indices(int(k), v)
                if 0 <= int(k) < loop_sc.n_loops:
                    init_sets[int(k)] = idxs
        else:
            got_l, meta = ask_model_loops(client, task, loop_sc, budget, "", n_alts=max(3, n_per_slot))
            if meta.get("error"):
                errs.append(str(meta["error"]))
            for k, bundle in got_l.items():
                if not (0 <= k < loop_sc.n_loops):
                    continue
                p_idxs, _ = lpool.add_and_get_indices(k, bundle.get("primary", []))
                lpool.add_and_get_indices(k, bundle.get("alternatives", []))
                init_sets[k] = p_idxs
        if lpool.total() == 0:
            return BenchRun(
                task.task_id, task.test_file, task.complexity, n_units,
                mechanism, client.model, False, [], reference, 0,
                budget.verifier_used, budget.llm_used, budget.prompt_tokens,
                budget.completion_tokens, round(time.time() - t0, 3),
                backend=getattr(client, "backend", ""), mode=mode,
                temperature=getattr(client, "temperature", None),
                outcome="failed", failure_category="no_candidates",
                errors=errs + ["Model produced no valid candidate loop invariants"],
            )
        domain = LoopBlockDomain(task, loop_sc, lpool, init_sets, client, n_alts=max(3, n_per_slot))

    # ---- Phase 2: Evaluate initial proposal directly (no wasted empty-slot call) ----
    init_state = domain.initial_state()
    best_score, best_res, best_meta = _eval_state(
        task.task_id, domain, cache, init_state, shaped=shaped,
    )
    best_state = init_state
    max_depth = 0

    if not best_res.clean and budget.can_verify():
        if mechanism == "one_shot":
            best_state, best_score, best_res, max_depth = _run_one_shot(
                task.task_id, domain, cache, budget, best_state, best_score, best_res,
            )
        elif mechanism == "best_of_n":
            best_state, best_score, best_res, max_depth = _run_best_of_n(
                task.task_id, domain, cache, budget, best_state, best_score, best_res,
                errs, shaped=shaped,
            )
        elif mechanism in ("iterative_repair", "naive_refine"):
            best_state, best_score, best_res, max_depth = _run_iterative_repair(
                task.task_id, domain, cache, budget, best_state, best_score, best_res,
                best_meta, errs, rng, shaped=shaped,
            )
        elif mechanism in ("random_hill_climb", "random_search"):
            best_state, best_score, best_res, max_depth = _run_random_hill_climb(
                task.task_id, domain, cache, budget, best_state, best_score, best_res,
                best_meta, errs, rng, refine_cadence=refine_cadence, shaped=shaped,
            )
        elif mechanism in ("el_mcts", "omcps_mcts"):
            best_state, best_score, best_res, max_depth = _run_el_mcts(
                task.task_id, domain, cache, budget, best_state, best_score, best_res,
                best_meta, errs, rng, ucb_c=ucb_c, pw_alpha=pw_alpha, pw_beta=pw_beta,
                refine_cadence=refine_cadence,
            )
        elif mechanism == "mcts_uniform":
            best_state, best_score, best_res, max_depth = _run_el_mcts(
                task.task_id, domain, cache, budget, best_state, best_score, best_res,
                best_meta, errs, rng, ucb_c=ucb_c, uniform_select=True,
                pw_alpha=pw_alpha, pw_beta=pw_beta, refine_cadence=refine_cadence,
            )
        elif mechanism == "el_mcts_no_loc":
            best_state, best_score, best_res, max_depth = _run_el_mcts(
                task.task_id, domain, cache, budget, best_state, best_score, best_res,
                best_meta, errs, rng, ucb_c=ucb_c, use_error_loc=False,
                pw_alpha=pw_alpha, pw_beta=pw_beta, refine_cadence=refine_cadence,
            )
        elif mechanism == "el_mcts_no_pw":
            best_state, best_score, best_res, max_depth = _run_el_mcts(
                task.task_id, domain, cache, budget, best_state, best_score, best_res,
                best_meta, errs, rng, ucb_c=ucb_c, use_pw=False,
                refine_cadence=refine_cadence,
            )
        elif mechanism == "el_mcts_raw_reward":
            best_state, best_score, best_res, max_depth = _run_el_mcts(
                task.task_id, domain, cache, budget, best_state, best_score, best_res,
                best_meta, errs, rng, ucb_c=ucb_c, use_shaped_reward=False,
                pw_alpha=pw_alpha, pw_beta=pw_beta, refine_cadence=refine_cadence,
            )
        elif mechanism == "el_mcts_no_joint":
            best_state, best_score, best_res, max_depth = _run_el_mcts(
                task.task_id, domain, cache, budget, best_state, best_score, best_res,
                best_meta, errs, rng, ucb_c=ucb_c, use_joint_patch=False, use_drop=False,
                pw_alpha=pw_alpha, pw_beta=pw_beta, refine_cadence=refine_cadence,
            )

    filled = domain.format_filled(best_state)
    ref_norm = {_norm(r) for r in reference}
    matched = sum(1 for f in filled if _norm(f) in ref_norm)

    verified = bool(best_res and best_res.clean)
    if verified:
        outcome = "verified"
    elif best_res is not None and (
        getattr(best_res, "timed_out", False)
        or any("timed out" in (e.message or "").lower() for e in (best_res.errors or []))
    ):
        outcome = "unverifiable"
    elif best_res is None:
        outcome = "error"
    else:
        outcome = "failed"

    failure_cat = best_res.primary_failure_category() if best_res is not None else "error"
    err_tax = best_res.error_taxonomy() if best_res is not None else {}

    return BenchRun(
        task_id=task.task_id, test_file=task.test_file, complexity=task.complexity,
        n_slots=n_units, mechanism=mechanism, model=client.model,
        verified=verified, filled=filled,
        reference=reference, matched_reference=matched,
        verifier_calls=budget.verifier_used, llm_calls=budget.llm_used,
        prompt_tokens=budget.prompt_tokens, completion_tokens=budget.completion_tokens,
        wall_s=round(time.time() - t0, 3), backend=getattr(client, "backend", ""),
        mode=mode, temperature=getattr(client, "temperature", None),
        claimed_slots=len(filled),
        outcome=outcome,
        verifier_status=(getattr(best_res, "status", "") if best_res else ""),
        failure_category=failure_cat,
        error_taxonomy=err_tax,
        max_tree_depth=max_depth,
        unique_states_verified=len(cache.store),
        cache_hits=cache.hits,
        timed_out=bool(getattr(best_res, "timed_out", False) if best_res else False),
        errors=errs[:5],
    )


# ---------------------------------------------------------------------------
# 实验编排
# ---------------------------------------------------------------------------

def _agg(rows: Sequence[BenchRun]) -> Dict[str, Any]:
    n = len(rows) or 1
    vpr = sum(1 for r in rows if r.verified) / n
    return {
        "trials": len(rows),
        "VPR": round(vpr, 4), "VPR_pct": round(100 * vpr, 2),
        "mean_verifier_calls": round(sum(r.verifier_calls for r in rows) / n, 2),
        "mean_llm_calls": round(sum(r.llm_calls for r in rows) / n, 2),
        "mean_total_tokens": round(sum(r.total_tokens for r in rows) / n, 1),
        "mean_slots": round(sum(r.n_slots for r in rows) / n, 2),
        "mean_max_depth": round(sum(r.max_tree_depth for r in rows) / n, 2),
        "mean_wall_s": round(sum(r.wall_s for r in rows) / n, 2),
    }


def run_benchmark(
    task_ids: Optional[Sequence[str]] = None,
    min_inv: int = 1, max_inv: int = 2, limit: int = 8,
    mechanisms: Sequence[str] = ("iterative_repair", "el_mcts"),
    client: Optional[LLMClient] = None,
    verifier: Optional[DafnyVerifier] = None,
    nmax: int = 25, lmax: int = 10, n_per_slot: int = 3,
    timeout_s: float = 60.0, data_path: Optional[str] = None,
    mode: str = "loop_block",
    progress=None,
) -> Dict[str, Any]:
    tasks = load(data_path, min_invariants=min_inv, max_invariants=max_inv, limit=limit)
    if task_ids:
        tasks = [t for t in tasks if t.task_id in set(task_ids)]
    rows: List[BenchRun] = []
    t0 = time.time()
    for t in tasks:
        for mech in mechanisms:
            if progress:
                progress(f"{t.task_id} ({t.complexity}, {t.n_invariants} inv) / {mech} [{mode}]")
            rows.append(run_task(
                t, mech, client, verifier, nmax=nmax, lmax=lmax,
                n_per_slot=n_per_slot, timeout_s=timeout_s, mode=mode,
            ))
    return {
        "tool": "el_mcts_v3_dafnybench",
        "mode": mode,
        "client": client.describe() if client else None,
        "params": {"min_inv": min_inv, "max_inv": max_inv, "limit": limit,
                   "mechanisms": list(mechanisms), "nmax": nmax, "lmax": lmax, "mode": mode},
        "runs": [r.as_dict() for r in rows],
        "aggregate": {m: _agg([r for r in rows if r.mechanism == m]) for m in mechanisms},
        "wall_seconds": round(time.time() - t0, 2),
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="DafnyBench Verification-Guided Proof Synthesis Runner")
    ap.add_argument("--mode", default="loop_block", choices=("loop_block", "oracle_slot"))
    ap.add_argument("--min-inv", type=int, default=1)
    ap.add_argument("--max-inv", type=int, default=2)
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--mechanisms", default="iterative_repair,el_mcts")
    ap.add_argument("--nmax", type=int, default=25)
    ap.add_argument("--lmax", type=int, default=10)
    ap.add_argument("--n-per-slot", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--dafny", default=None)
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--model", default="")
    ap.add_argument("--fixture", default=None)
    ap.add_argument("--replay", default=None)
    ap.add_argument("--data", default=None)
    ap.add_argument("--transcript", default="artifacts/transcript_bench.jsonl")
    ap.add_argument("--out", default="results/benchmark_v3.json")
    a = ap.parse_args()

    try:
        client = LLMClient(
            backend=a.backend, model=a.model, fixture_path=a.fixture,
            replay_path=a.replay, transcript=Transcript(a.transcript),
            temperature=a.temperature,
        )
    except Exception as exc:                                                # noqa: BLE001
        print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2))
        raise SystemExit(2)
    try:
        v = DafnyVerifier(dafny=a.dafny, timeout_s=a.timeout, artifacts_dir="artifacts")
    except DafnyUnavailable as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2))
        raise SystemExit(2)

    res = run_benchmark(
        mechanisms=a.mechanisms.split(","), client=client, verifier=v,
        min_inv=a.min_inv, max_inv=a.max_inv, limit=a.limit,
        nmax=a.nmax, lmax=a.lmax, n_per_slot=a.n_per_slot,
        timeout_s=a.timeout, data_path=a.data, mode=a.mode,
        progress=lambda m: print(f"  · {m}", flush=True),
    )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({k: res[k] for k in
                                       ("tool", "mode", "client", "params", "aggregate", "wall_seconds")},
                                      ensure_ascii=False, indent=2), encoding="utf-8")
    Path(a.out + ".full").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"aggregate": res["aggregate"], "wall_seconds": res["wall_seconds"],
                      "out": a.out}, ensure_ascii=False, indent=2))
