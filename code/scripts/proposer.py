#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
proposer.py —— 策略 LLM 提候选不变式(论文的核心机制)
======================================================
论文里策略模型 π_θ 干两件事,本文件负责实现:

  1. `initial_proposals` : 从题面/规格出发生成一批候选不变式(**初始候选池**)
  2. `refine`            : 拿着当前候选 + Dafny 报错信息,提出改进(加新式子 / 改写现有式子)

v1 的致命缺陷就在这:候选池是我**手写死的 18 条**,搜索只能在里面挑。
那等于把论文最核心的一环删掉了 —— 而且这正是高复杂度任务解不出来的原因
(深度 5 的盲搜够不着,LLM 提候选本来就是为了解决它)。

输出格式约定(便于解析,也让模型有章可循):
  初始提案 : JSON 数组,每个元素 {"expr": "...", "why": "..."}
  精化提案 : 每行一条 Dafny 表达式(不带 invariant 关键字)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from llm_client import LLMClient, LLMResult


# ---------------------------------------------------------------------------
# 原子(候选不变式)
# ---------------------------------------------------------------------------

@dataclass
class Cand:
    aid: int
    expr: str
    source: str          # initial | refine | seed
    why: str = ""
    # 统计(由搜索过程回填)
    proposer_calls: int = 0


class AtomRegistry:
    """表达式 -> 稳定 aid。同一个表达式不会因为重复提案而产生两个 id。"""

    def __init__(self, seed_exprs: Sequence[str] = ()):
        self._by_expr: Dict[str, int] = {}
        self._next = 1
        for e in seed_exprs:
            self.add(e, source="seed")

    def add(self, expr: str, source: str = "llm", why: str = "") -> Cand:
        key = _norm(expr)
        if key in self._by_expr:
            aid = self._by_expr[key]
            return Cand(aid, expr, source, why)
        aid = self._next
        self._next += 1
        self._by_expr[key] = aid
        return Cand(aid, expr, source, why)

    def get(self, aid: int) -> Optional[str]:
        for e, a in self._by_expr.items():
            if a == aid:
                return e
        return None

    def ids(self) -> List[int]:
        return sorted(self._by_expr.values())

    def exprs(self) -> Dict[int, str]:
        return {a: e for e, a in self._by_expr.items()}

    def __len__(self) -> int:
        return len(self._by_expr)


def _norm(expr: str) -> str:
    """归一化:去多余空白,便于去重。"""
    return re.sub(r"\s+", " ", (expr or "").strip().rstrip(";"))


# ---------------------------------------------------------------------------
# 提示词
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an expert Dafny programmer.

You will be shown a Dafny method with a loop whose body and specification are fixed,
but whose loop invariants are MISSING. Your job is to propose loop invariants.

Rules you must follow:
1. Answer with a JSON array ONLY. No prose, no markdown fences.
2. Each element: {"expr": "<a single Dafny boolean expression>", "why": "<short reason>"}
3. `expr` must be a complete boolean expression in terms of the variables in scope
   (the method's parameters, the local variables, and any spec function already defined).
4. Do NOT include the keyword `invariant`. Do NOT include `requires`/`ensures`.
5. Do NOT use `assume`, `{:axiom}`, `{:verify false}` or `{:extern}` — those are
   verification bypasses and are rejected.
6. Propose expressions that could plausibly be TRUE at every iteration and that
   together would let Dafny prove the postcondition.
7. Prefer a small number of strong, non-redundant expressions over many weak ones.
"""


def build_initial_prompt(task_desc: str, spec_src: str, method_src: str,
                         n_want: int = 10, feedback: str = "") -> str:
    parts = [
        "## Task",
        task_desc.strip(),
        "",
        "## Dafny program (loop invariants are missing)",
        "```dafny",
        method_src.strip(),
        "```",
        "",
    ]
    if spec_src.strip():
        parts += ["## Specification functions already defined", "```dafny",
                  spec_src.strip(), "```", ""]
    parts += [f"Propose {n_want} candidate loop invariants as a JSON array."]
    if feedback:
        parts += ["", "## Previous attempt failed", feedback.strip()]
    return "\n".join(parts)


def build_refine_prompt(task_desc: str, method_src: str, current: Sequence[str],
                        dafny_error: str, n_want: int = 6) -> str:
    cur = "\n".join(f"  invariant {e}" for e in current) or "  (none)"
    return "\n".join([
        "## Task",
        task_desc.strip(),
        "",
        "## Dafny program with the CURRENT candidate invariants",
        "```dafny",
        method_src.strip(),
        "```",
        "",
        "## Current candidate invariants",
        "```dafny",
        cur,
        "```",
        "",
        "## Dafny verifier feedback",
        "```",
        dafny_error.strip()[:3000] or "(no error text)",
        "```",
        "",
        "The proof still fails. Propose BETTER loop invariants that address this specific failure.",
        f"Return {n_want} expression(s) as a JSON array with the same format as before.",
        "You may propose expressions that replace or strengthen the current ones.",
    ])


# ---------------------------------------------------------------------------
# 解析
# ---------------------------------------------------------------------------

_JSON_ARRAY = re.compile(r"\[.*\]", re.S)
_BYPASS = re.compile(r"assume\b|\{:\s*axiom|\{:\s*verify\s+false|\{:\s*extern", re.I)
# 明显不是布尔表达式的行(声明、注释、说明文字)
_NOT_EXPR = re.compile(r"^\s*(//|/\*|\*|invariant\b|requires\b|ensures\b|method\b|"
                       r"function\b|while\b|var\b|if\b|then\b|else\b|return\b)", re.I)


def parse_proposals(text: str) -> Tuple[List[Dict[str, str]], Optional[str]]:
    """从模型输出里抽出候选。返回 (候选列表, 解析错误或 None)。"""
    if not text or not text.strip():
        return [], "模型返回空文本"

    # 去掉可能的 markdown 围栏
    cleaned = re.sub(r"```(?:json|dafny)?", "", text).replace("```", "")

    m = _JSON_ARRAY.search(cleaned)
    out: List[Dict[str, str]] = []
    if m:
        try:
            data = json.loads(m.group(0))
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict) and "expr" in item:
                        out.append({"expr": str(item["expr"]), "why": str(item.get("why", ""))})
                    elif isinstance(item, str):
                        out.append({"expr": item, "why": ""})
        except json.JSONDecodeError as exc:
            # JSON 坏了就退化成逐行解析,但把原因带出去
            out, _ = _parse_lines(cleaned)
            return _filter(out), f"JSON 解析失败({exc.msg}),已退化为逐行解析"
    else:
        out, _ = _parse_lines(cleaned)

    return _filter(out), None


def _parse_lines(text: str) -> Tuple[List[Dict[str, str]], Optional[str]]:
    out: List[Dict[str, str]] = []
    for raw in text.splitlines():
        line = raw.strip().rstrip(",")
        line = re.sub(r'^\s*[-*\d.)\]]+\s*', "", line)          # 去掉列表符号
        line = line.strip().strip('"').strip("'")
        if not line or _NOT_EXPR.match(line):
            continue
        out.append({"expr": line, "why": ""})
    return out, None


def _filter(items: Sequence[Dict[str, str]]) -> List[Dict[str, str]]:
    """丢掉空表达式、后门构造、明显过长的说明文字。"""
    keep: List[Dict[str, str]] = []
    seen = set()
    for it in items:
        e = _norm(it["expr"])
        if not e or len(e) > 400:
            continue
        if _BYPASS.search(e):
            continue
        if e.lower() in {"true", "false"} and e.lower() == "false":
            continue
        if e in seen:
            continue
        seen.add(e)
        keep.append({"expr": e, "why": it.get("why", "")})
    return keep


# ---------------------------------------------------------------------------
# 提案器
# ---------------------------------------------------------------------------

@dataclass
class ProposerStats:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    accepted: int = 0
    parse_failures: int = 0
    errors: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {"calls": self.calls, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.prompt_tokens + self.completion_tokens,
                "accepted_expressions": self.accepted,
                "parse_failures": self.parse_failures,
                "errors": self.errors[:10]}


class Proposer:
    """把 LLM 输出变成注册表里的候选原子。"""

    def __init__(self, client: LLMClient, registry: AtomRegistry):
        self.client = client
        self.registry = registry
        self.stats = ProposerStats()
        self.last_raw: str = ""
        # 本次调用的 token 增量 —— 预算必须按增量扣,用累计值会重复计数
        self.last_tokens: Tuple[int, int] = (0, 0)

    def _call(self, prompt: str, kind: str) -> LLMResult:
        res = self.client.complete(prompt, system=SYSTEM_PROMPT, kind=kind)
        self.stats.calls += 1
        self.stats.prompt_tokens += res.prompt_tokens
        self.stats.completion_tokens += res.completion_tokens
        self.last_tokens = (res.prompt_tokens, res.completion_tokens)
        if res.error:
            self.stats.errors.append(res.error)
        self.last_raw = res.text
        return res

    def initial(self, task_desc: str, spec_src: str, method_src: str,
                n_want: int = 10) -> List[Cand]:
        prompt = build_initial_prompt(task_desc, spec_src, method_src, n_want)
        res = self._call(prompt, "initial")
        items, err = parse_proposals(res.text)
        if err:
            self.stats.parse_failures += 1
        got: List[Cand] = []
        for it in items:
            c = self.registry.add(it["expr"], source="llm-initial", why=it.get("why", ""))
            self.stats.accepted += 1
            got.append(c)
        return got

    def refine(self, task_desc: str, method_src: str, current_exprs: Sequence[str],
               dafny_error: str, n_want: int = 6) -> List[Cand]:
        prompt = build_refine_prompt(task_desc, method_src, current_exprs, dafny_error, n_want)
        res = self._call(prompt, "refine")
        items, err = parse_proposals(res.text)
        if err:
            self.stats.parse_failures += 1
        got: List[Cand] = []
        for it in items:
            c = self.registry.add(it["expr"], source="llm-refine", why=it.get("why", ""))
            self.stats.accepted += 1
            got.append(c)
        return got


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="提案器自检(离线夹具驱动)")
    ap.add_argument("--fixture", required=True)
    ap.add_argument("--prompt", default="propose")
    a = ap.parse_args()
    from llm_client import Transcript
    c = LLMClient(backend="offline-fixture", fixture_path=a.fixture,
                  transcript=Transcript("/tmp/proposer_selftest.jsonl"))
    reg = AtomRegistry()
    pr = Proposer(c, reg)
    if a.prompt == "propose":
        cands = pr.initial("test task", "", "method m() {}")
    else:
        cands = pr.refine("test task", "method m() {}", ["i >= 0"], "Error: assertion might not hold")
    print(json.dumps({"client": c.describe(), "stats": pr.stats.as_dict(),
                      "cands": [{"aid": x.aid, "expr": x.expr} for x in cands]},
                     ensure_ascii=False, indent=2))
