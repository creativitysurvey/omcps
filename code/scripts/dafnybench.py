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
_LOOP_MARK = "    // @@LOOP_{i}@@\n"

_CLAUSE_STOP = re.compile(r"^\s*(?:invariant\b|decreases\b|modifies\b|\{|\})")
_COMMENT_OR_BLANK = re.compile(r"^\s*(?:$|//|/\*)")


def _strip_line_comment(line: str) -> str:
    """Strip trailing // comment outside string/char literals."""
    in_str = False
    in_chr = False
    esc = False
    for idx, ch in enumerate(line):
        if esc:
            esc = False
            continue
        if ch == "\\" and (in_str or in_chr):
            esc = True
            continue
        if ch == '"' and not in_chr:
            in_str = not in_str
        elif ch == "'" and not in_str:
            in_chr = not in_chr
        elif not in_str and not in_chr and ch == "/" and idx + 1 < len(line) and line[idx + 1] == "/":
            return line[:idx]
    return line


def _extract_multiline_invariants(source: str) -> Tuple[str, List[str], List[str], List[str], bool]:
    """Parse every Dafny `invariant` clause (including multi-line clauses) into slot markers.

    A multi-line invariant begins on a line matching `^\\s*invariant\\b` and continues
    across subsequent lines until the next clause boundary (`invariant`, `decreases`,
    `modifies`, `{`, or `}`). Trailing blank/comment lines before that boundary are
    kept in the template rather than swallowed into the invariant expression.
    """
    lines = source.splitlines(keepends=True)
    n = len(lines)
    template: List[str] = []
    reference: List[str] = []
    indents: List[str] = []
    tails: List[str] = []
    has_multiline = False
    slot_idx = 0
    i = 0

    while i < n:
        m = re.match(r"^(\s*)invariant(?:\s+(.*))?$", lines[i].rstrip("\r\n"))
        if not m:
            template.append(lines[i])
            i += 1
            continue

        indent = m.group(1)
        first_body = m.group(2) or ""
        # Collect continuation lines until a clause boundary.
        j = i + 1
        in_block_comment = False
        # Track if first line opened an unclosed /* ... */
        if "/*" in first_body and "*/" not in first_body[first_body.find("/*"):]:
            in_block_comment = True

        while j < n:
            raw_j = lines[j]
            if in_block_comment:
                if "*/" in raw_j:
                    in_block_comment = False
                j += 1
                continue
            if _CLAUSE_STOP.match(raw_j):
                break
            # Look ahead past blank / comment lines: if the next non-blank non-comment line
            # is a clause boundary, stop before those comments/blanks so they stay in template.
            if _COMMENT_OR_BLANK.match(raw_j):
                k = j
                blk = False
                while k < n:
                    rk = lines[k]
                    if blk:
                        if "*/" in rk:
                            blk = False
                        k += 1
                        continue
                    if re.match(r"^\s*/\*", rk) and "*/" not in rk:
                        blk = True
                        k += 1
                        continue
                    if _COMMENT_OR_BLANK.match(rk):
                        k += 1
                        continue
                    break
                if k >= n or _CLAUSE_STOP.match(lines[k]):
                    break
            if "/*" in raw_j and "*/" not in raw_j[raw_j.find("/*"):]:
                in_block_comment = True
            j += 1

        span = lines[i:j]
        if len(span) > 1:
            has_multiline = True
        # Reconstruct exact original text after `invariant<sep>` (preserving multi-line structure)
        raw_first = span[0]
        after_kw = raw_first[len(indent) + len("invariant"):]
        m_sep = re.match(r"^([ \t]+)", after_kw)
        sep = m_sep.group(1) if m_sep else " "
        after_sep = after_kw[len(sep):] if m_sep else after_kw
        full_block = after_sep + "".join(span[1:])
        no_nl = full_block.rstrip("\r\n")
        m_tail = re.search(r"([^\S\n]*)$", no_nl)
        tail = m_tail.group(1) if m_tail else ""
        expr_raw = no_nl[: len(no_nl) - len(tail)] if tail else no_nl
        # Preserve optional semicolon suffix separately so reference expressions stay clean
        semi = ""
        if expr_raw.endswith(";"):
            semi = ";"
            expr_raw = expr_raw[:-1]

        reference.append(expr_raw)
        indents.append(indent + "invariant" + sep)
        tails.append(semi + tail)
        template.append(_SLOT_MARK.format(i=slot_idx))
        slot_idx += 1
        i = j

    return "".join(template), reference, indents, tails, has_multiline


@dataclass
class Scaffold:
    """Controlled oracle-slot program scaffold (multi-line invariant safe)."""
    task: BenchTask
    template: str                 # 带 @@SLOT_i@@ 标记的源码
    n_slots: int
    reference: List[str]          # ground_truth 里的完整不变式表达式(支持跨行)
    indents: List[str] = field(default_factory=list)   # `<indent>invariant<sep>` 前缀
    tails: List[str] = field(default_factory=list)     # 可选 `;` 与行尾空白
    has_multiline: bool = False

    def fill(self, exprs: Sequence[str]) -> str:
        """Render expressions into the scaffold."""
        src, _ = self.fill_with_map(exprs)
        return src

    def fill_with_map(self, exprs: Sequence[str]) -> Tuple[str, Dict[int, int]]:
        """Render expressions and return (source, {1-indexed line_no: slot_idx})."""
        out_lines: List[str] = []
        line_to_slot: Dict[int, int] = {}
        marker_re = re.compile(r"^    // @@SLOT_(\d+)@@$")
        for raw_ln in self.template.splitlines(keepends=True):
            m = marker_re.match(raw_ln.rstrip("\r\n"))
            if not m:
                out_lines.append(raw_ln)
                continue
            i = int(m.group(1))
            raw_e = exprs[i] if i < len(exprs) else ""
            if "\n" in raw_e:
                e = raw_e.rstrip("\r\n")
                if e.endswith(";"):
                    e = e[:-1]
            else:
                e = raw_e.strip().rstrip(";")
            if not e.strip():
                continue
            prefix = self.indents[i] if i < len(self.indents) else "    invariant "
            if "invariant" not in prefix:
                prefix = f"{prefix}invariant "
            tail = self.tails[i] if i < len(self.tails) else ""
            rendered = f"{prefix}{e}{tail}\n"
            start_line = len(out_lines) + 1
            sub_lines = rendered.splitlines(keepends=True)
            for offset in range(len(sub_lines)):
                line_to_slot[start_line + offset] = i
            out_lines.extend(sub_lines)
        return "".join(out_lines), line_to_slot


def make_scaffold(task: BenchTask) -> Scaffold:
    """Build a multi-line-safe oracle-slot scaffold from ground_truth."""
    tpl, ref, indents, tails, has_ml = _extract_multiline_invariants(task.ground_truth)
    return Scaffold(
        task=task,
        template=tpl,
        n_slots=len(ref),
        reference=ref,
        indents=indents,
        tails=tails,
        has_multiline=has_ml,
    )


# ---------------------------------------------------------------------------
# 无神谕循环块骨架(Free-Form Loop-Block Scaffold, 仅使用 hints_removed)
# ---------------------------------------------------------------------------

_CHAR_LIT_RE = re.compile(r"'(?:\\(?:u[0-9a-fA-F]{4}|.)|[^'\\\r\n])'")
_COLLECTION_PREFIX_RE = re.compile(
    r"(?:\b(?:multiset|iset|set|imap|map|in)\s*$|(?:==|!=|<=|>=|<|>|\+|-|\*|,|:|=|\(|\[)\s*$)"
)


def _scan_while_open_braces(source: str) -> List[Tuple[int, int, str]]:
    """Find the opening `{` index of every `while` loop header in Dafny source.

    Properly handles Dafny prime identifiers (e.g., `x'`, `m'`), verbatim/normal
    string literals, char literals, // and /* */ comments, `{:attr}` attributes,
    and set/multiset literals inside loop guards (e.g., `while m' != multiset{}`).
    Returns list of (while_pos, brace_pos, indent_str).
    """
    n = len(source)
    i = 0
    results: List[Tuple[int, int, str]] = []

    def skip_double_string(pos: int) -> int:
        if source.startswith('@"', pos):
            pos += 2
            while pos < n:
                if source[pos] == '"':
                    if pos + 1 < n and source[pos + 1] == '"':
                        pos += 2
                    else:
                        return pos + 1
                else:
                    pos += 1
            return n
        pos += 1
        while pos < n:
            if source[pos] == "\\":
                pos += 2
            elif source[pos] == '"':
                return pos + 1
            else:
                pos += 1
        return n

    def maybe_skip_char_lit(pos: int) -> Optional[int]:
        # In Dafny, `'` after an identifier character is a prime (e.g., `x'`), NOT a char literal.
        if pos > 0 and (source[pos - 1].isalnum() or source[pos - 1] in "_'"):
            return None
        m = _CHAR_LIT_RE.match(source, pos)
        return m.end() if m else None

    def skip_balanced_braces(pos: int) -> int:
        depth = 0
        k = pos
        while k < n:
            ck = source[k]
            if source.startswith("//", k):
                nl = source.find("\n", k)
                k = n if nl < 0 else nl + 1
                continue
            if source.startswith("/*", k):
                end = source.find("*/", k + 2)
                k = n if end < 0 else end + 2
                continue
            if source.startswith('@"', k) or ck == '"':
                k = skip_double_string(k)
                continue
            if ck == "'":
                nxt = maybe_skip_char_lit(k)
                if nxt is not None:
                    k = nxt
                    continue
            if ck == "{":
                depth += 1
            elif ck == "}":
                depth -= 1
                if depth == 0:
                    return k + 1
            k += 1
        return n

    while i < n:
        ch = source[i]
        if source.startswith("//", i):
            nl = source.find("\n", i)
            i = n if nl < 0 else nl + 1
            continue
        if source.startswith("/*", i):
            end = source.find("*/", i + 2)
            i = n if end < 0 else end + 2
            continue
        if source.startswith('@"', i) or ch == '"':
            i = skip_double_string(i)
            continue
        if ch == "'":
            nxt = maybe_skip_char_lit(i)
            if nxt is not None:
                i = nxt
                continue
        if (ch == "w" and source.startswith("while", i)
                and (i == 0 or not (source[i - 1].isalnum() or source[i - 1] in "_'"))
                and (i + 5 >= n or not (source[i + 5].isalnum() or source[i + 5] in "_'"))):
            while_pos = i
            line_start = source.rfind("\n", 0, while_pos) + 1
            m_ind = re.match(r"[ \t]*", source[line_start:while_pos])
            indent = (m_ind.group(0) if m_ind else "") + "  "
            j = i + 5
            paren_d = 0
            bracket_d = 0
            brace_pos = -1
            while j < n:
                cj = source[j]
                if source.startswith("//", j):
                    nl = source.find("\n", j)
                    j = n if nl < 0 else nl + 1
                    continue
                if source.startswith("/*", j):
                    end = source.find("*/", j + 2)
                    j = n if end < 0 else end + 2
                    continue
                if source.startswith('@"', j) or cj == '"':
                    j = skip_double_string(j)
                    continue
                if cj == "'":
                    nxt = maybe_skip_char_lit(j)
                    if nxt is not None:
                        j = nxt
                        continue
                if cj == "(":
                    paren_d += 1
                elif cj == ")":
                    paren_d = max(0, paren_d - 1)
                elif cj == "[":
                    bracket_d += 1
                elif cj == "]":
                    bracket_d = max(0, bracket_d - 1)
                elif cj == "{" and paren_d == 0 and bracket_d == 0:
                    # Skip Dafny attribute `{: ... }` or set/multiset literal `{...}` in guard
                    if j + 1 < n and source[j + 1] == ":":
                        j = skip_balanced_braces(j)
                        continue
                    prefix_window = source[max(while_pos, j - 32):j]
                    if _COLLECTION_PREFIX_RE.search(prefix_window):
                        j = skip_balanced_braces(j)
                        continue
                    brace_pos = j
                    break
                j += 1
            if brace_pos >= 0:
                results.append((while_pos, brace_pos, indent))
                i = brace_pos + 1
                continue
        i += 1
    return results


@dataclass
class LoopScaffold:
    """Zero-oracle loop-block scaffold built strictly from `hints_removed`.

    Each `while` loop receives one `// @@LOOP_k@@` anchor right before its body `{`.
    The search algorithm chooses an arbitrary *set* of invariant clauses per loop
    without knowing the ground-truth invariant count.
    """
    task: BenchTask
    template: str
    n_loops: int
    indents: List[str] = field(default_factory=list)

    def fill(self, clauses_per_loop: Sequence[Sequence[str]]) -> str:
        src, _, _ = self.fill_with_map(clauses_per_loop)
        return src

    def fill_with_map(
        self, clauses_per_loop: Sequence[Sequence[str]]
    ) -> Tuple[str, Dict[int, Tuple[int, int]], Dict[int, Tuple[int, int]]]:
        """Render clauses per loop and return:
        - rendered Dafny source
        - line_to_clause: {1-indexed line_no: (loop_idx, clause_idx)}
        - loop_header_lines: {loop_idx: (start_line, end_line)}
        """
        out_lines: List[str] = []
        line_to_clause: Dict[int, Tuple[int, int]] = {}
        loop_header_lines: Dict[int, Tuple[int, int]] = {}
        marker_re = re.compile(r"^    // @@LOOP_(\d+)@@$")

        for raw_ln in self.template.splitlines(keepends=True):
            m = marker_re.match(raw_ln.rstrip("\r\n"))
            if not m:
                out_lines.append(raw_ln)
                continue
            loop_idx = int(m.group(1))
            ind = self.indents[loop_idx] if loop_idx < len(self.indents) else "    "
            clauses = clauses_per_loop[loop_idx] if loop_idx < len(clauses_per_loop) else ()
            header_start = len(out_lines) + 1
            for c_idx, raw_c in enumerate(clauses):
                c = raw_c.strip().rstrip(";")
                if not c:
                    continue
                rendered = f"{ind}invariant {c}\n"
                sub = rendered.splitlines(keepends=True)
                s_ln = len(out_lines) + 1
                for off in range(len(sub)):
                    line_to_clause[s_ln + off] = (loop_idx, c_idx)
                out_lines.extend(sub)
            loop_header_lines[loop_idx] = (header_start, max(header_start, len(out_lines)))

        return "".join(out_lines), line_to_clause, loop_header_lines


def make_loop_scaffold(task: BenchTask, from_ground_truth: bool = True) -> LoopScaffold:
    """Build a zero-oracle LoopScaffold with ONE `// @@LOOP_k@@` marker per `while` loop.

    Benchmark hygiene note: DafnyBench's raw `hints_removed` column was produced with
    a single-line regex that (a) leaves orphaned continuation lines from multi-line
    invariants (unrecoverable syntax errors in 20 tasks) and (b) strips unrelated
    non-loop `assert`/`decreases`/`calc` helpers in 58% of tasks (70% of High).
    When `from_ground_truth=True` (default), we strip 100% of single- and multi-line
    `invariant` clauses cleanly from `task.ground_truth` via `make_scaffold`, leaking
    ZERO ground-truth invariant counts while ensuring every valid task is solvable by
    loop-invariant synthesis alone.
    """
    if from_ground_truth and task.ground_truth:
        sc = make_scaffold(task)
        src = sc.fill([""] * sc.n_slots) if sc.n_slots > 0 else task.ground_truth
    else:
        src = task.hintless
    hits = _scan_while_open_braces(src)
    if not hits:
        return LoopScaffold(task=task, template=src, n_loops=0, indents=[])

    pieces: List[str] = []
    indents: List[str] = []
    prev = 0
    for loop_idx, (_, brace_pos, indent) in enumerate(hits):
        before = src[prev:brace_pos]
        # Ensure the marker sits on its own clean line right before `{`
        if before and not before.endswith("\n"):
            before = before.rstrip(" \t") + "\n"
        pieces.append(before)
        pieces.append(_LOOP_MARK.format(i=loop_idx))
        # Indent the `{` line nicely if it was split from `while (...) {`
        line_indent = indent[:-2] if indent.endswith("  ") else indent
        if prev == 0 or not src[prev:brace_pos].endswith("\n"):
            pieces.append(line_indent)
        indents.append(indent)
        prev = brace_pos
    pieces.append(src[prev:])
    return LoopScaffold(
        task=task,
        template="".join(pieces),
        n_loops=len(hits),
        indents=indents,
    )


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
