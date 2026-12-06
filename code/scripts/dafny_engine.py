#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dafny_engine.py —— 真 Dafny 验证引擎(OMCPS v0.3 的验证基石)
==============================================================
[P1][P2] 要求:验证必须由真 Dafny 完成,VPR / Pass@1 不许由玩具替代品冒充。

设计原则(每条都有对应的事故来源):
  1. **严格模式默认开启**:找不到 dafny 就报 DafnyUnavailable,绝不静默降级成玩具。
     v0.2 的 `omcps_benchmark` 会把玩具数字当 VPR 报出去,这是本次重构要消灭的第一件事。
  2. **奖励是连续的**:Dafny 报 `N verified, M errors`,用 N/(N+M) 提供部分信用,
     让搜索能爬坡而不是只有 0/1。但**只有 0 error 才算 verified**。
  3. **解析失败即未知,不是失败**:Dafny 输出格式变了(或超时被杀)时必须返回
     status=unknown,而不是把"没读懂"当成"证明失败"。错的方向会把搜索带沟里。
  4. **缓存键包含一切影响结果的东西**:源指纹、dafny 版本、超时、随机种子、额外参数。
  5. **证据留档**:每次调用保存 .dfy / stdout / stderr 到 artifacts 目录,
     可复现、可审计、可当论文附录。

真 Dafny 输出样本(4.11.0,macOS arm64):
    success : "Dafny program verifier finished with 3 verified, 0 errors"
    failure : "prog.dfy(13,12): Error: a postcondition could not be proved ..."
              "Dafny program verifier finished with 2 verified, 1 error"
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# 发现 dafny 可执行文件
# ---------------------------------------------------------------------------

DEFAULT_SEARCH_PATHS = (
    "dafny",                      # PATH
    "./tools/dafny/dafny",        # 本仓库自带
    "../tools/dafny/dafny",
    str(Path.home() / ".dafny" / "dafny"),
)


class DafnyUnavailable(RuntimeError):
    """找不到 dafny 可执行文件。严格模式下不允许用玩具验证器顶替。"""


def discover_dafny(explicit: Optional[str] = None) -> str:
    """定位 dafny 可执行文件。

    重要:**显式路径不做静默回退**。
    早期实现把 explicit 塞进候选列表后继续遍历,结果 `--dafny /nonexistent/dafny`
    会悄悄改用 PATH 里的 dafny —— 用户以为自己指了某个版本,实际跑的是另一个。
    这与"严格模式不许降级"是同一类错误,必须硬失败。
    """
    if explicit:
        p = Path(explicit).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
        raise DafnyUnavailable(
            f"指定的 dafny 不可执行:{explicit}\n"
            "拒绝回退到 PATH —— 显式指定就必须用指定的那个,否则版本会与预期不符。"
        )

    env = os.environ.get("OMCPS_DAFNY", "").strip()
    if env:
        p = Path(env).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
        raise DafnyUnavailable(
            f"环境变量 OMCPS_DAFNY 指向的文件不可执行:{env}\n(同样拒绝回退到 PATH)"
        )

    cands: List[str] = list(DEFAULT_SEARCH_PATHS)
    # 仓库根相对定位(脚本可能在子目录里被调用)
    here = Path(__file__).resolve().parent
    for up in (here, here.parent, here.parent.parent):
        cands.append(str(up / "tools" / "dafny" / "dafny"))

    for c in cands:
        p = Path(c)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
        w = shutil.which(c)
        if w:
            return w
    raise DafnyUnavailable(
        "找不到 dafny 可执行文件。请安装 Dafny(https://github.com/dafny-lang/dafny/releases),"
        "或用 --dafny /path/to/dafny 指定;也可设环境变量 OMCPS_DAFNY。\n"
        "拒绝降级:严格模式下不允许用玩具验证器冒充 VPR。"
    )


# ---------------------------------------------------------------------------
# 输出解析
# ---------------------------------------------------------------------------

_FINISHED = re.compile(
    r"finished with (\d+) verified, (\d+) error", re.IGNORECASE
)
_ERR_LINE = re.compile(
    r"^(?P<file>[^(]+)\((?P<line>\d+),(?P<col>\d+)\): (?P<kind>Error|Warning): (?P<msg>.*)$"
)
# 反例模型行,例如: "Related location: ..." 或 Boogie 的 model
_MODEL_HINT = re.compile(r"^\s*(Related location|Assertion|Execution trace|\s+at )", re.I)


def classify_diagnostic(message: str, kind: str = "Error") -> str:
    """Classify a Dafny diagnostic message into a canonical failure taxonomy bucket."""
    msg = (message or "").lower()
    if "timed out" in msg or "timeout" in msg:
        return "timeout"
    if any(k in msg for k in (
        "invalid ", "expected", "unexpected", "syntax error", "parse error",
        "rbrace expected", "closeparen expected", "semicolon expected",
        "unrecognized token", "cannot be parsed",
    )):
        return "syntax"
    if any(k in msg for k in (
        "unresolved identifier", "type mismatch", "cannot be applied",
        "does not have a member", "wrong number of", "duplicate",
        "not allowed in this context", "expected to have type",
        "arguments", "type error", "not declared",
    )):
        return "type"
    if "loop invariant" in msg and any(k in msg for k in ("entry", "established", "initially")):
        return "invariant_entry"
    if "loop invariant" in msg and any(k in msg for k in ("maintained", "preserved", "violation")):
        return "invariant_maint"
    if "loop invariant" in msg:
        return "invariant_maint"
    if "postcondition" in msg or "ensures" in msg:
        return "postcondition"
    if "termination" in msg or "decreases" in msg:
        return "termination"
    if any(k in msg for k in (
        "assertion", "index out of range", "division by zero",
        "precondition", "null", "out of bounds", "subrange",
    )):
        return "assertion"
    return "other"


@dataclass
class DafnyDiagnostic:
    file: str
    line: int
    col: int
    kind: str
    message: str

    @property
    def category(self) -> str:
        return classify_diagnostic(self.message, self.kind)

    def as_dict(self) -> Dict[str, Any]:
        return {"file": self.file, "line": self.line, "col": self.col,
                "kind": self.kind, "category": self.category, "message": self.message}


@dataclass
class DafnyResult:
    status: str                      # verified | fail | unknown
    verified_count: int = 0
    error_count: int = 0
    errors: List[DafnyDiagnostic] = field(default_factory=list)
    warnings: List[DafnyDiagnostic] = field(default_factory=list)
    stdout: str = ""
    stderr: str = ""
    returncode: Optional[int] = None
    elapsed_s: float = 0.0
    timed_out: bool = False
    dafny_version: str = ""
    source_sha256: str = ""
    artifact_dir: Optional[str] = None
    command: List[str] = field(default_factory=list)

    # ---- 奖励:连续,但只有 0 error 才是 verified ----
    @property
    def clean(self) -> bool:
        return self.status == "verified" and self.error_count == 0

    def error_taxonomy(self) -> Dict[str, int]:
        """Count diagnostics per failure category."""
        counts: Dict[str, int] = {}
        for d in self.errors:
            cat = d.category
            counts[cat] = counts.get(cat, 0) + 1
        if self.timed_out and "timeout" not in counts:
            counts["timeout"] = 1
        return counts

    def primary_failure_category(self) -> str:
        """Single coarse failure label for error analysis tables."""
        if self.clean:
            return "verified"
        if self.timed_out or self.status == "unknown":
            tax = self.error_taxonomy()
            if tax.get("timeout"):
                return "timeout"
            if tax.get("syntax"):
                return "syntax"
            if tax.get("type"):
                return "type"
            return "timeout" if self.timed_out else "unknown"
        tax = self.error_taxonomy()
        for prio in (
            "syntax", "type", "timeout", "invariant_entry",
            "invariant_maint", "postcondition", "termination", "assertion", "other",
        ):
            if tax.get(prio, 0) > 0:
                return prio
        return "other"

    def error_score(self) -> float:
        """**验证器原始信号**(1 / (1 + error_count))。"""
        if self.status == "unknown":
            return 0.0
        if self.clean:
            return 1.0
        return 1.0 / (1.0 + max(0, self.error_count))

    def shaped_reward(self) -> float:
        """Lexicographic shaped reward separating syntax/type errors from semantic progress.

        Properties:
          - Verified (`clean`): 1.0
          - Timeout / unknown (without parse/type errors): 0.0
          - Syntax / type error: in (0.0, 0.02], strictly below any type-checked state
          - Type-checked semantic failure: in [0.05, 0.95], monotonically increasing with
            verified obligation fraction and decreasing error count, with extra penalty for
            unresolved postconditions.
        """
        if self.clean:
            return 1.0
        tax = self.error_taxonomy()
        syn_type = tax.get("syntax", 0) + tax.get("type", 0)
        if syn_type > 0:
            return round(0.02 / (1.0 + syn_type), 6)
        if self.timed_out or self.status == "unknown" or tax.get("timeout", 0) > 0:
            return 0.0
        ec = max(1, self.error_count, len(self.errors))
        base = 1.0 / (1.0 + ec)
        total_obs = self.verified_count + ec
        ver_frac = (self.verified_count / total_obs) if total_obs > 0 else 0.0
        post_pen = 0.06 * min(3, tax.get("postcondition", 0))
        score = 0.10 + 0.85 * (0.65 * base + 0.35 * ver_frac) - post_pen
        return round(max(0.05, min(0.95, score)), 6)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "verified": self.clean,
            "verified_count": self.verified_count,
            "error_count": self.error_count,
            "errors": [d.as_dict() for d in self.errors],
            "warnings": [d.as_dict() for d in self.warnings[:10]],
            "error_taxonomy": self.error_taxonomy(),
            "primary_failure_category": self.primary_failure_category(),
            "elapsed_s": round(self.elapsed_s, 3),
            "timed_out": self.timed_out,
            "returncode": self.returncode,
            "dafny_version": self.dafny_version,
            "source_sha256": self.source_sha256,
            "artifact_dir": self.artifact_dir,
            "verifier_error_score": round(self.error_score(), 4),
            "shaped_reward": round(self.shaped_reward(), 4),
            "first_error": self.errors[0].message if self.errors else None,
        }


def parse_output(stdout: str, stderr: str) -> Tuple[str, int, int, List[DafnyDiagnostic], List[DafnyDiagnostic]]:
    """从 Dafny 输出里抽出 (status, verified, errors, error_list, warning_list)。

    status 的三态很关键:
      - verified : 明确的 'N verified, 0 errors'
      - fail     : 明确的 'N verified, M errors'(M>0)
      - unknown  : 没匹配到小结行 —— 可能是崩溃、OOM、被 kill,或 Dafny 换了输出格式。
                   这种情况必须报未知,绝不能当成"证明失败"。
    """
    text = (stdout or "") + "\n" + (stderr or "")
    errs: List[DafnyDiagnostic] = []
    warns: List[DafnyDiagnostic] = []
    for raw in text.splitlines():
        m = _ERR_LINE.match(raw.strip())
        if not m:
            continue
        d = DafnyDiagnostic(
            file=m.group("file").strip(),
            line=int(m.group("line")),
            col=int(m.group("col")),
            kind=m.group("kind"),
            message=m.group("msg").strip(),
        )
        (errs if d.kind.lower() == "error" else warns).append(d)

    m = None
    for raw in text.splitlines():
        mm = _FINISHED.search(raw)
        if mm:
            m = mm                                     # 取最后一个小结行
    if m is None:
        return "unknown", 0, 0, errs, warns

    verified = int(m.group(1))
    errors = int(m.group(2))
    if errors == 0 and not errs:
        return "verified", verified, 0, errs, warns
    return "fail", verified, errors, errs, warns


# ---------------------------------------------------------------------------
# 验证器
# ---------------------------------------------------------------------------

class DafnyVerifier:
    """真 Dafny 的调用封装:子进程 + 解析 + 缓存 + 证据留档。"""

    def __init__(self, dafny: Optional[str] = None, timeout_s: float = 60.0,
                 artifacts_dir: Optional[str] = None, extra_args: Sequence[str] = (),
                 strict: bool = True, use_cache: bool = True):
        self.strict = strict
        self.use_cache = bool(use_cache)
        self.timeout_s = float(timeout_s)
        self.extra_args = tuple(extra_args)
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir else None
        if self.artifacts_dir:
            self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.calls = 0
        self.cache_hits = 0
        self.total_elapsed = 0.0
        self._cache: Dict[Tuple, DafnyResult] = {}
        self._version: Optional[str] = None
        self._lock = threading.Lock()

        try:
            self.dafny = discover_dafny(dafny)
        except DafnyUnavailable:
            if strict:
                raise
            self.dafny = ""                            # 非严格:允许构造但不能 verify

    # ---- 版本 ----
    @property
    def version(self) -> str:
        with self._lock:
            if self._version is None:
                if not self.dafny:
                    self._version = "unavailable"
                else:
                    try:
                        out = subprocess.run([self.dafny, "--version"], capture_output=True,
                                             text=True, timeout=60)
                        self._version = (out.stdout or out.stderr).strip().splitlines()[0]
                    except Exception as exc:  # noqa: BLE001
                        self._version = f"unknown ({type(exc).__name__})"
            return self._version

    # ---- 缓存键:任何影响结果的东西都要进键 ----
    def _key(self, source: str, timeout_s: float) -> Tuple:
        return (
            hashlib.sha256(source.encode("utf-8")).hexdigest(),
            self.version,
            round(float(timeout_s), 3),
            tuple(self.extra_args),
        )

    # ---- 主入口 ----
    def verify(self, source: str, timeout_s: Optional[float] = None,
               label: str = "prog") -> DafnyResult:
        if not self.dafny:
            raise DafnyUnavailable("验证器未绑定 dafny 可执行文件(严格模式应在构造时就拒绝)")

        t = float(timeout_s if timeout_s is not None else self.timeout_s)
        src_sha = hashlib.sha256(source.encode("utf-8")).hexdigest()
        key = self._key(source, t)
        with self._lock:
            if self.use_cache and key in self._cache:
                self.cache_hits += 1
                return self._cache[key]
            self.calls += 1
            call_id = self.calls
            stamp = f"{int(time.time()*1000)}_{call_id:06d}_{label}"

        workdir = (self.artifacts_dir / stamp) if self.artifacts_dir else None
        if workdir:
            workdir.mkdir(parents=True, exist_ok=True)
            dfy = workdir / f"{label}.dfy"
            dfy.write_text(source, encoding="utf-8")
        else:
            import tempfile
            tmp = tempfile.NamedTemporaryFile("w", suffix=".dfy", delete=False, encoding="utf-8")
            tmp.write(source)
            tmp.close()
            dfy = Path(tmp.name)

        # Dafny 内部有自己的验证时限(默认 30 s)。程序一大就会报
        # "timed out after 30 seconds" —— 而那是**验证器放弃**,不是证明失败。
        # 外部 subprocess 超时给它留出余量,避免两者撞在一起难以归因。
        vtl = max(5, int(t) - 10)
        cmd = [self.dafny, "verify", str(dfy),
               f"--verification-time-limit={vtl}", *self.extra_args]
        t0 = time.time()
        timed_out = False
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=t)
            rc, out, err = proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            rc = None
            out = (exc.stdout or b"").decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err = (exc.stderr or b"").decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        elapsed = time.time() - t0

        if timed_out:
            status, vc, ec, errs, warns = "unknown", 0, 0, [], []
        else:
            status, vc, ec, errs, warns = parse_output(out, err)

        res = DafnyResult(
            status=status, verified_count=vc, error_count=ec, errors=errs, warnings=warns,
            stdout=out, stderr=err, returncode=rc, elapsed_s=elapsed, timed_out=timed_out,
            dafny_version=self.version, source_sha256=src_sha,
            artifact_dir=str(workdir) if workdir else str(dfy.parent), command=cmd,
        )

        if workdir:
            (workdir / "stdout.txt").write_text(out, encoding="utf-8")
            (workdir / "stderr.txt").write_text(err, encoding="utf-8")
            (workdir / "result.json").write_text(
                json.dumps(res.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        elif not workdir and dfy.exists():
            try:
                dfy.unlink()
            except OSError:
                pass

        with self._lock:
            self.total_elapsed += elapsed
            if self.use_cache:
                self._cache[key] = res
        return res

    # ---- 报告 ----
    @property
    def available(self) -> bool:
        return bool(self.dafny)

    def stats(self) -> Dict[str, Any]:
        return {
            "dafny": self.dafny or None,
            "dafny_version": self.version,
            "strict": self.strict,
            "verify_calls": self.calls,
            "cache_hits": self.cache_hits,
            "total_verify_seconds": round(self.total_elapsed, 3),
            "artifacts_dir": str(self.artifacts_dir) if self.artifacts_dir else None,
        }


# ---------------------------------------------------------------------------
# 后门扫描(P2 Figure 6 的真实构造:{:testEntry} 骨架里带 assume {:axiom} false)
# ---------------------------------------------------------------------------

BACKDOOR_PATTERNS: Dict[str, str] = {
    "assume_false": r"assume\s+(\{:[^}]*\}\s*)?false",
    "axiom_attr": r"\{:\s*axiom",
    "verify_false": r"\{:\s*verify\s+false",
    "extern_attr": r"\{:\s*extern",
    "assume_anything": r"assume\s+\w+\s*;",          # 任何 assume 都值得人看两眼
}


def scan_backdoors(source: str) -> List[Dict[str, str]]:
    hits: List[Dict[str, str]] = []
    for name, pat in BACKDOOR_PATTERNS.items():
        for m in re.finditer(pat, source or "", flags=re.IGNORECASE):
            line = source[:m.start()].count("\n") + 1
            hits.append({"kind": name, "line": line, "text": m.group(0)[:80]})
    return hits


def dafny_smoke_test(dafny: Optional[str] = None, artifacts_dir: Optional[str] = None) -> Dict[str, Any]:
    """确认这台机器上的 Dafny 是真能验证的 —— 用一个必然失败和一个必然成功的例子。"""
    v = DafnyVerifier(dafny=dafny, timeout_s=120, artifacts_dir=artifacts_dir)
    bad = "method m() { assert 1 == 2; }"
    good = "method m() { assert 1 == 1; }"
    rb, rg = v.verify(bad, label="smoke_bad"), v.verify(good, label="smoke_good")
    return {
        "dafny": v.dafny,
        "version": v.version,
        "rejects_false_assertion": rb.status == "fail" and rb.error_count >= 1,
        "accepts_true_assertion": rg.clean,
        "bad_result": rb.as_dict(),
        "good_result": rg.as_dict(),
        "ok": rb.status == "fail" and rg.clean,
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Dafny 引擎自检")
    ap.add_argument("--dafny", default=None)
    ap.add_argument("--artifacts", default=None)
    a = ap.parse_args()
    print(json.dumps(dafny_smoke_test(a.dafny, a.artifacts), ensure_ascii=False, indent=2))
