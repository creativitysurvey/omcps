#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
llm_client.py —— 实验用的策略模型接入(严格模式)
================================================
论文里的策略 LLM(π_θ)在这个系统里干两件事:
  1. 提出候选不变式(初始提案 + 依据 Dafny 报错精化)
  2. 给出候选排序(决定搜索的探索顺序)

**没有真模型,这两件事都不成立。** 所以本模块的硬规矩:

  严格模式(默认):找不到可用模型 -> 抛 ModelUnavailable,实验拒绝运行。
  绝不用"温度噪声"之类的模拟冒充实测数据。

三个后端:
  - anthropic / openai / deepseek : 走 HTTP API,需要 key
  - replay                        : 从本地转录文件回放**真实历史调用**(用于无网复现);
                                    它只回放已记录的真实响应,不会凭空生成,
                                    且输出里带 `replayed=True` 标记。
  - offline-fixture               : 明确标注的**离线夹具**,内容是人手写的、
                                    不是模型产出。仅用于验证 harness 自身能跑通,
                                    其结果**不得**当作模型能力证据。

每次调用都写转录(transcript.jsonl):prompt / response / token 数 / 模型 / 时间。
转录有两个用途:审计,以及在没有网络时精确复现同一次实验。
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


class ModelUnavailable(RuntimeError):
    """没有可用的策略模型。严格模式下实验拒绝运行。"""


# ---------------------------------------------------------------------------
# 调用结果
# ---------------------------------------------------------------------------

@dataclass
class LLMResult:
    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    backend: str = ""
    replayed: bool = False          # True = 来自回放,不是本次真实调用
    fixture: bool = False           # True = 人手写的离线夹具,不是模型产出
    elapsed_s: float = 0.0
    error: Optional[str] = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def as_dict(self) -> Dict[str, Any]:
        d = dict(self.__dict__)
        d["total_tokens"] = self.total_tokens
        d["text"] = self.text if len(self.text) < 4000 else self.text[:4000] + "...<truncated>"
        return d


# ---------------------------------------------------------------------------
# 转录
# ---------------------------------------------------------------------------

class Transcript:
    """把每次模型调用记进 JSONL。既是审计证据,也是回放数据源。"""

    def __init__(self, path: Optional[str]):
        self.path = Path(path) if path else None
        self.n = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self._lock = threading.Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, kind: str, prompt: str, res: LLMResult, extra: Optional[Dict] = None) -> None:
        with self._lock:
            self.n += 1
            self.prompt_tokens += res.prompt_tokens
            self.completion_tokens += res.completion_tokens
            if not self.path:
                return
            row = {
                "n": self.n, "kind": kind, "ts": time.time(),
                "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16],
                "response": res.text, "model": res.model, "backend": res.backend,
                "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens,
                "replayed": res.replayed, "fixture": res.fixture,
            }
            if extra:
                row.update(extra)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {"calls": self.n, "prompt_tokens": self.prompt_tokens,
                    "completion_tokens": self.completion_tokens,
                    "total_tokens": self.prompt_tokens + self.completion_tokens,
                    "path": str(self.path) if self.path else None}


# ---------------------------------------------------------------------------
# 后端
# ---------------------------------------------------------------------------

_ENDPOINTS = {
    "anthropic": ("https://api.anthropic.com/v1/messages", "ANTHROPIC_API_KEY"),
    "openai": ("https://api.openai.com/v1/chat/completions", "OPENAI_API_KEY"),
    "deepseek": ("https://api.deepseek.com/chat/completions", "DEEPSEEK_API_KEY"),
}


class LLMClient:
    """策略模型客户端。没有可用后端时构造即失败(严格模式)。"""

    def __init__(self, backend: str = "auto", model: str = "", api_key: str = "",
                 transcript: Optional[Transcript] = None, timeout_s: float = 120.0,
                 replay_path: Optional[str] = None, fixture_path: Optional[str] = None,
                 strict: bool = True, max_tokens: int = 2048,
                 base_url: str = "", api_key_env: str = "OMCPS_API_KEY",
                 temperature: Optional[float] = None):
        self.timeout_s = float(timeout_s)
        # 思考型模型(如 qwen3.x-max)会把 reasoning 计入 completion_tokens,
        # 2048 可能被思考吃掉导致 JSON 截断。用环境变量兜底,默认值不变。
        self.max_tokens = int(os.environ.get("OMCPS_MAX_TOKENS", max_tokens))
        env_temp = os.environ.get("OMCPS_TEMPERATURE", "").strip()
        if temperature is not None:
            self.temperature: Optional[float] = float(temperature)
        elif env_temp:
            self.temperature = float(env_temp)
        else:
            self.temperature = None
        self.transcript = transcript or Transcript(None)
        self.backend = ""
        self.model = model or ""
        self.api_key = ""
        self.base_url = base_url.strip()
        self.api_key_env = api_key_env
        self._replay: List[Dict[str, Any]] = []
        self._replay_i = 0
        self._fixture: Dict[str, str] = {}
        self.fixture = False

        if backend == "replay" or (backend == "auto" and replay_path):
            if not replay_path or not Path(replay_path).exists():
                raise ModelUnavailable(f"回放模式需要存在的转录文件:{replay_path}")
            self.backend = "replay"
            with open(replay_path, encoding="utf-8") as fh:
                self._replay = [json.loads(l) for l in fh if l.strip()]
            self.model = self.model or (self._replay[0]["model"] if self._replay else "replayed")
            return

        if backend == "offline-fixture" or (backend == "auto" and fixture_path):
            if not fixture_path or not Path(fixture_path).exists():
                raise ModelUnavailable(f"夹具模式需要存在的文件:{fixture_path}")
            self.backend = "offline-fixture"
            self.fixture = True
            with open(fixture_path, encoding="utf-8") as fh:
                self._fixture = json.load(fh)
            self.model = self.model or "offline-fixture"
            return

        # 任何 OpenAI 兼容的服务(智谱 / Kimi / Qwen / vLLM 等)
        if backend == "openai-compatible":
            if not self.base_url:
                raise ModelUnavailable("openai-compatible 需要 --base-url")
            if not self.model:
                raise ModelUnavailable("openai-compatible 需要 --model")
            self.api_key = api_key or os.environ.get(api_key_env, "")
            if not self.api_key and strict:
                raise ModelUnavailable(
                    f"openai-compatible 需要 key:设 {api_key_env} 或传 --api-key")
            self.backend = "openai-compatible"
            return

        # 真实 API
        if backend == "auto":
            for name in ("anthropic", "openai", "deepseek"):
                if os.environ.get(_ENDPOINTS[name][1]):
                    backend = name
                    break
            else:
                if strict:
                    raise ModelUnavailable(
                        "没有可用的策略模型。请设置以下任一环境变量后重试:\n"
                        "  ANTHROPIC_API_KEY / OPENAI_API_KEY / DEEPSEEK_API_KEY\n"
                        "或指定 --backend replay --replay <转录文件> 复现已记录的实验,\n"
                        "或 --backend offline-fixture --fixture <文件> 只验证 harness(结果不得当证据)。\n"
                        "拒绝降级:不会用模拟数据冒充实测结果。"
                    )
                backend = ""

        if backend and backend not in _ENDPOINTS:
            raise ModelUnavailable(f"未知后端:{backend};可选 {sorted(_ENDPOINTS)} 或 replay / offline-fixture")

        key_env = _ENDPOINTS[backend][1] if backend else ""
        self.api_key = api_key or (os.environ.get(key_env, "") if key_env else "")
        if backend and not self.api_key and strict:
            raise ModelUnavailable(f"后端 {backend} 需要 {key_env};当前未设置。")
        self.backend = backend
        if not self.model:
            self.model = {"anthropic": "claude-3-5-sonnet-latest",
                          "openai": "gpt-4o",
                          "deepseek": "deepseek-chat"}.get(backend, "")

    # ------------------------------------------------------------------
    @property
    def available(self) -> bool:
        return bool(self.backend)

    def complete(self, prompt: str, system: str = "", kind: str = "propose") -> LLMResult:
        t0 = time.time()
        if self.backend == "replay":
            res = self._do_replay(prompt, kind)
        elif self.backend == "offline-fixture":
            res = self._do_fixture(prompt, kind)
        else:
            res = self._do_http(prompt, system)
        res.elapsed_s = round(time.time() - t0, 3)
        self.transcript.record(
            kind, prompt, res,
            extra={"system": system[:400], "temperature": self.temperature},
        )
        return res

    # ---- 回放:只吐已记录的真实响应 ----
    def _do_replay(self, prompt: str, kind: str) -> LLMResult:
        h = hashlib.sha256(prompt.encode()).hexdigest()[:16]
        for row in self._replay[self._replay_i:]:
            if row.get("prompt_sha256") == h and row.get("kind") == kind:
                self._replay_i = self._replay.index(row) + 1
                return LLMResult(text=row["response"], model=row.get("model", ""),
                                 prompt_tokens=row.get("prompt_tokens", 0),
                                 completion_tokens=row.get("completion_tokens", 0),
                                 backend="replay", replayed=True)
        # 找不到精确匹配就顺序退一格(允许 prompt 有微小差异)
        if self._replay_i < len(self._replay):
            row = self._replay[self._replay_i]
            self._replay_i += 1
            return LLMResult(text=row["response"], model=row.get("model", ""),
                             prompt_tokens=row.get("prompt_tokens", 0),
                             completion_tokens=row.get("completion_tokens", 0),
                             backend="replay", replayed=True)
        return LLMResult(text="", model=self.model, backend="replay", replayed=True,
                         error="回放数据已耗尽")

    # ---- 离线夹具:人手写的固定回答,标注清楚 ----
    def _do_fixture(self, prompt: str, kind: str) -> LLMResult:
        for key, val in self._fixture.items():
            if key in prompt:
                return LLMResult(text=val, model="offline-fixture",
                                 prompt_tokens=len(prompt) // 4,
                                 completion_tokens=len(val) // 4,
                                 backend="offline-fixture", fixture=True)
        return LLMResult(text="[]", model="offline-fixture",
                         prompt_tokens=len(prompt) // 4, completion_tokens=1,
                         backend="offline-fixture", fixture=True)

    # ---- 真实 HTTP ----
    def _build_request_body(self, prompt: str, system: str) -> Tuple[str, Dict[str, Any], Dict[str, str]]:
        """Construct (url, body, headers) for HTTP API backends."""
        if self.backend == "openai-compatible":
            url = self.base_url
        else:
            url, _ = _ENDPOINTS[self.backend]
        if self.backend == "anthropic":
            body: Dict[str, Any] = {
                "model": self.model,
                "max_tokens": self.max_tokens,
                "messages": [{"role": "user", "content": prompt}],
            }
            if system:
                body["system"] = system
            if self.temperature is not None:
                body["temperature"] = self.temperature
            headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01",
                       "content-type": "application/json"}
        else:
            msgs = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": prompt}]
            body = {"model": self.model, "max_tokens": self.max_tokens, "messages": msgs}
            if self.temperature is not None:
                body["temperature"] = self.temperature
            headers = {"authorization": f"Bearer {self.api_key}", "content-type": "application/json"}
            # Qwen3.x 等思考型模型默认会把 reasoning 算进输出,单次调用可超 5 分钟。
            # 需要跨模型可比(DeepSeek-Chat 也是非思考模式)时,用这个开关关掉思考。
            if self.backend == "openai-compatible":
                if os.environ.get("OMCPS_DISABLE_THINKING") == "1":
                    body["enable_thinking"] = False
                budget = os.environ.get("OMCPS_THINKING_BUDGET")
                if budget:
                    body["thinking_budget"] = int(budget)
                # 各家关思考的字段名不同:Qwen 用 enable_thinking,Moonshot/Kimi 用
                # thinking={type: disabled}。用 JSON 覆盖,避免为每个厂商改代码。
                extra = os.environ.get("OMCPS_EXTRA_BODY")
                if extra:
                    body.update(json.loads(extra))
        return url, body, headers

    def _do_http(self, prompt: str, system: str) -> LLMResult:
        url, body, headers = self._build_request_body(prompt, system)

        # 传输层优先用 curl。
        #
        # 为什么:某些机器的 HTTPS 被本地代理/安全软件重签名(MITM),curl 用系统钥匙串
        # 能验证通过,而 Python 自带证书库会报
        #   SSL: CERTIFICATE_VERIFY_FAILED ... self-signed certificate in certificate chain
        # 用 curl 既解决信任链问题,**又不需要关闭 TLS 校验**(比关校验安全)。
        payload = None
        last_err = ""
        code = 0
        for attempt in range(4):
            payload, last_err, code = self._post(url, body, headers)
            if payload is not None and not last_err:
                break
            if code in (401, 402, 403, 404) or attempt == 3:
                return LLMResult(text="", model=self.model, backend=self.backend,
                                 error=last_err or f"HTTP {code}")
            time.sleep(min(2 ** attempt, 8))
        if payload is None:                                                # pragma: no cover
            return LLMResult(text="", model=self.model, backend=self.backend,
                             error=last_err or "未知传输失败")

        if self.backend == "anthropic":
            text = "".join(b.get("text", "") for b in payload.get("content", []))
            usage = payload.get("usage", {})
            pt, ct = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
        else:
            text = payload.get("choices", [{}])[0].get("message", {}).get("content", "")
            usage = payload.get("usage", {})
            pt, ct = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
        return LLMResult(text=text or "", model=payload.get("model", self.model),
                         prompt_tokens=pt, completion_tokens=ct, backend=self.backend)

    # ------------------------------------------------------------------
    def _post(self, url: str, body: Dict[str, Any], headers: Dict[str, str]):
        """发 POST,返回 (payload|None, error|None, http_code)。优先 curl。"""
        data = json.dumps(body)
        if shutil.which("curl"):
            cmd = ["curl", "-sS", "-m", str(max(1, int(self.timeout_s))),
                   "-w", "\n%{http_code}", "-X", "POST", url]
            for k, v in headers.items():
                cmd += ["-H", f"{k}: {v}"]
            cmd += ["--data-binary", data]
            try:
                p = subprocess.run(cmd, capture_output=True, text=True,
                                   timeout=self.timeout_s + 15)
            except Exception as exc:                                       # noqa: BLE001
                return None, f"curl 调用失败: {type(exc).__name__}: {exc}", 0

            out = p.stdout or ""
            body_text, sep, code_s = out.rpartition("\n")
            code = 0
            if sep:
                try:
                    code = int(code_s.strip())
                except ValueError:
                    body_text, code = out, 0
            else:
                body_text = out

            if not body_text.strip():
                return None, f"curl exit {p.returncode}: {(p.stderr or '')[:300]}", code
            try:
                payload = json.loads(body_text)
            except json.JSONDecodeError:
                return None, f"响应不是 JSON(code={code}): {body_text[:300]}", code
            if code >= 400 or (isinstance(payload, dict) and payload.get("error")):
                msg = payload.get("error") if isinstance(payload, dict) else payload
                return None, f"HTTP {code}: {json.dumps(msg, ensure_ascii=False)[:300]}", code
            return payload, None, code

        # 没有 curl 时回退到 urllib
        req = urllib.request.Request(url, data=data.encode("utf-8"),
                                     headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8")), None, resp.status
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            return None, f"HTTP {exc.code}: {detail}", exc.code
        except Exception as exc:                                           # noqa: BLE001
            return None, f"{type(exc).__name__}: {exc}", 0

    # ------------------------------------------------------------------
    def describe(self) -> Dict[str, Any]:
        return {"backend": self.backend, "model": self.model,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "available": self.available,
                "is_real_model": (self.backend in _ENDPOINTS
                                  or self.backend == "openai-compatible") and self.available,
                "base_url": self.base_url or None,
                "is_replay": self.backend == "replay",
                "is_fixture": self.backend == "offline-fixture",
                "warning": ("fixture 模式的结果是离线夹具,不是模型产出,不得作为实验证据"
                            if self.backend == "offline-fixture" else
                            ("回放模式复现的是已记录的真实调用" if self.backend == "replay" else None))}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="模型接入自检")
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--model", default="")
    ap.add_argument("--base-url", default="")
    ap.add_argument("--api-key-env", default="OMCPS_API_KEY")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--replay", default=None)
    ap.add_argument("--fixture", default=None)
    ap.add_argument("--prompt", default="Reply with exactly: OK")
    a = ap.parse_args()
    try:
        c = LLMClient(backend=a.backend, model=a.model, replay_path=a.replay,
                      fixture_path=a.fixture, base_url=a.base_url,
                      api_key_env=a.api_key_env, temperature=a.temperature)
    except ModelUnavailable as exc:
        print(json.dumps({"available": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        raise SystemExit(2)
    print(json.dumps(c.describe(), ensure_ascii=False, indent=2))
    r = c.complete(a.prompt)
    print(json.dumps(r.as_dict(), ensure_ascii=False, indent=2))
    print(json.dumps(c.transcript.stats(), ensure_ascii=False, indent=2))
