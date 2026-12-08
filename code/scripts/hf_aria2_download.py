#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
hf_aria2_download.py —— 使用 aria2c 多线程断点续传下载 HuggingFace 模型到本地目录
==================================================================================
解决新版 huggingface_hub 在限速网络下走单连接/Xet 极慢的问题。
自动通过 HF REST API 获取仓库文件清单，跳过已完整下载的文件，
并用 `aria2c -c -x 16 -s 16 -j 4 --file-allocation=none` 并发高速拉取。

用法示例：
  python3 code/scripts/hf_aria2_download.py \
    --repo Qwen/Qwen2.5-Coder-32B-Instruct-AWQ \
    --out /data/liwei/models/Qwen2.5-Coder-32B-Instruct-AWQ
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional


def fetch_repo_tree(repo: str, endpoint: str, revision: str, token: str) -> List[Dict[str, Any]]:
    """Fetch recursive file tree with sizes via HF API."""
    base = endpoint.rstrip("/")
    url = f"{base}/api/models/{repo}/tree/{urllib.parse.quote(revision, safe='')}?recursive=true"
    headers = {"User-Agent": "hf-aria2-download/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    files = [it for it in items if it.get("type") == "file"]
    return files


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-connection aria2c HuggingFace model downloader.")
    ap.add_argument("--repo", required=True, help="HF repo id, e.g. Qwen/Qwen2.5-Coder-32B-Instruct-AWQ")
    ap.add_argument("--out", required=True, help="Local destination directory")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--endpoint", default="https://huggingface.co",
                    help="HF endpoint (default: https://huggingface.co; can also pass https://hf-mirror.com)")
    ap.add_argument("--connections", "-x", type=int, default=16, help="Connections per file (max 16)")
    ap.add_argument("--parallel-files", "-j", type=int, default=4, help="Concurrent files")
    ap.add_argument("--exclude-ext", default=".md,.png,.jpg,.jpeg,.gif",
                    help="Comma-separated extensions to skip (empty to download all)")
    ap.add_argument("--token-env", default="HF_TOKEN")
    a = ap.parse_args()

    if not shutil.which("aria2c"):
        print("Error: aria2c not found in PATH.", file=sys.stderr)
        return 2

    token = os.environ.get(a.token_env, "").strip()
    out_dir = Path(a.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    skip_exts = {e.strip().lower() for e in a.exclude_ext.split(",") if e.strip()}

    print(f"[hf_aria2] Listing {a.repo}@{a.revision} from {a.endpoint} ...")
    files = fetch_repo_tree(a.repo, a.endpoint, a.revision, token)
    if not files:
        print("Error: no files returned from HF API.", file=sys.stderr)
        return 1

    base = a.endpoint.rstrip("/")
    aria_lines: List[str] = []
    total_bytes = 0
    todo_bytes = 0
    todo_count = 0

    for f in files:
        rel = f["path"]
        size = int(f.get("size") or (f.get("lfs") or {}).get("size") or 0)
        if any(rel.lower().endswith(ext) for ext in skip_exts) and rel.lower() != "readme.md":
            continue
        if rel.startswith(".") and rel != ".gitattributes":
            continue
        total_bytes += size
        dst = out_dir / rel
        aria_ctrl = Path(str(dst) + ".aria2")
        if dst.exists() and not aria_ctrl.exists() and (size == 0 or dst.stat().st_size == size):
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = f"{base}/{a.repo}/resolve/{urllib.parse.quote(a.revision, safe='')}/{urllib.parse.quote(rel, safe='/')}"
        aria_lines.append(url)
        aria_lines.append(f"  dir={dst.parent}")
        aria_lines.append(f"  out={dst.name}")
        if token:
            aria_lines.append(f"  header=Authorization: Bearer {token}")
        todo_bytes += size
        todo_count += 1

    print(
        f"[hf_aria2] Repo files: {len(files)} ({total_bytes / 1e9:.2f} GB total) | "
        f"Remaining: {todo_count} files ({todo_bytes / 1e9:.2f} GB)"
    )
    if todo_count == 0:
        print(f"[hf_aria2] All files already downloaded in {out_dir}")
        return 0

    list_file = out_dir / ".aria2_download_list.txt"
    list_file.write_text("\n".join(aria_lines) + "\n", encoding="utf-8")

    conns = max(1, min(16, int(a.connections)))
    cmd = [
        "aria2c",
        "-i", str(list_file),
        "-c",
        "-j", str(max(1, int(a.parallel_files))),
        "-x", str(conns),
        "-s", str(conns),
        "-k", "1M",
        "--file-allocation=none",
        "--max-tries=0",
        "--retry-wait=5",
        "--timeout=60",
        "--connect-timeout=20",
        "--summary-interval=15",
        "--console-log-level=warn",
    ]
    print("[hf_aria2] Running:", " ".join(cmd))
    rc = subprocess.call(cmd)
    if rc == 0:
        try:
            list_file.unlink()
        except OSError:
            pass
        print(f"[hf_aria2] Download complete: {out_dir}")
    else:
        print(f"[hf_aria2] aria2c exited with code {rc} (re-run the same command to resume).", file=sys.stderr)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
