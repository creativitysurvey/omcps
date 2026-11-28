#!/usr/bin/env bash
# 下载 DafnyBench 数据到 scripts/data/dafnybench/test.json(约 3 MB)
set -euo pipefail
cd "$(dirname "$0")"
OUT="data/dafnybench/test.json"
if [ -f "$OUT" ]; then
  echo "已存在:$OUT(想重下就先删掉)"
  exit 0
fi
URL="https://raw.githubusercontent.com/sun-wendy/DafnyBench/main/DafnyBench/test.json"
mkdir -p "$(dirname "$OUT")"
echo "下载 $URL"
curl -sSL --retry 3 -m 300 -o "$OUT" "$URL"
python3 - "$OUT" <<'PY'
import json, sys
rows = json.load(open(sys.argv[1], encoding="utf-8"))
need = {"ground_truth", "hints_removed", "test_file", "test_ID"}
missing = [i for i, r in enumerate(rows[:20]) if not need.issubset(r)]
print(f"条目数 {len(rows)};字段校验 {'通过' if not missing else '失败:' + str(missing)}")
PY
echo "完成:$OUT"