# 实验笔记:DafnyBench 早期 Harness 验收记录（历史归档）

> **归档说明**：本文档记录的是 v1/v2 早期无真实模型调用时的本机 Dafny 4.11.0 骨架与数据集验收笔记。最新 NeurIPS/ICLR v2 架构（EL-MCTS、无神谕 `loop_block` 模式、强基线矩阵与离线测试）请参见仓库根目录 `README.md` 与 `code/scripts/test_p0_upgrades.py`。

全部数据来自本机实测(Dafny 4.11.0, macOS arm64)。**不含任何真实模型调用** ——
所有数字都是"注入参考答案"的结果,用于验证 harness 与数据集,不是模型能力证据。

## 1. 数据集可验证性审计

用 `ground_truth`(参考答案)逐条验证:

| 分层 | 样本 | verified | unverifiable(超时) | invalid(有反例) |
|---|---|---|---|---|
| 低(1-2 条不变式) | 14 | 14 (100%) | 0 | 0 |
| 中(3-4 条) | 14 | 14 (100%) | 0 | 0 |
| 高(5-10 条) | 16 | 16 (100%) | 0 | 0 |
| **合计** | **44** | **44 (100%)** | 0 | 0 |

耗时:低 4 s、中 4 s、高 6 s(4~5 个并发)。

**结论:数据集在 Dafny 4.11 下可靠。**

另外对 `hints_removed` 抽样 24 个:仅 2 个能验证通过 → **92% 的任务确实需要不变式**,
不是白送分。

### 必须记录的反例

| 任务 | 不变式 | 现象 |
|---|---|---|
| `613`(MoveZeroesToEnd) | 8 | **参考答案在 300 秒下仍超时** |

三档超时的实测:

```
外部超时  60s -> timed out after  50 seconds
外部超时 150s -> timed out after 140 seconds
外部超时 300s -> timed out after 290 seconds
```

**这是 Z3 解决不了,不是搜索失败。** 审计时必须单列 `unverifiable`,
否则会压住 VPR 上限,让机制比较失真。

## 2. 三种结果要分开统计

```
verified      参考答案通过
unverifiable  验证器超时 —— 不是证明失败,是求解器解决不了
invalid       参考答案被拒(有真实反例)—— 数据或环境问题,要单独查
```

**把 `unverifiable` 当成 `fail` 是最危险的错误**:它的表现是"所有机制在这题上都失败",
看起来像机制不行,实际是验证器不行。

## 3. Harness 正确性测试(无模型)

`test_runner_bench.py` 把参考答案当"模型给出的候选"注入:

| 分层 | naive_refine | omcps_mcts |
|---|---|---|
| 低(1-2 槽) | 100%, 2.00 次验证调用 | 100%, 2.00 次验证调用 |
| 中(3-4 槽) | 100%, 2.00 次验证调用 | 100%, 2.00 次验证调用 |
| 高(5-8 槽) | 75%, 2.00 次验证调用 | 75%, 2.00 次验证调用 |

- **LLM 调用数 = 0**(走 precomputed 通道,不触模型)
- 高层的 75% 就是任务 613 的超时
- 这两个数字**不是机制优劣**:参考答案已经告诉运行器正确表达式了,
  测的是"运行器能不能把它们拼起来并通过验证"

### 一个反直觉的中间结果

改 MCTS 之前,高层是这样的:

```
naive_refine  100% / 2.00 次
omcps_mcts     50% / 59.75 次   ← 烧掉 80 次预算只填满 3 个槽
```

改成"从完整提案出发 + 单槽变异"后变成 2.00 次。
**这不是 MCTS 变强了,是原来的实现方式错了。**

## 4. 复现命令

```bash
cd scripts
bash fetch_data.sh

# 数据规模
python3 dafnybench.py
python3 dafnybench.py --min-inv 1 --max-inv 4

# 可验证性审计
python3 audit_verifiability.py --min-inv 5 --max-inv 10 --limit 16 --timeout 75 --workers 4

# harness 正确性(不需要模型)
python3 test_runner_bench.py --min-inv 1 --max-inv 2 --limit 6
python3 test_runner_bench.py --min-inv 3 --max-inv 4 --limit 5
python3 test_runner_bench.py --min-inv 5 --max-inv 8 --limit 4 --timeout 90
```

## 5. 跑真实模型时会看到的输出字段

```json
{
  "client": {"backend": "anthropic", "model": "claude-...", "is_real_model": true},
  "aggregate": {
    "naive_refine": {"VPR_pct": ..., "mean_verifier_calls": ..., "mean_total_tokens": ...},
    "omcps_mcts":   {"VPR_pct": ..., "mean_verifier_calls": ..., "mean_total_tokens": ...}
  }
}
```

**先看 `is_real_model` 是不是 `true`。** 是 `false` 就说明结果来自夹具或回放,
不得作为实验证据。

每次 LLM 调用会写一行 `artifacts/transcript_bench.jsonl`
(prompt / response / token 数 / 模型 / 是否回放),可审计、可离线复现。

## 6. 尚未验证的部分

- **没有任何真实模型的数据。** 本机无 API key、无本地模型。
- 模型返回格式与解析器的兼容性未测(夹具太干净)。
- 真实 API 的 token 计量未测(夹具用的是字符数估算)。
