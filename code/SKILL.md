---
name: omcps-experiment
description: 在真实数据上跑 OMCPS 实验:把 DafnyBench 程序挖成不变式空槽,让策略 LLM 提候选、真 Dafny 验证、报错回喂精化,并计量 VPR / token / 调用数。当任务涉及 OMCPS 实验、证明搜索基准、MCTS 与朴素精化对比、Dafny 循环不变式合成、或需要评估"搜索机制在真实基准上是否有效"时使用。
---

# OMCPS 实验(真实 LLM 在环 + 真 Dafny)

把论文里那套实验**真正跑起来**。三件事和"玩具版"不同:

1. **候选不变式由策略 LLM 提**,不是我手写死的池子
2. **验证由真 Dafny 完成**,不是模拟器
3. **数据是真实的**:DafnyBench 782 个任务

## 最短流程

```bash
cd scripts
bash fetch_data.sh                      # 下载数据(约 3 MB)
python3 dafnybench.py                   # 看规模与分层
python3 test_runner_bench.py --limit 5  # 不用模型,先验证 harness 正确
```

**跑真实验前必须配置模型**(严格模式,没配就拒绝运行):

```bash
export ANTHROPIC_API_KEY=...            # 或 OPENAI_API_KEY / DEEPSEEK_API_KEY
python3 runner_bench.py --min-inv 1 --max-inv 2 --limit 8 \
  --mechanisms naive_refine,omcps_mcts --dafny /path/to/dafny
```

## 数据

`fetch_data.sh` 拉的是 [sun-wendy/DafnyBench](https://github.com/sun-wendy/DafnyBench):

| 字段 | 用途 |
|---|---|
| `ground_truth` | 完整正确解 —— 用来挖空槽 + 当参考答案 |
| `hints_removed` | 去提示版 —— 给模型做的题 |
| `test_file` | 原始文件名 |

**分层按不变式条数**(这是"证明深度"的代理,判据来自实测):

| 分层 | 条数 | 任务数(含 while) | 预期 |
|---|---|---|---|
| low | 1-2 | 148 | 搜索能覆盖 |
| mid | 3-4 | 125 | 边界带 |
| high | ≥5 | 133 | 搜索够不着 |

## 骨架机制(本 Skill 的关键设计)

拿 `ground_truth` 当结构模板,把不变式挖成 `// @@SLOT_k@@`,让搜索填空:

```
ground_truth:  invariant 0 <= i <= n
骨架:          // @@SLOT_0@@
模型输出:      {"0": ["0 <= i <= n", "i >= 0"]}
```

**取舍必须说清**:**槽位数是给定的**,即系统预先知道"需要几条不变式"。
论文里模型连这个都得自己判断 —— 本实验比论文宽松。

验收:填参考答案后**语义上必须通过**,填空必须失败(实测 24/24 通过、12/12 填空失败)。

## 决策规则

| 观察 | 该做什么 |
|---|---|
| 槽位数 ≤ 4 | 搜索有意义,两种机制都能跑 |
| 槽位数 ≥ 5 | **MCTS 从空槽爬不上去** —— 必须从"LLM 完整提案"出发做单槽变异 |
| 参考答案都验不过 | 是验证器超时,不是机制失败,**单独标 unverifiable** |

## 四个实测坑(都踩过,别再踩)

1. **贪婪基线不能用"严格变好"当接受判据。** 空骨架与"只填对一条"的奖励常常相同,
   严格判据会让基线一个槽都填不上就退出 —— **把基线做残比出来的差距不诚实**。
   要用"不倒退即可接受"。

2. **MCTS 必须从完整提案出发。** 槽数 = 问题深度。从全空槽爬,5~8 槽的树要爬到第 5~8 层,
   实测 Nmax=80 只填满 3 个槽;改成"完整提案 + 单槽变异"后 **80 次降到 2 次**。

3. **Dafny 有自己的验证时限(默认 30 s)。** 不显式设置 `--verification-time-limit`,
   大程序会报 "timed out after 30 seconds" —— **看起来像证明失败,其实是验证器放弃**。
   这会把"求解器解决不了"误记成"机制不行"。

4. **数据集里有参考答案都超时的任务。** 实测 `613`(MoveZeroesToEnd)在 300 秒下仍超时。
   这类任务会压住 VPR 上限,审计时必须单列。

## 边界

- **严格模式**:没配模型就报错退出,不用模拟数据冒充实测结果。
- `--backend offline-fixture` 只验证 harness,**结果不得当证据**。
- 本次交付时**未在真实模型上跑过**(本机无 API key),所有数字均来自"注入参考答案"的 harness 测试。
- `test_runner_bench.py` 的 VPR 是**理论上限**(模型全答对时),不是模型能力。

## 参考

- `references/experiment-notes.md` —— 数据集审计数据、三种判定(verified/unverifiable/invalid)、
  两个机制的实测调用数对比、复现命令。
- `scripts/`:

| 文件 | 作用 |
|---|---|
| `runner_bench.py` | 实验运行器(骨架驱动,双机制) |
| `dafnybench.py` | 数据加载 + 骨架生成 |
| `llm_client.py` | 模型接入(严格模式 + 转录 + 回放) |
| `proposer.py` | 提示词与候选解析 |
| `search.py` | 机制实现(供 v1 玩具任务用) |
| `audit_verifiability.py` | 用参考答案审计数据集可验证性 |
| `test_runner_bench.py` | 无模型 harness 测试 |
| `dafny_engine.py` | 真 Dafny 调用与三态解析 |
| `fetch_data.sh` | 下载数据 |

## 环境

```bash
# Dafny:自包含二进制,不需要 .NET
brew install dafny                                    # 或
python3 runner_bench.py --dafny /path/to/dafny ...    # 或
export OMCPS_DAFNY=/path/to/dafny
```
