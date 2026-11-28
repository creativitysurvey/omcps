# OMCPS 实验 Skill —— 安装与使用

在真实 Dafny 上跑「LLM 提循环不变式候选 → 验证器判 → 报错回喂」的实验，计量 VPR / token / 调用次数。

---

## 0. 你需要三样东西

| 依赖 | 版本 | 说明 |
|---|---|---|
| Python | ≥ 3.9 | 只用标准库，不需要 pip install |
| Dafny | 4.11.0(推荐) | 唯一的硬依赖，SMT 求解器已内置 |
| 一个 LLM 的 API key | 任意 OpenAI 兼容服务 | DeepSeek / Kimi / Qwen / GPT 都行 |

装 Dafny(macOS arm64):

```bash
curl -sSL -o /tmp/dafny.zip https://github.com/dafny-lang/dafny/releases/download/v4.11.0/dafny-4.11.0-arm64.zip
unzip -q /tmp/dafny.zip -d ~/tools/
~/tools/dafny/dafny --version     # 应输出 4.11.0+...
```

Linux 把 `dafny-4.11.0-arm64.zip` 换成 `dafny-4.11.0-x64.zip` 即可。

---

## 1. 放到技能目录

**Cherry Studio**(macOS):

```bash
cp -R omcps-experiment "$HOME/Library/Application Support/CherryStudio/Data/Skills/"
```

放好后**重启 Cherry Studio**(或重开会话)，技能列表里会出现 `omcps-experiment`。

想全局给别的 Agent 用，就放到各自平台的 skills 目录；SKILL.md 是通用格式，Claude Code 放 `~/.claude/skills/` 也能用。

---

## 2. 数据自带

`scripts/data/dafnybench/test.json` 已包含(3 MB，782 个 DafnyBench 任务)，不用再下载。
缺了就执行:`bash scripts/fetch_data.sh`。

---

## 3. 跑起来

先跑 1 题冒烟(约 1 分钟)：

```bash
cd .../Skills/omcps-experiment/scripts
export OMCPS_API_KEY=你的key
python3 evaluate.py \
  --backend deepseek --model deepseek-chat \
  --stratum high --task-ids 202 --seeds 1 --nmax 25 --timeout 120 \
  --dafny ~/tools/dafny/dafny \
  --out-dir results/smoke
```

看到 `VPR` 和 `配对差` 就说明通了。

正式跑(36 题 × 3 seeds × 2 机制 = 216 次):

```bash
python3 evaluate.py --backend deepseek --model deepseek-chat \
  --stratum all --limit 12 --seeds 3 --nmax 25 --timeout 120 \
  --dafny ~/tools/dafny/dafny --out-dir results/main
```

---

## 4. 接别家模型(OpenAI 兼容)

```bash
export OMCPS_API_KEY=你的key
python3 evaluate.py --backend openai-compatible \
  --base-url https://api.moonshot.cn/v1/chat/completions --model kimi-k3.1-pro \
  --stratum high --task-ids 202 --seeds 1 --dafny ~/tools/dafny/dafny --out-dir results/kimi
```

**各家差异(踩过的坑，详见 `references/model-access.md`)**：

- **Kimi / Moonshot**:必须关思考，否则 2048 token 全烧在 reasoning 上，正文为空
- **Qwen 思考版**:关思考用 `enable_thinking:false`；不关单次调用可超 300 秒
- **阿里云百炼 Token 套餐**:接口不是 `dashscope.aliyuncs.com`，是 `token-plan.<region>.maas.aliyuncs.com`，且 key 是 `o1_` 开头的混淆串，要先解码

关思考的通用写法(不用改代码)：

```bash
export OMCPS_EXTRA_BODY='{"thinking":{"type":"disabled"}}'   # Kimi
export OMCPS_DISABLE_THINKING=1                              # Qwen
export OMCPS_MAX_TOKENS=2048                                 # 默认值，可调
```

---

## 5. 结果在哪

```
results/<目录>/
├── report.md        人读的报告(推荐先看这个)
├── results.json     机器读的
├── runs.csv         一行一次运行
├── runs.jsonl       追加式日志(断点续跑靠它)
└── artifacts/       每次验证的 .dfy 源码
```

**断点续跑**：同一条命令重跑即可，已完成的 `(任务, 机制, seed)` 会跳过。

跨模型汇总：

```bash
python3 merge_models.py --root results --include 'model-*'
```

---

## 6. 三个必看的前提(否则结论会错)

1. **骨架把槽位数告诉了模型**。槽位数读自 `ground_truth`，比真实场景宽松；程序主体也是给定的，测的是"不变式合成"，不是端到端证明合成。
2. **朴素基线有缺陷**。`runner_bench._naive` 只往空槽写，槽填满后无法改写，实测 10/12 次运行只用了 2 次验证调用。所以它更接近"一次性填充"。修法见 `references/experiment-notes.md`。
3. **`unverifiable` 不是失败**。验证器超时(连参考答案都可能超时)要单列，算进 VPR 会压低上限。

---

## 7. 目录结构

```
omcps-experiment/
├── SKILL.md                    触发描述 + 工作流
├── references/
│   ├── experiment-notes.md     审计数据、三种结果、踩坑记录
│   └── model-access.md         各家 API 接入细节
└── scripts/
    ├── evaluate.py             跑实验 + 出报告
    ├── runner_bench.py         三种机制的实现(naive / MCTS / random)
    ├── llm_client.py           LLM 客户端(curl 传输，绕过本地代理证书问题)
    ├── dafnybench.py           数据集加载 + 骨架生成
    ├── dafny_engine.py         验证器封装(超时/三态解析)
    ├── merge_results.py        跨分层合并
    ├── merge_models.py         跨模型合并
    ├── scaling_table.py        预算扫描表
    ├── audit_verifiability.py  数据集可验证性审计
    ├── test_runner_bench.py    harness 自测(注入参考答案)
    ├── test_scaffold.py        骨架保真度测试
    └── data/dafnybench/test.json
```
