# 各家模型接入备忘

所有接入都走 OpenAI 兼容的 `/chat/completions`。`llm_client.py` 用 **curl** 发请求(不是 Python 的 requests)，原因是本机 HTTPS 被本地代理重签名时，Python 自带证书库会报
`SSL: CERTIFICATE_VERIFY_FAILED ... self-signed certificate in certificate chain`，而 curl 用系统钥匙串能过。**不要**为了跑通去关 TLS 校验。

---

## DeepSeek

```bash
export OMCPS_API_KEY=sk-...
python3 evaluate.py --backend deepseek --model deepseek-chat ...
```

- 地址:`https://api.deepseek.com/chat/completions`(内置)
- 非思考模型，直接可用
- 余额不足时 HTTP 402，harness 会 fail-fast 并打印原因

## Moonshot / Kimi

```bash
export OMCPS_API_KEY=sk-...
export OMCPS_EXTRA_BODY='{"thinking":{"type":"disabled"}}'
python3 evaluate.py --backend openai-compatible \
  --base-url https://api.moonshot.cn/v1/chat/completions \
  --model kimi-k3.1-pro ...
```

- 国内站 `api.moonshot.cn`，国际站 `api.moonshot.ai`(key 不通用，用错站返回 401 Invalid Authentication)
- 可用模型:`kimi-k3.1-pro`、`kimi-k3`、`kimi-k2.6`、`kimi-k2.7-code`
- **必须关思考**：实测 `kimi-k3.1-pro` 开思考时 73 秒、2048 token 全被 reasoning 吃掉、`content` 为空(`finish_reason=length`)；关掉后 5.5 秒、263 token、JSON 完整
- 关思考的字段是 `thinking: {"type": "disabled"}`，不是 `enable_thinking`

## 阿里云百炼 / Qwen

### 情况 A:普通百炼 API-KEY

```bash
export OMCPS_API_KEY=sk-...(35 位，纯字母数字，没有点)
python3 evaluate.py --backend openai-compatible \
  --base-url https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions \
  --model qwen3-max ...
```

### 情况 B:Token 套餐(个人版)

购买页给的不是 key，而是一条安装命令：

```
curl -fsSL https://bailian.aliyun.com/token-plan.cn-beijing.sh | bash -s -- o1_xxxxx
```

三个要点：

1. `o1_` 开头那串是**混淆过的 key**，脚本里有纯 bash 的 Feistel 解码器 `decode_token_plan_key`。可以只提取解码函数来还原，不必执行整个安装脚本。
2. 接口是套餐专属域名：`https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/chat/completions`
   —— 拿这套 key 去打 `dashscope.aliyuncs.com` 会一直 401，这不是 key 坏了。
3. 思考模式默认开，单次调用可超 300 秒；关闭字段 `enable_thinking: false`，或设 `thinking_budget` 限制思考 token。

可用模型(以 `/models` 返回为准)：`qwen3.8-max`、`qwen3.7-plus`、`qwen3.8-flash`、`glm-5.2`、`deepseek-v4-pro` 等。

注意：Token 套餐的 key 会失效(实测两小时内从可用变 401)，长实验要盯着。

---

## 关思考 / 调参的环境变量一览

| 变量 | 作用 |
|---|---|
| `OMCPS_API_KEY` | key(默认从这个变量读，可用 `--api-key-env` 换名) |
| `OMCPS_MAX_TOKENS` | 单次生成上限，默认 2048 |
| `OMCPS_DISABLE_THINKING=1` | 发 `enable_thinking:false`(Qwen 系) |
| `OMCPS_THINKING_BUDGET=512` | 发 `thinking_budget`(Qwen 系，限制思考 token) |
| `OMCPS_EXTRA_BODY='{...}'` | 任意 JSON 合并进请求体(Kimi 用这个) |

---

## 排错顺序

1. **401** → key 错 / 站点错(国内 vs 国际) / 套餐 key 打错域名
2. **404 model_not_found** → 模型名不对，先 `curl <base>/models` 列出来
3. **超时(>120s 无响应)** → 思考没关；或换 flash 类小模型
4. **返回空 content** → token 被 reasoning 吃光，关思考或加大 `OMCPS_MAX_TOKENS`
5. **JSON 解析失败** → 模型加了前言/代码块；`proposer.py` 会剥 ``` 围栏，仍失败就换模型
