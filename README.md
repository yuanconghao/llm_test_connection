# 多厂商 LLM 连通性测试工具

针对国内主流 LLM 厂商（智谱 GLM、MiniMax 等）的 API 连通性与性能基准测试脚本，提供 **OpenAI SDK** 和 **Anthropic SDK** 两个版本，支持思维链（Thinking / Reasoning）提取。

## 脚本说明

| 文件 | 协议 | 适用场景 |
|------|------|----------|
| `test_llm_openai_sdk.py` | OpenAI 兼容接口 | 通过 `openai` 库调用各厂商 OpenAI 格式端点 |
| `test_llm_anthropic_sdk.py` | Anthropic 兼容接口 | 通过 `anthropic` 库调用各厂商 Anthropic 格式端点，支持 Extended Thinking |

## 环境准备

```bash
pip install openai anthropic
```

Python 版本要求：>= 3.10

## 快速开始

```bash
# OpenAI SDK 版
python test_llm_openai_sdk.py

# Anthropic SDK 版
python test_llm_anthropic_sdk.py
```

## 配置说明

两个脚本顶部均有配置区域，按需修改：

```python
ITERATIONS           = 5    # 每个模型测试轮次
TIMEOUT              = 60   # 单次请求超时（秒）
SLEEP_BETWEEN_ROUNDS = 0    # 轮次间等待（秒），遇到限流时可调大
```

### 添加 / 修改厂商

在 `PROVIDERS` 列表中增减条目即可。每个厂商配置字段如下：

**OpenAI SDK 版**

```python
{
    "label":           "厂商名",
    "base_url":        "https://xxx/v1",
    "api_key":         "your-api-key",
    "reasoning_split": False,   # MiniMax 专有：True 时思维链分离到 reasoning_details
    "models": ["model-a", "model-b"],
}
```

**Anthropic SDK 版**

```python
{
    "label":           "厂商名",
    "base_url":        "https://xxx/api/anthropic",
    "api_key":         "your-api-key",
    "thinking":        False,   # True = 开启 Extended Thinking
    "thinking_budget": 5000,    # 思考过程最大 token 数
    "max_tokens":      8000,    # 必须 > thinking_budget
    "models": ["model-a"],
}
```

> **安全提示**：建议将 `api_key` 改为从环境变量读取，避免密钥硬编码后泄露：
> ```python
> import os
> "api_key": os.environ["GLM_API_KEY"],
> ```

## 测试内容

每轮从以下 5 条提示中循环选取一条发送：

1. 讲一个关于程序员的简短冷笑话
2. 用两句话通俗地解释什么是量子纠缠
3. Python 列表推导式和 map() 的核心区别是什么？
4. 给我三个提高工作专注力的具体建议
5. 一句话总结：什么是梯度下降？

## 输出格式

测试结束后输出两张表：

**表1：性能汇总**（按平均响应时间升序排列）

```
厂商       模型                     模式             成功率    avg(s)   min(s)   max(s)   p95(s)    avg_tok
GLM        glm-4.5                  standard         5/5       1.234    0.987    1.678    1.601        256
MiniMax    MiniMax-M2.5             reasoning_split  5/5       2.100    1.800    2.500    2.456        312
```

**表2：完整响应记录**（含思维链原文预览）

逐轮展示每次请求的 Prompt、Thinking（前 300 字符）、Response 全文及耗时 / token 数。

## 思维链提取逻辑

### OpenAI SDK 版

| 情况 | 提取方式 |
|------|----------|
| MiniMax `reasoning_split=True` | `message.model_extra["reasoning_details"][0]["text"]` |
| GLM | `message.model_extra["reasoning_content"]` |
| 通用 `<think>` 标签 | 从 `content` 中解析 `<think>...</think>` |

### Anthropic SDK 版

通过 `thinking` 参数启用 Extended Thinking，响应中的 `thinking` 块与 `text` 块分别提取。

## 当前支持的厂商与模型

| 厂商 | 模型 | OpenAI SDK | Anthropic SDK |
|------|------|:----------:|:-------------:|
| 智谱 GLM | glm-4.5 / glm-4.7 / glm-5 | ✓ | ✓ |
| MiniMax（国内）| MiniMax-M2.5 / MiniMax-M2.5-highspeed | ✓ | ✓ |
| MiniMax（国际）| MiniMax-M2.5 / MiniMax-M2.5-highspeed | — | ✓ |
| Anthropic 官方 | claude-3-7-sonnet 等 | — | ✓（注释中） |
