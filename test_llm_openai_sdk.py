"""
多厂商 LLM 测试 —— OpenAI SDK 版（支持 thinking 提取）
使用 openai Python 库，通过各厂商 OpenAI 兼容入口调用。

依赖: pip install openai
"""

import time
import statistics
import openai
from openai import OpenAI

# ==================== 配置区域 ====================
ITERATIONS           = 5
TIMEOUT              = 60   # 秒
SLEEP_BETWEEN_ROUNDS = 0    # 轮次间等待秒数，0 = 不等待

PROMPTS = [
    "讲一个关于程序员的简短冷笑话。",
    "用两句话通俗地解释什么是量子纠缠。",
    "Python 列表推导式和 map() 的核心区别是什么？",
    "给我三个提高工作专注力的具体建议。",
    "一句话总结：什么是梯度下降？",
]

# reasoning_split: MiniMax 专有参数，True 时把思维链分离到 reasoning_details 字段
# thinking_in_content: 模型将 <think>...</think> 嵌入 content，需解析
PROVIDERS: list[dict] = [
    # ---------- Zhipu GLM ----------
    {
        "label":             "GLM",
        "base_url":          "https://open.bigmodel.cn/api/paas/v4/",
        "api_key":           "50a02723cc0f477b9dbf6282a27f33df.QXQcsWr2elbqtChe",
        "reasoning_split":   False,   # GLM 思维链在 model_extra["reasoning_content"]
        "models": [
            "glm-4.5",
            "glm-4.7",
            "glm-5",
        ],
    },
    # ---------- MiniMax ----------
    {
        "label":             "MiniMax",
        "base_url":          "https://api.minimaxi.com/v1",   # 官方文档标准端点
        "api_key":           "sk-cp-xT5_RsYBiPWX15JtupATwVqi2Js8x_rxf9sbwZyrqv46N5sHFn979OcemVrcWxkuC3JrthvFYjKVm1x1aycXhlmr82fGcAvuGoTca88NqEmtjv2CkC4hbdo",
        "reasoning_split":   True,    # extra_body={"reasoning_split": True} → reasoning_details
        "models": [
            "MiniMax-M2.5",
            "MiniMax-M2.5-highspeed",
        ],
    },
]

# ==================== 请求函数 ====================

def extract_thinking(msg, provider: dict) -> str:
    """从 message 对象中提取思维链文本，兼容多种返回格式。"""
    extra = msg.model_extra or {}

    # MiniMax: reasoning_split=True → reasoning_details[0]['text']
    if provider.get("reasoning_split"):
        rd = extra.get("reasoning_details") or []
        if rd and isinstance(rd, list):
            first = rd[0]
            return first.get("text", "") if isinstance(first, dict) else str(first)

    # GLM: reasoning_content 字段
    rc = extra.get("reasoning_content", "")
    if rc:
        return str(rc)

    # 通用：content 中嵌入 <think>...</think>
    content = msg.content or ""
    if "<think>" in content and "</think>" in content:
        start = content.index("<think>") + 7
        end   = content.index("</think>")
        return content[start:end].strip()

    return ""


def strip_think_tags(text: str) -> str:
    """去除 content 中可能存在的 <think>...</think> 块，返回纯回答。"""
    if "<think>" in text and "</think>" in text:
        end = text.index("</think>") + 8
        return text[end:].strip()
    return text


def call_model(provider: dict, model: str, prompt: str) -> dict:
    client = OpenAI(
        api_key=  provider["api_key"],
        base_url= provider["base_url"],
        timeout=  TIMEOUT,
    )

    create_kwargs: dict = {
        "model":      model,
        "max_tokens": 2048,
        "messages":   [{"role": "user", "content": prompt}],
    }
    if provider.get("reasoning_split"):
        create_kwargs["extra_body"] = {"reasoning_split": True}

    try:
        t0   = time.perf_counter()
        resp = client.chat.completions.create(**create_kwargs)
        elapsed = time.perf_counter() - t0

        msg     = resp.choices[0].message
        thinking = extract_thinking(msg, provider)
        text     = strip_think_tags(msg.content or "").strip()
        tokens   = resp.usage.completion_tokens if resp.usage else None

        return {
            "success":        True,
            "elapsed":        elapsed,
            "tokens":         tokens,
            "text":           text,
            "thinking":       thinking,
            "thinking_chars": len(thinking),
        }

    except openai.APITimeoutError:
        return _fail("超时", float(TIMEOUT))
    except openai.RateLimitError as e:
        return _fail(f"限流(429): {e}")
    except openai.APIStatusError as e:
        return _fail(f"HTTP {e.status_code}: {str(e)[:150]}")
    except openai.APIConnectionError as e:
        return _fail(f"连接错误: {e}")


def _fail(msg: str, elapsed: float = 0.0) -> dict:
    return {
        "success": False, "elapsed": elapsed, "tokens": None,
        "text": msg, "thinking": "", "thinking_chars": 0,
    }

# ==================== 统计工具 ====================

def percentile(data: list[float], p: int) -> float:
    if not data:
        return 0.0
    sd = sorted(data)
    k  = (len(sd) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(sd) - 1)
    return sd[lo] + (sd[hi] - sd[lo]) * (k - lo)

def preview(text: str, width: int = 46) -> str:
    oneline = text.replace("\n", " ")
    return oneline[:width] + ("…" if len(oneline) > width else "")

# ==================== 主逻辑 ====================

def run_tests():
    total_models = sum(len(p["models"]) for p in PROVIDERS)
    print("=" * 76)
    print("  多厂商 LLM API 测试  [OpenAI SDK 版]")
    print(f"  厂商数: {len(PROVIDERS)}  |  模型数: {total_models}  |  每模型 {ITERATIONS} 轮")
    print("=" * 76)

    summary: list[dict] = []

    for provider in PROVIDERS:
        label = provider["label"]
        mode  = "reasoning_split" if provider.get("reasoning_split") else "standard"
        print(f"\n{'─' * 22} {label}  [{mode}] {'─' * 22}")

        for model in provider["models"]:
            print(f"\n  [ {model} ]")
            rounds: list[dict] = []

            for i in range(ITERATIONS):
                if i > 0 and SLEEP_BETWEEN_ROUNDS > 0:
                    print(f"    [限流保护] 等待 {SLEEP_BETWEEN_ROUNDS}s ...", end="\r")
                    time.sleep(SLEEP_BETWEEN_ROUNDS)
                    print(" " * 35, end="\r")

                prompt = PROMPTS[i % len(PROMPTS)]
                res    = call_model(provider, model, prompt)
                rounds.append({"round": i + 1, "prompt": prompt, **res})

                tok_str   = f"{res['tokens']}tok" if res["tokens"] is not None else "  -  "
                think_str = f"💭{res['thinking_chars']}ch" if res["thinking_chars"] else "      "
                status    = "OK  " if res["success"] else "FAIL"
                print(f"    轮次 {i+1:02d}  {status}  {res['elapsed']:6.3f}s"
                      f"  {tok_str:>7}  {think_str}  \"{preview(res['text'])}\"")

            times  = [r["elapsed"] for r in rounds if r["success"]]
            tokens = [r["tokens"]  for r in rounds if r["success"] and r["tokens"] is not None]
            tchars = [r["thinking_chars"] for r in rounds if r["success"]]
            ok     = len(times)

            if ok > 0:
                avg        = statistics.mean(times)
                p95        = percentile(times, 95)
                avg_tok    = round(statistics.mean(tokens)) if tokens else None
                avg_tchars = round(statistics.mean(tchars)) if tchars else 0
                summary.append({
                    "label": label, "model": model, "mode": mode,
                    "rate": f"{ok}/{ITERATIONS}",
                    "avg": avg, "min": min(times), "max": max(times), "p95": p95,
                    "avg_tokens": avg_tok, "avg_thinking_chars": avg_tchars,
                    "rounds": rounds,
                })
                think_info = f"  avg_thinking={avg_tchars}ch" if avg_tchars else ""
                tok_info   = f"  avg_tokens={avg_tok}" if avg_tok else ""
                print(f"    --> 成功率 {ok}/{ITERATIONS}  "
                      f"avg={avg:.3f}s  min={min(times):.3f}s  "
                      f"max={max(times):.3f}s  p95={p95:.3f}s{tok_info}{think_info}")
            else:
                summary.append({
                    "label": label, "model": model, "mode": mode,
                    "rate": f"0/{ITERATIONS}",
                    "avg": None, "min": None, "max": None, "p95": None,
                    "avg_tokens": None, "avg_thinking_chars": 0, "rounds": rounds,
                })
                print("    --> 全部失败")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 表1：性能汇总
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n" + "=" * 88)
    print("  【表1】性能汇总（按平均响应时间升序）")
    print("=" * 88)
    hdr = "{:<8} {:<24} {:<16} {:>7} {:>8} {:>8} {:>8} {:>8} {:>10}"
    print(hdr.format("厂商", "模型", "模式", "成功率", "avg(s)", "min(s)", "max(s)", "p95(s)", "avg_tok"))
    print("-" * 88)
    for r in sorted(summary, key=lambda x: (x["avg"] is None, x["avg"] or 9999)):
        avg_tok = str(r["avg_tokens"]) if r["avg_tokens"] is not None else "-"
        if r["avg"] is not None:
            print(hdr.format(
                r["label"], r["model"], r["mode"], r["rate"],
                f"{r['avg']:.3f}", f"{r['min']:.3f}",
                f"{r['max']:.3f}", f"{r['p95']:.3f}", avg_tok,
            ))
        else:
            print(hdr.format(r["label"], r["model"], r["mode"], r["rate"],
                              "-", "-", "-", "-", "-"))

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 表2：完整响应记录（含 thinking）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n" + "=" * 88)
    print("  【表2】完整响应记录（含 Thinking）")
    print("=" * 88)
    for r in summary:
        print(f"\n  ┌─ {r['label']} / {r['model']}  [{r['mode']}]  (成功率 {r['rate']})")
        for rd in r["rounds"]:
            status  = "OK  " if rd["success"] else "FAIL"
            tok_str = f"{rd['tokens']} tok" if rd["tokens"] is not None else "-"
            tc      = rd.get("thinking_chars", 0)
            print(f"  │  轮次 {rd['round']:02d} [{status}] {rd['elapsed']:.3f}s  {tok_str}"
                  + (f"  (thinking {tc} chars)" if tc else ""))
            print(f"  │  Prompt  : {rd['prompt']}")
            if rd["success"]:
                thinking = rd.get("thinking", "")
                if thinking:
                    snippet = thinking[:300].replace("\n", " ")
                    ellip   = "…" if len(thinking) > 300 else ""
                    print(f"  │  Thinking: {snippet}{ellip}")
                for line in rd["text"].splitlines():
                    print(f"  │  Response: {line}")
            else:
                print(f"  │  Error   : {rd['text']}")
            print("  │")
        print(f"  └{'─' * 64}")

    print("\n" + "=" * 88)
    print("测试完成。")


if __name__ == "__main__":
    run_tests()
