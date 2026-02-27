"""
多厂商 LLM 测试 —— Anthropic SDK 协议版（支持 Extended Thinking）
使用 anthropic Python 库，通过厂商提供的 Anthropic 兼容 base_url 调用。

依赖: pip install anthropic
"""

import time
import statistics
import anthropic

# ==================== 配置区域 ====================
ITERATIONS           = 5
TIMEOUT              = 120  # thinking 模式耗时更长，适当调大
SLEEP_BETWEEN_ROUNDS = 3    # 轮次间等待秒数，0 = 不等待

PROMPTS = [
    "讲一个关于程序员的简短冷笑话。",
    "用两句话通俗地解释什么是量子纠缠。",
    "Python 列表推导式和 map() 的核心区别是什么？",
    "给我三个提高工作专注力的具体建议。",
    "一句话总结：什么是梯度下降？",
]

PROVIDERS: list[dict] = [
    # ---------- Zhipu GLM（Anthropic 兼容入口，开启 thinking）----------
    {
        "label":          "GLM",
        "base_url":       "https://open.bigmodel.cn/api/anthropic",
        "api_key":        "50a02723cc0f477b9dbf6282a27f33df.QXQcsWr2elbqtChe",
        # thinking=True  → 开启 Extended Thinking
        # thinking=False → 关闭（普通模式，与之前一致）
        "thinking":        False,
        "thinking_budget": 5000,   # 分配给思考过程的最大 token 数
        "max_tokens":      8000,   # 必须 > thinking_budget
        "models": [
            "glm-4.5",
            "glm-4.7",
            "glm-5",
        ],
    },
    # ---------- MiniMax（Anthropic 兼容入口）----------
    {
        "label":          "MiniMax",
        "base_url":       "https://api.minimaxi.com/anthropic",
        "api_key":        "sk-cp-xT5_RsYBiPWX15JtupATwVqi2Js8x_rxf9sbwZyrqv46N5sHFn979OcemVrcWxkuC3JrthvFYjKVm1x1aycXhlmr82fGcAvuGoTca88NqEmtjv2CkC4hbdo",
        "thinking":        False,
        "thinking_budget": 5000,
        "max_tokens":      8000,
        "models": [
            "MiniMax-M2.5",
            "MiniMax-M2.5-highspeed",
        ],
    },
    {
        "label":          "MiniMax-International",
        "base_url":       "https://api.minimax.io/anthropic",
        "api_key":        "sk-api-GrkEJX-XzXRtUaVWpKI3Y0jDBlc64IYYpN53mYQTv0EZxR9_RcCyf_pdyzEYOlzGE3cInSrKAokCB7Pnb4lhBeh41UnOwIJEkEAIsTAK4VOltg3yrqtrRi0",
        "thinking":        False,
        "thinking_budget": 5000,
        "max_tokens":      8000,
        "models": [
            "MiniMax-M2.5",
            "MiniMax-M2.5-highspeed",
        ],
    },
    # ---------- Anthropic 官方（原生 thinking，需要 claude-3-7 或以上）----------
    # {
    #     "label":          "Claude",
    #     "base_url":       "https://api.anthropic.com",
    #     "api_key":        "sk-ant-YOUR_KEY",
    #     "thinking":        True,
    #     "thinking_budget": 5000,
    #     "max_tokens":      8000,
    #     "models":  ["claude-3-7-sonnet-20250219"],
    # },
]

# ==================== 请求函数 ====================

def call_model(provider: dict, model: str, prompt: str) -> dict:
    client = anthropic.Anthropic(
        api_key=  provider["api_key"],
        base_url= provider["base_url"],
        timeout=  anthropic.Timeout(TIMEOUT),
    )

    use_thinking    = provider.get("thinking", False)
    thinking_budget = provider.get("thinking_budget", 5000)
    max_tokens      = provider.get("max_tokens", 2048)

    create_kwargs: dict = {
        "model":    model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if use_thinking:
        create_kwargs["thinking"] = {
            "type":          "enabled",
            "budget_tokens": thinking_budget,
        }

    try:
        t0  = time.perf_counter()
        msg = client.messages.create(**create_kwargs)
        elapsed = time.perf_counter() - t0

        # 分离 thinking 块和 text 块
        thinking_text = ""
        answer_text   = ""
        for block in msg.content:
            if block.type == "thinking":
                thinking_text = block.thinking  # 思维链原文
            elif block.type == "text":
                answer_text = block.text.strip()

        total_tokens    = msg.usage.output_tokens
        thinking_tokens = getattr(msg.usage, "cache_creation_input_tokens", None)
        # Anthropic SDK 在 usage 里暴露 thinking tokens（字段名因版本而异）
        # 通用方式：直接对比 total_output 与 answer 长度作为参考

        return {
            "success":        True,
            "elapsed":        elapsed,
            "tokens":         total_tokens,
            "thinking_chars": len(thinking_text),
            "thinking":       thinking_text,
            "text":           answer_text,
            "stop_reason":    msg.stop_reason,
        }

    except anthropic.APITimeoutError:
        return _fail("超时", TIMEOUT)
    except anthropic.RateLimitError as e:
        return _fail(f"限流(429): {e}")
    except anthropic.APIStatusError as e:
        return _fail(f"HTTP {e.status_code}: {str(e)[:150]}")
    except anthropic.APIConnectionError as e:
        return _fail(f"连接错误: {e}")


def _fail(msg: str, elapsed: float = 0.0) -> dict:
    return {
        "success": False, "elapsed": elapsed, "tokens": None,
        "thinking_chars": 0, "thinking": "", "text": msg, "stop_reason": None,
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
    print("  多厂商 LLM API 测试  [Anthropic SDK + Extended Thinking]")
    print(f"  厂商数: {len(PROVIDERS)}  |  模型数: {total_models}  |  每模型 {ITERATIONS} 轮")
    print("=" * 76)

    summary: list[dict] = []

    for provider in PROVIDERS:
        label        = provider["label"]
        use_thinking = provider.get("thinking", False)
        budget       = provider.get("thinking_budget", 0)
        mode_tag     = f"thinking budget={budget}" if use_thinking else "thinking=off"
        print(f"\n{'─' * 20} {label}  [{mode_tag}] {'─' * 20}")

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
            t_chars= [r["thinking_chars"] for r in rounds if r["success"]]
            ok     = len(times)

            if ok > 0:
                avg        = statistics.mean(times)
                p95        = percentile(times, 95)
                avg_tok    = round(statistics.mean(tokens)) if tokens else None
                avg_tchars = round(statistics.mean(t_chars)) if t_chars else 0
                summary.append({
                    "label": label, "model": model, "mode": mode_tag,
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
                    "label": label, "model": model, "mode": mode_tag,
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
    hdr = "{:<8} {:<24} {:<22} {:>7} {:>8} {:>8} {:>8} {:>8} {:>10}"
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
    # 表2：完整响应记录（含思维链）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n" + "=" * 88)
    print("  【表2】完整响应记录（含 Thinking 原文）")
    print("=" * 88)
    for r in summary:
        print(f"\n  ┌─ {r['label']} / {r['model']}  [{r['mode']}]  (成功率 {r['rate']})")
        for rd in r["rounds"]:
            status  = "OK  " if rd["success"] else "FAIL"
            tok_str = f"{rd['tokens']} tok" if rd["tokens"] is not None else "-"
            think_c = rd.get("thinking_chars", 0)
            print(f"  │  轮次 {rd['round']:02d} [{status}] {rd['elapsed']:.3f}s  {tok_str}"
                  + (f"  (thinking {think_c} chars)" if think_c else ""))
            print(f"  │  Prompt  : {rd['prompt']}")
            if rd["success"]:
                # 思维链（前 300 字符预览）
                thinking = rd.get("thinking", "")
                if thinking:
                    snippet = thinking[:300].replace("\n", " ")
                    ellip   = "…" if len(thinking) > 300 else ""
                    print(f"  │  Thinking: {snippet}{ellip}")
                # 完整回答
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
