"""Lesson 09: measure prefill and decode separately on a real local LLM.

Sends the same question with progressively longer prompts. Only the prompt
length changes, so:

    TTFT (time to first token)  grows with prompt length -> prefill cost
    decode rate (after token 1) falls more gently         -> each new token
                                                             reads a longer KV cache

Run from .venv-foundry. Uses a Foundry Local catalog model; the first run
downloads the selected variant (about 0.7-0.8 GB for qwen2.5-0.5b).
"""

from __future__ import annotations

import argparse
import statistics
import time

from foundry_local_sdk import Configuration, FoundryLocalManager

FACT = "Execution providers connect runtimes to hardware. "
QUESTION = "Using only the facts above, what connects runtimes to hardware? Answer in one sentence."


def stream_once(client, prompt: str) -> tuple[float, float | None, int, dict]:
    """Return TTFT, decode chunks/sec, chunk count, and any usage the server reported."""
    started = time.perf_counter()
    first = None
    chunks = 0
    usage = {}
    for chunk in client.complete_streaming_chat([{"role": "user", "content": prompt}]):
        if getattr(chunk, "usage", None):
            usage = chunk.usage.model_dump() if hasattr(chunk.usage, "model_dump") else dict(chunk.usage)
        text = chunk.choices[0].delta.content if chunk.choices else None
        if text:
            first = first or time.perf_counter()
            chunks += 1
    finished = time.perf_counter()
    ttft = (first or finished) - started
    rate = (chunks - 1) / (finished - first) if first and chunks > 1 else None
    return ttft, rate, chunks, usage


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--alias", default="qwen2.5-0.5b")
    parser.add_argument("--device", choices=["CPU", "GPU", "NPU"], default="CPU")
    parser.add_argument("--repeats", type=int, nargs="+", default=[1, 50, 200, 800], help="How many times FACT is repeated.")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--data-dir", help="App data, logs, and model cache folder. Default: %%USERPROFILE%%\\.local_ai_lab")
    args = parser.parse_args()

    FoundryLocalManager.initialize(Configuration(app_name="local_ai_lab", app_data_dir=args.data_dir))
    manager = FoundryLocalManager.instance
    manager.download_and_register_eps()
    model = manager.catalog.get_model(args.alias)
    variant = next((v for v in model.variants if v.info.runtime and v.info.runtime.device_type == args.device), None)
    if variant is None:
        print(f"No {args.device} variant of {args.alias} on this machine.")
        return 1
    model.select_variant(variant)
    model.download()
    model.load()
    client = model.get_chat_client()
    client.settings.max_tokens = args.max_tokens
    client.settings.temperature = 0.0

    print(f"Model   : {model.id}")
    print(f"Samples : {args.samples} per prompt (plus 1 discarded warm-up)\n")
    stream_once(client, FACT + QUESTION)

    print(f"{'Prompt words':>12} {'Prompt tokens':>13} {'TTFT median':>12} {'Decode chunks/s':>16}")
    for repeat in args.repeats:
        prompt = FACT * repeat + QUESTION
        ttfts, rates, tokens = [], [], None
        for _ in range(args.samples):
            ttft, rate, _, usage = stream_once(client, prompt)
            ttfts.append(ttft)
            if rate:
                rates.append(rate)
            tokens = usage.get("prompt_tokens", tokens)
        rate_text = f"{statistics.median(rates):.1f}" if rates else "n/a"
        print(f"{len(prompt.split()):>12} {tokens or 'n/a':>13} {statistics.median(ttfts):>11.3f}s {rate_text:>16}")
    model.unload()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
