"""Lesson 06: see why a KV cache exists, using one toy attention layer.

No model download. NumPy only. The "model" is random weights, so the outputs
are meaningless; the point is the amount of work in each phase.

For every new token, attention needs a Key and Value vector for *every*
earlier token. Two ways to get them:

    no cache   recompute K and V for the whole sequence at every step
    KV cache   compute K and V once per token, store them, reuse them

The script times prefill (whole prompt at once) and decode (one token at a
time) with and without a cache, then prints the cache's memory cost.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

D_MODEL = 512


def attend(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    scores = q @ k.T / np.sqrt(q.shape[-1])
    scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return (scores / scores.sum(axis=-1, keepdims=True)) @ v


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompt-tokens", type=int, default=1024)
    parser.add_argument("--new-tokens", type=int, default=64)
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    wq, wk, wv = (rng.standard_normal((D_MODEL, D_MODEL), dtype=np.float32) / np.sqrt(D_MODEL) for _ in range(3))
    prompt = rng.standard_normal((args.prompt_tokens, D_MODEL), dtype=np.float32)
    # Warm up the math library so first-call setup is not timed as prefill.
    attend(prompt @ wq, prompt @ wk, prompt @ wv)

    # PREFILL: every prompt token in one batch of large matrix multiplications.
    # Like real runtimes, the cache is preallocated for the whole conversation.
    total = args.prompt_tokens + args.new_tokens
    k_cache = np.empty((total, D_MODEL), dtype=np.float32)
    v_cache = np.empty((total, D_MODEL), dtype=np.float32)
    n = args.prompt_tokens
    started = time.perf_counter()
    k_cache[:n], v_cache[:n] = prompt @ wk, prompt @ wv
    x = attend(prompt[-1:] @ wq, k_cache[:n], v_cache[:n])
    prefill = time.perf_counter() - started

    # DECODE WITH CACHE: per token, project only the new token and store it.
    started = time.perf_counter()
    for _ in range(args.new_tokens):
        k_cache[n], v_cache[n] = x @ wk, x @ wv
        n += 1
        x = attend(x @ wq, k_cache[:n], v_cache[:n])
    cached = time.perf_counter() - started

    # DECODE WITHOUT CACHE: per token, re-project the entire sequence so far.
    sequence = prompt.copy()
    x = attend(prompt[-1:] @ wq, prompt @ wk, prompt @ wv)
    started = time.perf_counter()
    for _ in range(args.new_tokens):
        sequence = np.vstack([sequence, x])
        x = attend(x @ wq, sequence @ wk, sequence @ wv)
    uncached = time.perf_counter() - started

    per_token_cached = cached / args.new_tokens
    per_token_uncached = uncached / args.new_tokens
    print(f"Prompt tokens            : {args.prompt_tokens}")
    print(f"New tokens               : {args.new_tokens}")
    print(f"d_model (toy, 1 layer)   : {D_MODEL}\n")
    print(f"Prefill, whole prompt    : {prefill * 1000:8.2f} ms  ({args.prompt_tokens / prefill:,.0f} prompt tokens/s)")
    print(f"Decode WITH KV cache     : {per_token_cached * 1000:8.3f} ms/token  ({1 / per_token_cached:,.0f} tokens/s)")
    print(f"Decode WITHOUT KV cache  : {per_token_uncached * 1000:8.3f} ms/token  ({1 / per_token_uncached:,.0f} tokens/s)")
    print(f"Cache speed-up           : {per_token_uncached / per_token_cached:8.1f}x")
    print(f"\nKV cache memory (this toy): {k_cache.nbytes + v_cache.nbytes:,} bytes for {total} tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
