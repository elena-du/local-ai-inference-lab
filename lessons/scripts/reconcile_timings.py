"""Lesson 12: reconcile client-observed timing with llama-server's own timing.

Reads a results JSONL written by `python -m local_ai_lab run --runtime llama-cpp`
and prints, per record, what the client measured next to what the server
reported in its `timings` object:

    client TTFT      request sent -> first streamed token   (lab clock)
    server prompt_ms prompt processing (prefill) only       (llama.cpp clock)
    gap              everything else before the first token: HTTP, request
                     parsing, chat templating, tokenization, queueing, sampling

Records without server timings (other runtimes) are skipped.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, help="JSONL written by `local_ai_lab run` or `benchmark`.")
    args = parser.parse_args()

    rows = 0
    for line in args.results.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        server = record.get("server_metrics") or {}
        if "prompt_ms" not in server:
            continue
        timing = record["timing"]
        rows += 1
        ttft_ms = (timing.get("ttft_seconds") or 0) * 1000
        prompt_ms = server["prompt_ms"]
        print(f"Record {rows}: {record['adapter']} / {record['workload']} ({record['cold_or_warm']})")
        print(f"  Prompt tokens   server prompt_n={server.get('prompt_n')}  cached cache_n={server.get('cache_n', 'n/a')}  client={timing.get('prompt_tokens')}")
        print(f"  Prefill         server prompt_ms   = {prompt_ms:9.1f} ms  ({server.get('prompt_per_second', 0):.1f} tokens/s)")
        print(f"  First token     client TTFT        = {ttft_ms:9.1f} ms")
        print(f"  Gap             client - server    = {ttft_ms - prompt_ms:9.1f} ms  (outside prefill)")
        print(f"  Decode          server             = {server.get('predicted_n')} tokens in {server.get('predicted_ms', 0):.1f} ms"
              f"  ({server.get('predicted_per_second', 0):.1f} tokens/s)")
        print(f"                  client             = {timing.get('output_tokens')} tokens,"
              f" {timing.get('decode_tokens_per_second') or 0:.1f} tokens/s")
        print(f"  End-to-end      client             = {(timing.get('end_to_end_seconds') or 0) * 1000:9.1f} ms\n")
    if not rows:
        print("No records with llama-server timings found. Run the llama-cpp adapter first.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
