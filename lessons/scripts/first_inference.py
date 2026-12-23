"""Lesson 01: your first local inference - bring your own model, run it with ONNX Runtime GenAI.

Loads an ONNX language-model folder from disk and answers one question. No
cloud, no catalog, no server: just a model folder and a runtime.

The folder comes from Setup (00_setup.md). Pass another ONNX GenAI model folder
with --model to use your own.

Run from .venv:
    python .\\lessons\\scripts\\first_inference.py
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import onnxruntime_genai as og

DEFAULT = Path.home() / ".local_ai_lab/cache/models/Microsoft/qwen2.5-0.5b-instruct-generic-cpu-4/v4"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=DEFAULT, help="Folder containing genai_config.json.")
    parser.add_argument("--question", default="In one sentence: what is inference in machine learning?")
    args = parser.parse_args()
    if not (args.model / "genai_config.json").exists():
        print(f"No model at {args.model}. Complete the model step in 00_setup.md first.")
        return 1

    # 1. Load the model files (the runtime reads weights and builds its sessions).
    started = time.perf_counter()
    model = og.Model(str(args.model))
    tokenizer = og.Tokenizer(model)
    print(f"Loaded model in {time.perf_counter() - started:.1f}s from {args.model}")

    # 2. Turn the question into tokens, using the model's own chat format.
    messages = json.dumps([{"role": "user", "content": args.question}])
    tokens = tokenizer.encode(tokenizer.apply_chat_template(messages, add_generation_prompt=True))

    # 3. Generate one token at a time until the model says it is done.
    params = og.GeneratorParams(model)
    params.set_search_options(max_length=len(tokens) + 64, do_sample=False)
    generator = og.Generator(model, params)
    generator.append_tokens(tokens)
    stream = tokenizer.create_stream()
    print(f"\nQ: {args.question}\nA: ", end="", flush=True)
    started = time.perf_counter()
    count = 0
    while not generator.is_done():
        generator.generate_next_token()
        print(stream.decode(generator.get_next_tokens()[0]), end="", flush=True)
        count += 1
    print(f"\n\n{count} tokens in {time.perf_counter() - started:.2f}s, all on this PC.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
