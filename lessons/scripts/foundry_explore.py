"""Lesson 08: explore what Foundry Local decides for you, one layer at a time.

    1. Start    - initialize Foundry Local Core in this Python process.
    2. EPs      - list the execution providers Core can discover and register.
    3. Catalog  - list model aliases (requires network the first time).
    4. Variants - show every variant behind one alias: device, EP, size, cached.
    5. Run      - download if needed, load, stream one answer, measure TTFT.
    6. Serve    - expose the loaded model through an OpenAI-compatible endpoint.

Run from .venv-foundry. Downloads happen only with --run and only for the
selected variant.
"""

from __future__ import annotations

import argparse
import time

from foundry_local_sdk import Configuration, FoundryLocalManager, __version__
from foundry_local_sdk.exception import FoundryLocalException

PROMPT = "Explain the difference between an API and a runtime in two sentences."


def show_variants(model) -> None:
    print(f"   {'Variant ID':<46} {'Device':<6} {'Execution provider':<28} {'Size MB':>8}  Cached")
    for variant in model.variants:
        info = variant.info
        device = info.runtime.device_type if info.runtime else "?"
        provider = info.runtime.execution_provider if info.runtime else "?"
        marker = "  <- selected" if variant.id == model.id else ""
        print(f"   {variant.id:<46} {device:<6} {provider:<28} {info.file_size_mb or 0:>8}  {info.cached}{marker}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--register-eps", action="store_true", help="Download and register discoverable EPs.")
    parser.add_argument("--alias", help="Catalog alias to inspect, for example qwen2.5-0.5b.")
    parser.add_argument("--device", choices=["CPU", "GPU", "NPU"], help="Select the variant for this device.")
    parser.add_argument("--run", action="store_true", help="Download, load, and stream one answer.")
    parser.add_argument("--download", action="store_true", help="Only download the selected variant and print its folder.")
    parser.add_argument("--serve", action="store_true", help="After --run, keep an OpenAI-compatible endpoint open.")
    parser.add_argument("--data-dir", help="App data, logs, and model cache folder. Default: %%USERPROFILE%%\\.local_ai_lab")
    args = parser.parse_args()

    print(f"1. START - foundry-local-sdk {__version__}")
    FoundryLocalManager.initialize(Configuration(app_name="local_ai_lab", app_data_dir=args.data_dir))
    manager = FoundryLocalManager.instance
    print(f"   Catalog name: {manager.catalog.name}")

    print("\n2. EPs - manager.discover_eps():")
    for ep in manager.discover_eps():
        print(f"   {ep.name:<32} registered={ep.is_registered}")
    if args.register_eps:
        result = manager.download_and_register_eps()
        print(f"   download_and_register_eps: {result.status}; registered={result.registered_eps}; failed={result.failed_eps}")

    print("\n3. CATALOG - manager.catalog.list_models():")
    try:
        models = manager.catalog.list_models()
    except FoundryLocalException as error:
        print(f"   CATALOG UNAVAILABLE: {error}")
        cached = manager.catalog.get_cached_models()
        print(f"   Cached models usable offline: {[m.id for m in cached] or 'none'}")
        return 1
    for model in models:
        print(f"   {model.alias:<28} {len(model.variants)} variant(s)")

    if not args.alias:
        print("\n4. VARIANTS - skipped (add --alias <alias>)")
        return 0
    model = manager.catalog.get_model(args.alias)
    if model is None:
        print(f"\n4. VARIANTS - alias '{args.alias}' is not in the catalog")
        return 1
    print(f"\n4. VARIANTS - default choice for '{args.alias}':")
    show_variants(model)
    if args.device:
        choice = next((v for v in model.variants if v.info.runtime and v.info.runtime.device_type == args.device), None)
        if choice is None:
            print(f"   No {args.device} variant exists for this alias on this machine.")
            return 1
        model.select_variant(choice)
        print(f"   Selected by you: {model.id}")

    if args.download and not args.run:
        print(f"\n5. DOWNLOAD - {model.id}")
        model.download(lambda percent: print(f"\r   download {percent:5.1f}%", end="", flush=True))
        print(f"\n   Model folder: {model.get_path()}")
        return 0

    if not args.run:
        print("\n5. RUN - skipped (add --run)")
        return 0

    print(f"\n5. RUN - {model.id}")
    started = time.perf_counter()
    model.download(lambda percent: print(f"\r   download {percent:5.1f}%", end="", flush=True))
    print(f"\n   Download/cache check : {time.perf_counter() - started:.1f}s  path={model.get_path()}")
    started = time.perf_counter()
    model.load()
    print(f"   Load                 : {time.perf_counter() - started:.1f}s")

    client = model.get_chat_client()
    client.settings.max_tokens = 96
    client.settings.temperature = 0.0
    started = time.perf_counter()
    first = None
    chunks = 0
    print("   Answer               : ", end="")
    for chunk in client.complete_streaming_chat([{"role": "user", "content": PROMPT}]):
        text = chunk.choices[0].delta.content if chunk.choices else None
        if text:
            first = first or time.perf_counter()
            chunks += 1
            print(text, end="", flush=True)
    finished = time.perf_counter()
    print(f"\n   TTFT                 : {(first or finished) - started:.2f}s")
    if first and chunks > 1:
        print(f"   Streamed chunks/sec  : {(chunks - 1) / (finished - first):.1f}  (chunks are not guaranteed to be tokens)")

    if args.serve:
        manager.start_web_service()
        url = manager.urls[0].rstrip("/")
        print("\n6. SERVE - OpenAI-compatible endpoint is running:")
        print(f'   $env:LOCAL_AI_LAB_FOUNDRY_BASE_URL = "{url}/v1"')
        print("   Press Ctrl+C to stop the service and unload the model.", flush=True)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        manager.stop_web_service()
    model.unload()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
