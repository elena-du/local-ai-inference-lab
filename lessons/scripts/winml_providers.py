"""Lesson 09: walk the Windows ML execution-provider lifecycle step by step.

    1. Discover  - ask the Windows ML catalog which EPs fit this machine.
    2. Ready     - optionally download/install/prepare EPs (--ensure-ready).
    3. Register  - hand each ready EP library to ONNX Runtime in this process.
    4. Devices   - list the OrtEpDevices ONNX Runtime can now target.
    5. Run       - optionally run a bundled sample model on one device (--run).

Run from .venv-winml. Uses the sample models bundled with onnxruntime, so no
model download is needed. --ensure-ready can need network access the first time
an EP package is acquired.

Step 5 runs in a child process. A native provider crash cannot be caught by
Python, so isolating it lets this script report the crash as a result.
"""

from __future__ import annotations

import argparse
import subprocess
import sys

import numpy as np
import onnxruntime as ort
from onnxruntime.datasets import get_example

try:
    from winui3.microsoft.windows.ai.machinelearning import (
        ExecutionProviderCatalog,
        ExecutionProviderReadyResultState,
        ExecutionProviderReadyState,
    )
    from winui3.microsoft.windows.applicationmodel.dynamicdependency.bootstrap import initialize
except ImportError:
    raise SystemExit("Windows ML projections are not installed. Run this script from .venv-winml.")

MODELS = ["sigmoid", "mul_1", "logreg_iris"]
DEVICE_TYPES = ["CPU", "GPU", "NPU"]


def make_feed(session: ort.InferenceSession) -> dict[str, np.ndarray]:
    """Map model input names to reproducible synthetic float32 tensors."""
    feed = {}
    for item in session.get_inputs():
        shape = [dim if isinstance(dim, int) and dim > 0 else 1 for dim in item.shape]
        feed[item.name] = np.random.default_rng(0).random(shape, dtype=np.float32)
    return feed


def prepare(ensure_ready: bool, verbose: bool) -> None:
    """Discover, optionally ready, and register Windows ML EPs in this process."""
    say = print if verbose else (lambda *_: None)
    providers = list(ExecutionProviderCatalog.get_default().find_all_providers())

    say("\n1. DISCOVER - Windows ML catalog for this machine:")
    if not providers:
        say("   (no additional EPs offered for this hardware)")
    for provider in providers:
        say(f"   {provider.name:<26} state={ExecutionProviderReadyState(provider.ready_state).name}")

    if ensure_ready:
        say("\n2. READY - ensure_ready_async():")
        for provider in providers:
            result = provider.ensure_ready_async().get()
            state = ExecutionProviderReadyResultState(result.status).name
            detail = "" if result.status == ExecutionProviderReadyResultState.SUCCESS else f" ({result.diagnostic_text})"
            say(f"   {provider.name:<26} {state}{detail}")
    else:
        say("\n2. READY - skipped (add --ensure-ready)")

    say("\n3. REGISTER - ort.register_execution_provider_library():")
    for provider in providers:
        if provider.ready_state != ExecutionProviderReadyState.READY:
            say(f"   {provider.name:<26} skipped: {ExecutionProviderReadyState(provider.ready_state).name}")
            continue
        ort.register_execution_provider_library(provider.name, provider.library_path)
        say(f"   {provider.name:<26} registered")


def run_child(args: argparse.Namespace) -> int:
    devices = [d for d in ort.get_ep_devices() if str(d.device.type).endswith(args.run)]
    if not devices:
        print(f"   No registered device of type {args.run}.")
        return 1
    target = devices[0]
    print(f"   Target device     : {target.ep_name} ({args.run})")
    options = ort.SessionOptions()
    options.add_provider_for_devices([target], {})
    if args.disable_cpu_fallback:
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    try:
        session = ort.InferenceSession(get_example(f"{args.model}.onnx"), sess_options=options)
    except Exception as error:  # ORT raises several pybind exception types.
        print(f"   SESSION CREATION FAILED: {error}")
        return 1
    output = session.run(None, make_feed(session))[0]
    print(f"   Session providers : {session.get_providers()}")
    print(f"   Output sample     : {np.asarray(output).flatten()[:3]}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ensure-ready", action="store_true", help="Prepare EPs that are not ready in this process.")
    parser.add_argument("--run", choices=DEVICE_TYPES, help="Run a sample model on the first device of this type.")
    parser.add_argument("--model", choices=MODELS, default="sigmoid")
    parser.add_argument("--disable-cpu-fallback", action="store_true", help="Set session.disable_cpu_ep_fallback=1.")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    ort.set_default_logger_severity(3)

    # The Windows App SDK runtime must be loaded before any Windows ML call.
    with initialize():
        if args.child:
            prepare(args.ensure_ready, verbose=False)
            return run_child(args)

        print(f"ONNX Runtime version : {ort.__version__}")
        print(f"Built-in EPs         : {ort.get_available_providers()}")
        prepare(args.ensure_ready, verbose=True)
        print("\n4. DEVICES - ort.get_ep_devices():")
        for device in ort.get_ep_devices():
            kind = str(device.device.type).split(".")[-1]
            print(f"   {device.ep_name:<26} vendor={device.ep_vendor or '?':<10} type={kind}")

    if not args.run:
        print("\n5. RUN - skipped (add --run CPU|GPU|NPU)")
        return 0

    print(f"\n5. RUN - {args.model}.onnx in a child process")
    sys.stdout.flush()
    child = subprocess.run([sys.executable, __file__, "--child", *sys.argv[1:]], check=False)
    if child.returncode < 0 or child.returncode > 255:
        print(f"   PROCESS CRASHED: exit code 0x{child.returncode & 0xFFFFFFFF:08X}")
        print("   The provider failed natively during session creation or execution.")
        print("   Record the ORT and EP package versions before drawing conclusions.")
    return child.returncode


if __name__ == "__main__":
    raise SystemExit(main())
