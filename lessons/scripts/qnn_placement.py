"""Lesson 06: run the same bundled onnxruntime sample models through the real
QNN Execution Provider (Qualcomm Hexagon NPU / Adreno GPU), instead of
DirectML.

Requires a Windows ARM64 Snapdragon device and the `onnxruntime-qnn` package
installed in its own environment (see `.venv-qnn` in the README). QNN ships as
a *plugin* execution provider: it is not statically linked into `onnxruntime`,
so it must be explicitly registered before `InferenceSession` can see it, and
it is targeted through a discovered `OrtEpDevice`, not a provider name string.

Uses the same sample models as ep_placement.py, so no download is needed.
There is no input dataset: make_feed() generates synthetic tensors in memory.
"""

from __future__ import annotations

import argparse

import numpy as np
import onnxruntime as ort
from onnxruntime.datasets import get_example

try:
    import onnxruntime_qnn as qnn
except ImportError:
    raise SystemExit(
        "onnxruntime_qnn is not installed in this interpreter. Run this script "
        "from .venv-qnn (Windows ARM64), not .venv or .venv-winml."
    )

MODELS = ["sigmoid", "mul_1", "logreg_iris"]
BACKEND_TYPES = ["htp", "cpu", "gpu"]


def make_feed(session: ort.InferenceSession) -> dict[str, np.ndarray]:
    """Map model input names to reproducible synthetic float32 tensors."""
    feed = {}
    for item in session.get_inputs():
        shape = [dim if isinstance(dim, int) and dim > 0 else 1 for dim in item.shape]
        feed[item.name] = np.random.default_rng(0).random(shape, dtype=np.float32)
    return feed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="sigmoid")
    parser.add_argument(
        "--backend-type",
        choices=BACKEND_TYPES,
        default="htp",
        help="QNN backend to target. 'htp' is the Hexagon NPU. Default: htp.",
    )
    parser.add_argument(
        "--disable-cpu-fallback",
        action="store_true",
        help="Set session.disable_cpu_ep_fallback=1. Session creation then fails "
        "instead of silently placing unsupported nodes on the CPU EP.",
    )
    args = parser.parse_args()

    # QNN's native logging is independent of Python logging and defaults to
    # noisy; this keeps the lesson's output readable without hiding failures.
    ort.set_default_logger_severity(3)

    # Register the plugin EP library bundled with onnxruntime-qnn, then
    # discover the actual hardware devices it reports. This step alone is
    # evidence rule #2 in action: a discovered NPU device is OS/driver
    # evidence that it exists, not proof that any model will use it.
    ort.register_execution_provider_library(qnn.get_ep_name(), qnn.get_library_path())
    devices = ort.get_ep_devices()
    print("Discovered OrtEpDevices:")
    for device in devices:
        print(f"  {device.ep_name:<22} vendor={device.ep_vendor or '?':<10} type={device.device.type}")

    target_type = {"htp": "NPU", "cpu": "CPU", "gpu": "GPU"}[args.backend_type]
    matches = [
        d for d in devices if d.ep_name == "QNNExecutionProvider" and str(d.device.type).endswith(target_type)
    ]
    if not matches:
        print(f"\nNo QNN device of type {target_type} was discovered on this machine.")
        return 1

    print(f"\nModel                : {args.model}.onnx")
    print(f"Requested backend    : {args.backend_type} ({target_type})")
    print(f"CPU fallback disabled: {args.disable_cpu_fallback}")

    options = ort.SessionOptions()
    options.add_provider_for_devices(matches, {"backend_type": args.backend_type})
    if args.disable_cpu_fallback:
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")

    try:
        session = ort.InferenceSession(get_example(f"{args.model}.onnx"), sess_options=options)
    except Exception as error:  # ORT raises several pybind exception types.
        print(f"\nSESSION CREATION FAILED: {error}")
        if args.disable_cpu_fallback:
            print(
                "With CPU fallback disabled, this failure means at least one "
                "node could not be claimed by the requested QNN backend."
            )
        return 1

    print(f"Session providers    : {session.get_providers()}")
    if args.disable_cpu_fallback:
        print(
            "Session creation succeeded with CPU fallback disabled: every "
            "node in this graph was genuinely claimed by the QNN backend "
            "above. That is the same disable-fallback proof used for "
            "DirectML in Step 5, applied to the real QNN plugin EP."
        )

    output = session.run(None, make_feed(session))[0]
    print(f"Output sample        : {output.flatten()[:3]}")
    if args.model == "sigmoid" and args.backend_type == "htp":
        print(
            "Compare this against the CPU-only run in Step 1/Step 2 "
            "(expected ~0.7006981 for the first value). A numeric difference, "
            "not just a different provider list, is further evidence that "
            "different hardware math actually executed: HTP uses "
            "reduced-precision arithmetic even for a float32 graph."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
