"""Lesson 06: show which execution provider ran each node of a small ONNX model.

Uses the sample models bundled with the onnxruntime package, so no download is needed.
There is no input dataset: make_feed() generates synthetic tensors in memory.
This demonstrates execution placement, not accuracy on real-world data.

The default model has one elementwise operation:
    x (float32, [3, 4, 5]) -> Sigmoid -> y (float32, [3, 4, 5])
Sigmoid computes y = 1 / (1 + exp(-x)) for each of the 60 input numbers.
For example, x = 0.8506242 gives y approximately 0.7006981. There are no
learned weights in this model; it is an operator example, not a trained network.

An .onnx file is a binary Protocol Buffers model, not a text file or dataset.
Opening it as text shows a mixture of readable names and control characters.
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import tempfile
import warnings

import numpy as np
import onnxruntime as ort
from onnxruntime.datasets import get_example

MODELS = ["sigmoid", "mul_1", "logreg_iris"]


def make_feed(session: ort.InferenceSession) -> dict[str, np.ndarray]:
    """Map model input names to reproducible synthetic float32 tensors."""
    feed = {}
    for item in session.get_inputs():
        # Use the model's declared dimensions; choose 1 for dynamic/unknown ones.
        shape = [dim if isinstance(dim, int) and dim > 0 else 1 for dim in item.shape]
        # These samples take float32 inputs. Seed 0 repeats values in [0, 1)
        # on each call; the default model receives 60 numbers under input name "x".
        feed[item.name] = np.random.default_rng(0).random(shape, dtype=np.float32)
    return feed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="sigmoid")
    parser.add_argument(
        "--provider",
        action="append",
        dest="providers",
        help="Execution provider in priority order. Repeat to request several. Default: CPUExecutionProvider.",
    )
    parser.add_argument(
        "--disable-cpu-fallback",
        action="store_true",
        help="Set session.disable_cpu_ep_fallback=1.",
    )
    args = parser.parse_args()
    providers = args.providers or ["CPUExecutionProvider"]

    print(f"ONNX Runtime version : {ort.__version__}")
    print(f"Available providers  : {ort.get_available_providers()}")
    print(f"Model                : {args.model}.onnx")
    print(f"Requested providers  : {providers}")
    print(f"CPU fallback disabled: {args.disable_cpu_fallback}")

    options = ort.SessionOptions()
    options.enable_profiling = True
    options.profile_file_prefix = os.path.join(tempfile.gettempdir(), "lesson05_ep_placement")
    if args.disable_cpu_fallback:
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")

    failure = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            # Despite its module name, datasets.get_example() locates a bundled
            # model in site-packages/onnxruntime/datasets, not an input dataset.
            session = ort.InferenceSession(get_example(f"{args.model}.onnx"), sess_options=options, providers=providers)
        except Exception as error:  # ORT raises several pybind exception types.
            failure = str(error)
    if failure is not None:
        print(f"\nSESSION CREATION FAILED: {failure}")
        # The partially created session writes a profile file when it is destroyed.
        gc.collect()
        for leftover in glob.glob(f"{options.profile_file_prefix}_*.json"):
            os.remove(leftover)
        return 1
    for warning in caught:
        print(f"WARNING              : {warning.message}")

    print(f"Session providers    : {session.get_providers()}")
    # None requests all outputs. Values are discarded because this experiment
    # measures placement; make_feed() supplies inputs without reading data files.
    session.run(None, make_feed(session))
    profile_path = session.end_profiling()
    with open(profile_path, encoding="utf-8") as handle:
        events = json.load(handle)
    os.remove(profile_path)

    placements = {}
    for event in events:
        if event.get("cat") == "Node" and event["name"].endswith("_kernel_time"):
            # "Sigmoid_0" is a runtime profile node label, not an input name.
            # "_0" distinguishes the label; "Sigmoid" in op_name is the operation.
            # Compiling EPs can instead report a fused node covering a subgraph.
            node = event["name"].removesuffix("_kernel_time")
            placements[node] = (event["args"].get("op_name", "?"), event["args"].get("provider", "?"))

    print("\nNode placement from the profile:")
    print(f"  {'Node':<28} {'Operator':<20} Provider")
    for node, (op_name, provider) in placements.items():
        print(f"  {node:<28} {op_name:<20} {provider}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
