"""Lesson 10: see what an ONNX Runtime session does before and during run().

Builds a small multilayer perceptron (MLP) in memory - no download, no `onnx`
package - then runs three experiments:

    optimize  run the same model at each graph optimization level and list the
              nodes that actually executed (from the profile)
    threads   time the same model with different intra-op thread counts
    lifecycle time session creation, the first run, and later warm runs

Model, before optimization (3 layers):

    x -> [Transpose(W) -> MatMul -> Add(b) -> Relu] x 3 -> Identity -> y

The Transpose nodes act on constant weights, and MatMul + Add + Relu is a
pattern ORT can fuse, so optimization has visible work to do.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import struct
import tempfile
import time

import numpy as np
import onnxruntime as ort

LEVELS = {
    "disabled": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
    "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
    "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
}


# --- Minimal protobuf writer: just enough of onnx.proto to describe the MLP. ---
def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte, value = value & 0x7F, value >> 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def _field(number: int, payload: bytes | str | int) -> bytes:
    if isinstance(payload, int):
        return _varint(number << 3) + _varint(payload)
    data = payload.encode() if isinstance(payload, str) else payload
    return _varint(number << 3 | 2) + _varint(len(data)) + data


def _tensor(name: str, array: np.ndarray) -> bytes:
    dims = b"".join(_field(1, d) for d in array.shape)
    return dims + _field(2, 1) + _field(8, name) + _field(9, array.astype(np.float32).tobytes())


def _value_info(name: str, dims: list[int | str]) -> bytes:
    shape = b"".join(_field(1, _field(2, d) if isinstance(d, str) else _field(1, d)) for d in dims)
    return _field(1, name) + _field(2, _field(1, _field(1, 1) + _field(2, shape)))


def _node(op: str, inputs: list[str], outputs: list[str], name: str) -> bytes:
    return b"".join(_field(1, i) for i in inputs) + b"".join(_field(2, o) for o in outputs) + _field(3, name) + _field(4, op)


def build_mlp(width: int, layers: int) -> bytes:
    rng = np.random.default_rng(0)
    nodes, inits, current = [], [], "x"
    for i in range(layers):
        inits.append(_tensor(f"Wt{i}", rng.standard_normal((width, width)) / np.sqrt(width)))
        inits.append(_tensor(f"b{i}", rng.standard_normal(width) * 0.01))
        nodes.append(_node("Transpose", [f"Wt{i}"], [f"W{i}"], f"Transpose_{i}"))
        nodes.append(_node("MatMul", [current, f"W{i}"], [f"mm{i}"], f"MatMul_{i}"))
        nodes.append(_node("Add", [f"mm{i}", f"b{i}"], [f"add{i}"], f"Add_{i}"))
        nodes.append(_node("Relu", [f"add{i}"], [f"relu{i}"], f"Relu_{i}"))
        current = f"relu{i}"
    nodes.append(_node("Identity", [current], ["y"], "Identity_out"))
    graph = (
        b"".join(_field(1, n) for n in nodes)
        + _field(2, "lesson10_mlp")
        + b"".join(_field(5, t) for t in inits)
        + _field(11, _value_info("x", ["batch", width]))
        + _field(12, _value_info("y", ["batch", width]))
    )
    return _field(1, 8) + _field(2, "local_ai_lab") + _field(7, graph) + _field(8, _field(2, 17))


# --- Experiments ---
def make_session(model: bytes, level: str = "all", threads: int = 0, profile: bool = False) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.graph_optimization_level = LEVELS[level]
    options.intra_op_num_threads = threads
    if profile:
        options.enable_profiling = True
        options.profile_file_prefix = os.path.join(tempfile.gettempdir(), "lesson10")
    return ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])


def time_runs(session: ort.InferenceSession, feed: dict, runs: int) -> float:
    times = []
    for _ in range(runs):
        started = time.perf_counter()
        session.run(None, feed)
        times.append(time.perf_counter() - started)
    return statistics.median(times)


def optimize(model: bytes, feed: dict) -> None:
    reference = None
    for level in LEVELS:
        session = make_session(model, level, profile=True)
        output = session.run(None, feed)[0]
        reference = output if reference is None else reference
        path = session.end_profiling()
        with open(path, encoding="utf-8") as handle:
            events = json.load(handle)
        os.remove(path)
        ops = [e["args"]["op_name"] for e in events if e.get("cat") == "Node" and e["name"].endswith("_kernel_time")]
        diff = float(np.max(np.abs(output - reference)))
        print(f"{level:<9} {len(ops):>2} nodes ran (max diff vs disabled {diff:.1e}): {', '.join(ops)}")


def threads(model: bytes, feed: dict, runs: int) -> None:
    print(f"Logical CPUs: {os.cpu_count()}")
    for count in [1, 2, 4, 0]:
        session = make_session(model, threads=count)
        time_runs(session, feed, 3)
        label = "0 (ORT default)" if count == 0 else str(count)
        print(f"intra_op_num_threads={label:<16} median {time_runs(session, feed, runs) * 1000:8.2f} ms")


def lifecycle(model: bytes, feed: dict, runs: int) -> None:
    started = time.perf_counter()
    session = make_session(model)
    created = time.perf_counter() - started
    started = time.perf_counter()
    session.run(None, feed)
    first = time.perf_counter() - started
    warm = time_runs(session, feed, runs)
    print(f"Session creation : {created * 1000:8.2f} ms   (load + optimize + assign providers)")
    print(f"First run()      : {first * 1000:8.2f} ms   (includes one-time allocation)")
    print(f"Warm run() median: {warm * 1000:8.2f} ms   ({runs} runs)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=["optimize", "threads", "lifecycle"])
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--runs", type=int, default=20)
    args = parser.parse_args()

    model = build_mlp(args.width, args.layers)
    feed = {"x": np.random.default_rng(1).standard_normal((args.batch, args.width), dtype=np.float32)}
    print(f"ONNX Runtime {ort.__version__} | MLP {args.layers}x{args.width} | batch {args.batch} | CPUExecutionProvider\n")
    {"optimize": lambda: optimize(model, feed), "threads": lambda: threads(model, feed, args.runs),
     "lifecycle": lambda: lifecycle(model, feed, args.runs)}[args.experiment]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
