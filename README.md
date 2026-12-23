# Local AI Inference Lab

**"Calling a model" can mean very different things.**

```text
APPLICATION
    ↓
DEVELOPER API / SDK
    ↓
FRAMEWORK / RUNTIME
    ↓
INFERENCE ENGINE / MODEL EXECUTOR
    ↓
EXECUTION PROVIDER / HARDWARE BACKEND
    ↓
CPU | GPU | NPU
    ↓
MODEL REPRESENTATION / COMPILED ARTIFACT
```

This repository is an interactive course and evidence-first benchmark harness for Windows local inference and cloud inference. Real systems may collapse layers, but an API, a runtime, an execution provider, a model file, and an NPU are not interchangeable concepts.

## The course

Do [Setup](lessons/00_setup.md) once, then work through the lessons in order. Each lesson
opens with what it builds on, what you need, a "you are here" map, and three
warm-up questions. **Step 0** prepares PowerShell; from **Step 1**, run one
command at a time and compare with the lesson's labelled outputs.

| # | Lesson | Kind | Time |
|---:|---|---|---:|
| 0 | [Setup](lessons/00_setup.md) | Environments and the shared model | 30 min |
| 1 | [What is inference?](lessons/01_what_is_inference.md) | Hands-on: run a model, read the hardware | 30 min |
| 2 | [API vs runtime vs engine](lessons/02_api_vs_runtime_vs_engine.md) | Hands-on | 30 min |
| 3 | [Model formats](lessons/03_model_formats.md) | Hands-on | 40 min |
| 4 | [CPU, GPU, and NPU](lessons/04_cpu_gpu_npu.md) | Conceptual | 40 min |
| 5 | [Memory and data movement](lessons/05_memory_and_data_movement.md) | Conceptual | 40 min |
| 6 | [Execution providers](lessons/06_execution_providers.md) | Hands-on | 60 min |
| 7 | [Windows AI APIs](lessons/07_windows_ai_apis.md) | Path: highest level | 30 min |
| 8 | [Foundry Local](lessons/08_foundry_local.md) | Path: managed local models | 45 min |
| 9 | [Prefill, decode, and KV cache](lessons/09_prefill_decode_kv_cache.md) | How LLMs generate | 60 min |
| 10 | [Windows ML](lessons/10_windows_ml.md) | Path: ORT + EP catalog | 40 min |
| 11 | [ONNX Runtime](lessons/11_onnx_runtime.md) | Path: lowest level | 45 min |
| 12 | [llama.cpp](lessons/12_llama_cpp.md) | Path: separate stack | 60 min |
| 13 | [Local vs cloud](lessons/13_local_vs_cloud.md) | Comparison | 45 min |
| - | [Capstone](lessons/99_capstone.md) | Qualify one path end to end | 45 min |

Lessons 1-6 build the vocabulary. Lessons 7-12 tour real inference paths from
the top of the stack down. [Lesson 13](lessons/13_local_vs_cloud.md) and the capstone connect them.

**Staying current.** Products change every few months; concepts do not.
[CURRENT_STATE](lessons/CURRENT_STATE.md) holds today's status and the path decision guide,
[FACTS](lessons/FACTS.md) tracks every volatile claim, and [update notes](lessons/updates/README.md) record what
changed. Look-ups: [glossary](lessons/glossary.md), [quantization reference](lessons/reference_quantization.md).

## Quick check

After [Setup](lessons/00_setup.md):

```powershell
.\.venv\Scripts\Activate.ps1
python -m local_ai_lab doctor
python -m local_ai_lab explain windows-ml
```

`doctor` reports missing optional dependencies. A detected GPU/NPU is only OS evidence that a device exists, never proof that inference used it.

## Technology map

| Technology | What it is | Level / developer API | Runtime or engine | Typical format | Backend / EP | CPU / GPU / NPU | Hardware selection | Model ownership | Offline | Platform fit |
|---|---|---|---|---|---|---|---|---|---|---|
| Windows AI APIs | Task-specific Windows APIs | High; C#/C++ WinRT | Usually hidden | Windows-managed | Windows-managed | API-specific; supported Copilot+ APIs commonly NPU | Windows | Windows | After readiness | Windows-only; turnkey tasks |
| Foundry Local | Local catalog, lifecycle, SDK/API | High-mid; Python SDK/REST | Core over ONNX Runtime | Optimized ONNX | Windows ML-registered EP | Depends on catalog variant and verified EP | Runtime/catalog | Developer selects, service manages cache | After acquisition | Windows-first managed local models |
| Windows ML | Windows ONNX platform integration | Mid-low; WinRT EP catalog + ORT Python | Windows-supported ORT | ONNX | CPU, DirectML, acquired vendor EPs | Depends on registered EP and graph | Developer + Windows ML | Developer | Yes | Windows BYO ONNX with servicing/EP acquisition |
| ONNX Runtime | Cross-platform model runtime | Low; `InferenceSession` | ORT graph executor | ONNX | Ordered EPs | Provider-dependent | Developer order + graph partitioner | Developer | Yes | Maximum ONNX control/portability |
| ORT GenAI | Generative orchestration above ORT | Mid; generator/tokenizer API | ORT GenAI + ORT | ONNX directory/config/tokenizer | Model-configured | Package/provider-dependent | Configuration/runtime | Developer | Yes | ONNX LLM generation; preview |
| llama.cpp | Portable native LLM engine | Mid-low; CLI/server/C API | llama.cpp/GGML | GGUF | CPU, GPU backends; experimental Hexagon | Build/flags/backend-dependent | Developer flags + backend | Developer | Yes | Portable quantized local LLMs |
| Cloud inference | Remote managed service | High; HTTP/SDK | Provider-managed | Usually undisclosed | Provider-managed | Undisclosed unless provider reports it | Provider | Provider | No | Minimal local setup and elastic capacity |

Use `python -m local_ai_lab explain <path>` for the full responsibility map. For **when** to use each path, see [CURRENT_STATE](lessons/CURRENT_STATE.md).

## Runnable paths

### llama.cpp server

Build/download `llama-server`, obtain a GGUF model separately, inspect its startup logs, then:

```powershell
llama-server.exe -m C:\models\model.gguf --host 127.0.0.1 --port 8080
$env:LOCAL_AI_LAB_LLAMA_BASE_URL = "http://127.0.0.1:8080/v1"
python -m local_ai_lab run --runtime llama-cpp --model llama_example --workload chat
```

Edit the model config ID and quantization first. Record backend/device and offloaded-layer logs; the HTTP response alone does not prove GPU/NPU use.

### Cloud

Copy `.env.example` values into environment variables (the CLI does not auto-load secrets):

```powershell
$env:LOCAL_AI_LAB_CLOUD_BASE_URL = "https://provider.example/v1"
$env:LOCAL_AI_LAB_CLOUD_API_KEY = "<secret>"
python -m local_ai_lab run --runtime cloud --model cloud_example --workload chat
```

Cloud timings are client-observed and include transport, queueing, and service work unless separately reported.

### ONNX Runtime and Windows ML

Direct ORT is intentionally a tensor API, not a fake prompt API. Install `.[onnx]`, configure an ONNX path/provider, then use `OnnxRuntimeAdapter.run_tensors()` with model-specific preprocessing. Windows ML uses the same ORT programming model while adding Windows runtime servicing and execution-provider discovery/acquisition. See lessons [10](lessons/10_windows_ml.md) and [11](lessons/11_onnx_runtime.md).

For QNN qualification, use a static-shape quantized QDQ model and disable CPU fallback. Provider availability alone does not prove complete NPU offload.

### ORT GenAI and Foundry Local

ORT GenAI is a preview optional extra. Foundry Local is pre-release and may expose a native SDK or an in-process OpenAI-compatible endpoint. `doctor` explains which surface is available. Do not install conflicting Foundry SDK variants in one environment.

Use isolated environments for native runtime distributions ([Setup](lessons/00_setup.md) creates all of them):

```powershell
# Direct ORT + ORT GenAI
.\.venv\Scripts\python.exe -m pip install -e ".[onnx,genai,dev]"

# Windows ML (uses onnxruntime-windowsml instead of the direct ORT wheel)
py -3.12 -m venv .venv-winml
.\.venv-winml\Scripts\python.exe -m pip install -e ".[winml]"
.\.venv-winml\Scripts\python.exe -m local_ai_lab doctor

# Foundry Local (pins its own native core)
py -3.12 -m venv .venv-foundry
.\.venv-foundry\Scripts\python.exe -m pip install -e ".[foundry]"
.\.venv-foundry\Scripts\python.exe -m local_ai_lab doctor

# QNN EP (Windows ARM64 Snapdragon devices only; real Hexagon NPU/Adreno GPU)
py -3.12 -m venv .venv-qnn
.\.venv-qnn\Scripts\python.exe -m pip install -e ".[qnn]"
```

`onnxruntime-qnn` ships as a plugin execution provider: it is not statically
linked into `onnxruntime`, so it must be registered at runtime with
`onnxruntime.register_execution_provider_library()` and targeted through a
discovered `OrtEpDevice`, not a provider name string. See [lesson 6](lessons/06_execution_providers.md) for the
hands-on walkthrough and the `qnn_placement.py` script.

An installed Foundry SDK provides model lifecycle management, but this lab's benchmark adapter also requires its OpenAI-compatible endpoint:

```powershell
$env:LOCAL_AI_LAB_FOUNDRY_BASE_URL = "http://127.0.0.1:<reported-port>/v1"
```

Use the port reported by the Foundry Local process; do not assume a fixed port.
`lessons\scripts\foundry_explore.py --run --serve` ([Lesson 8](lessons/08_foundry_local.md)) loads a model
variant and prints this line.

## Benchmarking

```powershell
python -m local_ai_lab benchmark --config configs\benchmarks\default.yaml
python -m local_ai_lab compare llama-cpp cloud --input results\benchmark.jsonl
```

For a ready-made local baseline, `--config lesson12_local` benchmarks the
Foundry Local CPU model through ORT GenAI ([Lesson 13](lessons/13_local_vs_cloud.md)).

Raw JSONL is written before aggregation. The Markdown report keeps load, TTFT, decode, and end-to-end separate and displays correctness checks.

- **Same-model:** match family/revision, documented quantization, prompt, context, tokenizer behavior, and generation settings.
- **Same-task:** useful when artifacts differ, but explicitly not a pure runtime comparison.
- Keep cold and warm samples distinct.
- Never interpret different model outputs as a universal quality score.

## Repository tour

- `architecture.md`: design, dependency plan, methodology, and reference-machine support matrix.
- `configs/`: independent device expectations, models, workloads, cloud, and benchmark plans.
- `src/local_ai_lab/adapters/`: common interface and optional implementations.
- `lessons/`: guided course with experiments, plus `CURRENT_STATE.md`, `FACTS.md`, and `updates/` for quarterly product changes.
- `tools/check_course.py`: course checker for links, lesson references, and encoding.
- `results/`: raw evidence and generated reports; generated files are ignored.

## Glossary

See the [glossary](lessons/glossary.md), which also links each term to the lesson that explains it.

## Evidence rules

1. Configured is not observed.
2. Device presence is not workload placement.
3. Provider availability is not full graph offload.
4. A fallback is a result, not a detail to hide.
5. Unknown is better than invented certainty.

Current source links and lifecycle caveats are maintained in `architecture.md`.
