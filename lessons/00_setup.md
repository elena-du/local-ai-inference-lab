# 00 - Setup

Do this page once, before [Lesson 1](01_what_is_inference.md). It creates every Python environment
the course uses and downloads the one model that several lessons share. After
that, no lesson depends on another lesson's setup.

| You need | Why |
|---|---|
| Windows 11, ARM64 or x64 | The course targets Windows inference paths |
| Native Python 3.12 (not Microsoft Store Python; ARM64 Python on ARM64) | Windows ML does not support Store Python |
| About 4 GB of free disk | Environments plus one 0.8 GB model |
| Network access for this page | Packages and the model download once; most lessons then run offline |

Time: about 20-30 minutes, mostly downloads.

## How to read outputs in this course

Every output block in the lessons is labelled with where it came from:

| Label | Meaning |
|---|---|
| **Recorded** | Real output from the reference machine (below), with the date |
| **Example shape** | The structure to expect; values are placeholders such as `<n>` |
| **From documentation** | Quoted or derived from official documentation, not run here |

Your numbers will differ from recorded ones. The **direction** of a result
(which is faster, what fails) is what to compare.

Reference machine for recorded outputs: Snapdragon X2 Elite (Adreno X2-85
GPU, Hexagon NPU), Windows 11 build 28000, December 2026.

## Step 1: Create the four environments

Different runtimes ship their own native ONNX Runtime builds, so they cannot
share one Python environment. Open PowerShell in the `local-ai-inference-lab`
folder and run:

```powershell
# Core: direct ONNX Runtime, ORT GenAI, the lab CLI, tests
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[onnx,genai,dev]"

# Foundry Local (pins its own ONNX Runtime)
py -3.12 -m venv .venv-foundry
.\.venv-foundry\Scripts\python.exe -m pip install -e ".[foundry]"

# Windows ML (replaces the standard onnxruntime wheel)
py -3.12 -m venv .venv-winml
.\.venv-winml\Scripts\python.exe -m pip install -e ".[winml]"

# QNN execution provider: Snapdragon (Windows ARM64) only
py -3.12 -m venv .venv-qnn
.\.venv-qnn\Scripts\python.exe -m pip install -e ".[qnn]"
```

Skip `.venv-qnn` on non-Snapdragon machines; [Lesson 6](06_execution_providers.md) shows its recorded
output.

Which lesson uses which environment:

| Environment | Lessons |
|---|---|
| `.venv` | 1, 2, 3, 6, 9, 11, 13 |
| `.venv-foundry` | 8, 9, and this page |
| `.venv-winml` | 6 (Steps 4-5), 10 |
| `.venv-qnn` | 6 (Step 7) |
| llama.cpp (installed in [Lesson 12](12_llama_cpp.md)) | 12 |
| A cloud endpoint and key (optional) | 13 |

Lessons [4](04_cpu_gpu_npu.md), [5](05_memory_and_data_movement.md), and [7](07_windows_ai_apis.md) are conceptual and need no environment.

Check the core environment:

```powershell
.\.venv\Scripts\python.exe -m local_ai_lab --help
```

## Step 2: Download the shared model

Lessons [1](01_what_is_inference.md), [8](08_foundry_local.md), [9](09_prefill_decode_kv_cache.md), [11](11_onnx_runtime.md), and [13](13_local_vs_cloud.md) use the same small language model:
**Qwen2.5-0.5B-Instruct**, in an ONNX GenAI folder built for the CPU. This
page uses Foundry Local's catalog only as a convenient download source;
[Lesson 8](08_foundry_local.md) explains Foundry Local itself.

```powershell
.\.venv-foundry\Scripts\python.exe .\lessons\scripts\foundry_explore.py --register-eps --alias qwen2.5-0.5b --device CPU --download
```

**Recorded** (reference machine, December 2026), last lines:

```text
5. DOWNLOAD - qwen2.5-0.5b-instruct-generic-cpu:4
   download 100.0%
   Model folder: C:\Users\<you>\.local_ai_lab\cache\models\Microsoft\qwen2.5-0.5b-instruct-generic-cpu-4\v4
```

That folder is the model every later lesson means by "the shared model". The
lab's [`configs/models/qwen_0_5b_cpu.yaml`](../configs/models/qwen_0_5b_cpu.yaml) already points to it.

## Step 3: Check everything

```powershell
.\.venv\Scripts\python.exe -m local_ai_lab doctor
Test-Path "$env:USERPROFILE\.local_ai_lab\cache\models\Microsoft\qwen2.5-0.5b-instruct-generic-cpu-4\v4\genai_config.json"
```

Expect `READY onnx-runtime`, `READY ort-genai`, and `True`. Other paths may say
`UNAVAILABLE`; individual lessons explain them.

## Troubleshooting

### `Access to the path '...\.local_ai_lab\logs' is denied`

A policy blocks Foundry Local's default data folder. Add
`--data-dir D:\foundry-lab` (any writable folder outside OneDrive), and pass the
resulting model folder to lessons with `--model` or by editing
`qwen_0_5b_cpu.yaml`.

### `pip` cannot find `onnxruntime-qnn` or `onnxruntime-windowsml`

These packages exist only for some architectures and Python versions. Check
that you use native Python 3.12 for your CPU architecture.

### The download stops partway

Run the same command again; completed files are reused.

## You are ready

Start with [Lesson 1](01_what_is_inference.md). Its first step runs the shared model on your PC.
