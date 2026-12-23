# Update note, December 2026: Windows ML adds a second engine

[Lesson 10](../10_windows_ml.md) described Windows ML as **ONNX Runtime plus a catalog of execution
providers**. That is still true, and it is still the production path. But
since October 2026, Windows ML has grown a second engine and three new API
layers, announced in previews and presented at Microsoft Ignite 2026
(BRK388, *Build and deploy local AI at scale across enterprise PCs with
Windows ML*).

This note is a **dated snapshot**. It maps what exists today, marks what is
production-ready, and ends with a decision guide that uses every lesson in the
course.

The key idea of this note is:

> Windows ML now has **two engines**: ONNX Runtime (generally available) and
> the new DirectX Compute Graph Compiler, CGC (experimental). The way you
> **load** a model decides which engine runs it, and Windows ML never falls
> back from one engine to the other. Choose the path first; then collect the
> evidence that path can give you.

## Goals

By the end of this note, you should be able to:

1. name the two Windows ML engines and the four ways to call Windows ML;
2. say which parts are generally available and which are experimental;
3. trace how ONNX, CGC artifacts, GGUF, and SafeTensors files reach hardware;
4. explain why the load call, not Windows ML, chooses the engine;
5. state what CGC supports today, and what that means on a Snapdragon X2;
6. choose a starting path for a scenario across the whole course; and
7. check whether this snapshot is still current.

This note is mostly conceptual. Step 1 inspects your installed Windows ML
version.

## Sources and date

This note is based on public sources, read on 23 December 2026:

- Ignite 2026 session BRK388 (recording and session summary);
- *Embracing MLIR in Windows ML: Windows-native inferencing built on DX CGC*,
  Foundry on Windows blog, 20 November 2026, by the BRK388 presenters;
- *AI Development on Windows: from PyTorch and llama.cpp to Windows ML*,
  Foundry on Windows blog, 7 October 2026; and
- Microsoft Learn pages on the Windows ML Runtime API, Task APIs, CGC backend,
  and execution providers.

Experimental APIs change quickly. Re-check the sources before relying on a
detail; [FACTS](../FACTS.md) lists them.

## Windows ML today: one map

```mermaid
flowchart TB
    subgraph API["How your app calls Windows ML"]
        direction LR
        ORTAPI["ONNX Runtime APIs<br/>GA · Lessons 10-11"]
        CGEP["ONNX Runtime + CG EP<br/>experimental"]
        RT["Runtime API<br/>experimental"]
        TASK["Task APIs + WinMLServer<br/>experimental"]
    end

    subgraph ENG["Engines"]
        direction LR
        ORT["ONNX Runtime<br/>+ vendor EPs"]
        CGC["DX CGC<br/>MLIR compiler on Direct3D 12"]
        LLAMA["llama.cpp<br/>GGUF, text only"]
    end

    subgraph HW["Hardware"]
        direction LR
        CPU["CPU"]
        GPU["GPU"]
        NPU["NPU"]
    end

    TASK --> RT
    ORTAPI --> ORT
    CGEP --> CGC
    RT --> ORT
    RT --> CGC
    TASK --> LLAMA
    ORT --> CPU
    ORT --> GPU
    ORT --> NPU
    CGC --> GPU
    LLAMA --> GPU

    classDef ga fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px
    classDef exp fill:#fef3c7,stroke:#d97706,color:#451a03,stroke-width:2px
    class ORTAPI,ORT ga
    class CGEP,RT,TASK,CGC,LLAMA exp
```

Green is generally available. Yellow is experimental.

| Layer | What it is | Status | You write |
|---|---|---|---|
| **ONNX Runtime APIs** | The path from Lessons 10-11: Windows-supported ORT, plus vendor EPs from the catalog | **Generally available** | ORT session code |
| **CG EP** (`WinMLCGExecutionProvider`) | An ORT execution provider that hands an ONNX model to CGC | Experimental, 2.9.42 | Your existing ORT code, plus one EP |
| **Runtime API** | Windows-native inference API: models, execution targets, multi-stage pipelines | Experimental | C++ or Python; C# through a temporary wrapper |
| **Task APIs** | Text generation, chat completion, speech recognition, and decision over a model **you** supply | Experimental | A few lines; Windows ML runs the token loop |
| **WinMLServer** | An OpenAI-compatible local endpoint over the Task APIs | Experimental | Your existing OpenAI SDK code |
| **Windows ML CLI** | Convert, optimize, compile, and benchmark models, including to CGC's format | v0.5 | Commands |

Experimental means: **not supported in production**, and apps using it should
not be published to the Microsoft Store.

## The new engine: DirectX Compute Graph Compiler (CGC)

CGC is a compiler and inference engine built on **MLIR**, a framework for
writing compilers in stages. It works like this:

```mermaid
flowchart LR
    M["Your model<br/>ONNX · SafeTensors · GGUF"]
    IR["CGIR<br/>one portable<br/>representation"]
    G["General<br/>optimizations"]
    V["Vendor compiler backend<br/>AMD · Intel · NVIDIA · Qualcomm"]
    FB["Shared fallback<br/>shaders and kernels"]
    D3D["Direct3D 12<br/>GPU"]

    M --> IR --> G
    G -- "supported by driver" --> V --> D3D
    G -- "not yet supported" --> FB --> D3D

    classDef cgc fill:#dbeafe,stroke:#2563eb,color:#172554,stroke-width:2px
    classDef fb fill:#fef3c7,stroke:#d97706,color:#451a03,stroke-width:2px
    class IR,G,V cgc
    class FB fb
```

Connect it to earlier lessons:

| CGC idea | Closest idea you already know |
|---|---|
| CGIR, one representation for all GPUs | ONNX as a portable graph ([Lesson 3](../03_model_formats.md)) |
| Vendor compiler backend | A compiling EP such as QNN ([Lesson 6](../06_execution_providers.md)) |
| Shared fallback shaders | CPU fallback ([Lesson 6](../06_execution_providers.md)), but on the GPU |
| Compiled artifact `.oir` (device-specific) or `.mlirbc` (portable) | EP context models (Lessons [6](../06_execution_providers.md) and [8](../08_foundry_local.md)) |
| Program cache for the first session | Session creation cost ([Lesson 11](../11_onnx_runtime.md)) |

Today's limits, from Microsoft Learn:

- **GPU only, with no CPU fallback.** A model CGC cannot run fails to load.
- **NPU support is in progress.** NPU and CPU work goes through the Runtime
  API's ONNX Runtime backend.
- **Vendor-specific acceleration is first available on NVIDIA GPUs** with
  driver 621.47. Other GPUs use the shared fallback path for now.
- **Validated models are listed.** Others may fail with
  `ERROR_NOT_SUPPORTED`, run slowly, or give different results.

The validated LLM list includes **Qwen2.5-0.5B-Instruct**, the model family
used in Lessons [8](../08_foundry_local.md), [9](../09_prefill_decode_kv_cache.md), [12](../12_llama_cpp.md), and [13](../13_local_vs_cloud.md).

## How each file format reaches hardware

```mermaid
flowchart LR
    ONNX["model.onnx"]
    CGA["CGC artifact<br/>.oir · .mlirbc · .mlir"]
    ST["SafeTensors folder<br/>with config.json"]
    GGUF["model.gguf"]

    ORTE["ONNX Runtime<br/>+ EP"]
    CGCE["CGC<br/>GPU"]
    LL["llama.cpp"]

    ONNX -- "ORT APIs or<br/>Runtime pipeline" --> ORTE
    ONNX -- "CG EP" --> CGCE
    CGA -- "Runtime pipeline" --> CGCE
    ST -- "Task: LoadModelFromPath" --> CGCE
    GGUF -- "Task: LoadModelFromFile" --> CGCE
    GGUF -- "Task: llama.cpp loader" --> LL

    classDef ga fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px
    classDef exp fill:#fef3c7,stroke:#d97706,color:#451a03,stroke-width:2px
    class ORTE ga
    class CGCE,LL exp
```

| Model file | Path | Engine | Runs on |
|---|---|---|---|
| `.onnx` | ORT APIs (GA) or a Runtime pipeline | ONNX Runtime | CPU, GPU, NPU via EPs |
| `.onnx` | ORT APIs + CG EP | CGC | GPU |
| `.oir`, `.mlirbc`, `.mlir` | Runtime pipeline | CGC | GPU |
| SafeTensors folder | Task APIs only | CGC | GPU |
| `.gguf` | Task APIs, default loader | CGC | GPU |
| `.gguf` | Task APIs, `IWinMLLlamaModelLoader` | llama.cpp (text only) | GPU, per llama.cpp backend |

Two facts change how you plan:

- **GGUF and SafeTensors work only through the Task APIs.** A Runtime pipeline
  does not accept them.
- **The same GGUF file can reach two engines.** The default loader uses CGC;
  the llama.cpp loader uses llama.cpp. Use the llama.cpp loader for a model
  CGC does not support, or for speculative decoding with a draft model.

## The load call chooses the engine

In [Lesson 6](../06_execution_providers.md), ONNX Runtime **silently** moved unsupported nodes to the CPU. The
new Windows ML paths behave differently:

> Windows ML doesn't choose among engines for you and never falls back from one
> to another. A model that a path doesn't support fails instead of falling
> back. (Microsoft Learn, Task APIs)

| | ORT path (Lessons [6](../06_execution_providers.md) and [10](../10_windows_ml.md)) | Task and Runtime APIs |
|---|---|---|
| Unsupported operation | Silently runs on the CPU EP, unless you disable fallback | Inside CGC: shared GPU fallback. Never moves to another engine |
| Unsupported model | Usually still runs, partly on the CPU | Fails to load, for example with `ERROR_NOT_SUPPORTED` |
| Device choice | EP order or `add_provider_for_devices` | Execution target: CPU, GPU, NPU, or a specific adapter |
| Evidence of placement | Profile; fallback disabled | Load success on the chosen target; stage diagnostics; PIX |

This is [Lesson 6](../06_execution_providers.md)'s `disable_cpu_ep_fallback` made the default: a failure tells
you the truth instead of hiding it.

The Runtime API also makes placement explicit. You create an **execution
target** and give each pipeline stage one. Reusing a target keeps stages
together; using different targets makes the copy boundary visible, which is
[Lesson 6](../06_execution_providers.md)'s partition boundary made explicit by design.

## What this means on the Snapdragon X2 reference machine

Combine this course's measurements with today's support statements:

| Path | Evidence from this course | Status for this machine today |
|---|---|---|
| ORT APIs + DirectML GPU | `sigmoid` ran with fallback disabled ([Lesson 10](../10_windows_ml.md)) | Works; DirectML is now labelled legacy |
| ORT APIs + WebGPU EP (via Foundry Local) | GPU variant ran; fast long prefill (Lessons [8](../08_foundry_local.md) and [9](../09_prefill_decode_kv_cache.md)) | Works; WebGPU EP is no longer experimental from Windows ML 2.5.96 |
| ORT APIs + catalog QNN EP (NPU) | Crashed at session creation (Lessons [8](../08_foundry_local.md) and [10](../10_windows_ml.md)) | QNN EP requirements list X1 Elite and X1 Plus, not X2. Re-test after EP updates |
| pip `onnxruntime-qnn` (NPU) | Ran with fallback disabled ([Lesson 6](../06_execution_providers.md)) | Works, outside Windows ML's catalog |
| CGC on the Adreno GPU | Not tested | Experimental; vendor acceleration first on NVIDIA, so expect the shared fallback path |
| CGC on the NPU | — | Not available yet: NPU is in progress |
| Task APIs, llama.cpp loader | Not tested | llama.cpp's OpenCL backend supports Adreno X2 ([Lesson 12](../12_llama_cpp.md)) |

Label it honestly: on this machine, **CGC acceleration is unknown**, and the
NPU through Windows ML is **observed to fail** with the current catalog QNN
EP.

## Step 1: Check which Windows ML you have

The experimental APIs need **Windows ML 2.9 experimental or later**. Check the
version in the lab's Windows ML environment:

```powershell
.\.venv-winml\Scripts\python.exe -c "import importlib.metadata as m; print([(d.metadata['Name'], d.version) for d in m.distributions() if 'onnx' in d.metadata['Name'].lower() or 'wasdk' in d.metadata['Name'].lower()])"
```

**Recorded** on the reference machine:

```text
[('onnxruntime-windowsml', '1.25.2.202605110140'), ('wasdk-Microsoft.Windows.AI.MachineLearning', '2.3.0'), ('wasdk-Microsoft.Windows.ApplicationModel.DynamicDependency.Bootstrap', '2.3.0')]
```

Interpret it:

- `wasdk-Microsoft.Windows.AI.MachineLearning` **2.3.0** is the generally
  available ORT path from [Lesson 10](../10_windows_ml.md).
- It does **not** contain the Runtime API, Task APIs, CG EP, or CGC. Microsoft
  Learn notes that changing only the package version number does not enable
  them.
- To experiment, Microsoft publishes Python wheels with the
  [Windows ML 2.9.42 experimental release](https://github.com/microsoft/WindowsML/releases/tag/v2.9.42-experimental).
  Install them in a **separate** environment, such as `.venv-winml-exp`, so
  [Lesson 10](../10_windows_ml.md) keeps working. This step was not recorded on the reference machine.

## Step 2: Choose a path

The decision guide that started in this note now lives in
[CURRENT_STATE](../CURRENT_STATE.md), where it is kept current each quarter.

## Exercise: predict, then verify

Predict each result from this note's tables.

1. You load a GGUF file with the Task API's default loader, but its
   architecture is not supported by CGC. What happens?
2. You run a Runtime pipeline with `AddModelStage` on a SafeTensors folder.
   What happens?
3. You run a validated model with CGC on a GPU whose driver has no CGC vendor
   backend yet. Does it run?
4. A team must ship an ONNX classifier to 10,000 mixed PCs next month. Which
   Windows ML path?
5. On the reference machine, which Windows ML NPU path would you expect to
   work today?

Answers from the documentation (not recorded on the reference machine):

1. **It fails to load** with `ERROR_NOT_SUPPORTED`. It does not fall back to
   llama.cpp. Load it with the llama.cpp loader instead.
2. **It is not accepted.** SafeTensors and GGUF reach CGC only through the
   Task APIs.
3. **Yes, through the shared fallback path,** probably slower. Measure it.
4. **The ONNX Runtime APIs,** the only generally available Windows ML path,
   qualified per device with [Lesson 10](../10_windows_ml.md)'s EP lifecycle.
5. **None is proven.** The catalog QNN EP crashed ([Lesson 10](../10_windows_ml.md)), and CGC does not
   support NPUs yet. The pip QNN path from [Lesson 6](../06_execution_providers.md) works, outside Windows ML.

## Common mistakes

### "Windows ML is ONNX Runtime"

It was, until October 2026. It is now ONNX Runtime **and** CGC, with ONNX
Runtime still the production engine.

### "Windows ML runs GGUF now, so I can drop llama.cpp"

GGUF works through experimental Task APIs, on the GPU, for validated models.
llama.cpp ([Lesson 12](../12_llama_cpp.md)) remains the broadest GGUF engine, and Windows ML can even
call it through its own loader.

### "CGC will fall back to the CPU like ORT"

CGC has a GPU fallback, not a CPU fallback. An unsupported model fails.

### "It worked on my NVIDIA laptop, so it works on our Snapdragon fleet"

CGC's vendor acceleration starts on NVIDIA. Other GPUs use the fallback path,
and NPUs are not yet supported. Qualify each hardware class.

### "Experimental is fine for a pilot, so it's fine for launch"

Experimental APIs are not supported in production and should not ship in
Store apps. Plan the production path separately.

## Keep this snapshot current

Every volatile fact in this note is tracked, with its source and the date it was
last verified, in [FACTS](../FACTS.md). Re-check them at each quarterly update.

## Completion check

You have absorbed this note when all of the following are true:

- you can name Windows ML's two engines and four calling layers, and mark
  which are generally available;
- you can trace ONNX, CGC artifacts, SafeTensors, and GGUF to their engines;
- you can explain why the load call chooses the engine and why there is no
  cross-engine fallback;
- you can state CGC's current hardware limits and what they mean for the
  reference machine;
- you used the [decision guide](../CURRENT_STATE.md) to choose a path for a scenario; and
- you know which sources to re-check, and when.

Expected conclusion:

> As of December 2026, Windows ML ships two engines side by side: ONNX Runtime
> with vendor execution providers, which is generally available, and the
> experimental DirectX Compute Graph Compiler, reached through the Runtime API,
> Task APIs, or CG EP. The way I load a model decides the engine, and nothing
> falls back across engines. For production I use the ONNX Runtime path and
> qualify each device; I use the experimental paths to explore, and I re-check
> their status before every decision.
