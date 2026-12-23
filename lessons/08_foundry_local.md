# 08 - Foundry Local

> **Builds on:** Lessons [2](02_api_vs_runtime_vs_engine.md), [3](03_model_formats.md), [6](06_execution_providers.md), [7](07_windows_ai_apis.md) · **You need:** `.venv-foundry`; about 1.5 GB of downloads · **Time:** about 45 min

**You are here** (orange = this lesson's layers):

```mermaid
flowchart LR
    APP["App"]
    API["API"]
    RT["Runtime / engine"]
    EP["EP / backend"]
    HW["CPU, GPU, NPU"]
    MOD["Model files"]
    APP --> API --> RT --> EP --> HW
    MOD --> RT
    classDef here fill:#ffedd5,stroke:#ea580c,color:#431407,stroke-width:3px
    classDef dim fill:#f3f4f6,stroke:#d1d5db,color:#9ca3af
    class API,RT,MOD here
    class APP,EP,HW dim
```

<details>
<summary><b>Warm-up: three questions from earlier lessons</b> (answer first, then open)</summary>

1. What are the three steps of the Windows AI readiness pattern?  
   *`GetReadyState`, then `EnsureReadyAsync` if needed, then `CreateAsync`.*
2. Can an app choose which device runs a Windows AI API?  
   *No. Windows selects it per API.*
3. Why does the QNN HTP path need statically quantized, static-shape models?  
   *It compiles a fixed graph for integer NPU hardware.*

</details>

[Lesson 7](07_windows_ai_apis.md) showed a path where Windows owns the model. Later lessons hand you the
model folder and the runtime yourself (ORT GenAI in [Lesson 9](09_prefill_decode_kv_cache.md), ONNX Runtime in
[Lesson 11](11_onnx_runtime.md)). Foundry Local sits between them.

You choose a model **by name** from a catalog. Foundry Local finds the files
built for your hardware, downloads and caches them, loads them, and runs the
token loop. It exposes the result through a Python SDK or an
OpenAI-compatible local endpoint.

> **Two terms used before they are fully explained.** A language model writes
> one token (a word piece) at a time; repeating "predict the next token" until
> the answer is done is the **token loop**. **TTFT**, time to first token, is
> how long you wait before the first word appears. [Lesson 9](09_prefill_decode_kv_cache.md) opens up both.

The key idea of this lesson is:

> You choose the model **alias**. Foundry Local chooses the **variant**, and
> the variant decides the device. To know where a model runs, inspect the
> variant, not the alias.

## Goals

By the end of this lesson, you should be able to:

1. describe what Foundry Local manages: catalog, EPs, cache, loading, and the
   token loop;
2. distinguish an alias, a variant, and a model ID;
3. explain how registered execution providers change which variants exist;
4. select a variant for a specific device and confirm the selection;
5. run a model through the SDK and measure load time and TTFT;
6. inspect a cached variant on disk and connect its files to Lessons [3](03_model_formats.md) and [6](06_execution_providers.md),
   and 6;
7. expose a loaded model as an OpenAI-compatible endpoint for the lab; and
8. interpret a provider crash as a result, not a detail to hide.

This lesson downloads two or three model variants of about 0.4-0.8 GB each.

## What Foundry Local manages

```mermaid
flowchart LR
    subgraph YOU["You decide"]
        A["Alias<br/>qwen2.5-0.5b"]
        P["Prompt and<br/>generation settings"]
    end

    subgraph FL["Foundry Local manages"]
        direction TB
        EPS["EP download<br/>and registration"]
        CAT["Catalog<br/>alias → variants"]
        SEL["Variant selection<br/>NPU / GPU / CPU"]
        CACHE["Download<br/>and cache"]
        CORE["Foundry Local Core<br/>tokenize, prefill, decode,<br/>KV cache, sample"]
        EPS --> CAT --> SEL --> CACHE --> CORE
    end

    ORT["ONNX Runtime + EP"]
    HW["CPU / GPU / NPU"]

    A --> CAT
    P --> CORE
    CORE --> ORT --> HW

    classDef you fill:#dbeafe,stroke:#2563eb,color:#172554,stroke-width:2px
    classDef fl fill:#ffedd5,stroke:#ea580c,color:#431407,stroke-width:2px
    class A,P you
    class EPS,CAT,SEL,CACHE,CORE fl
```

### Two SDK packages

Foundry Local provides two Python packages. They expose the same high-level API
but install different native components and manage execution providers
differently:

| Variant | Python package | Platform | How execution providers are supplied |
|---|---|---|---|
| Standard, cross-platform | `foundry-local-sdk` | Windows, Linux, and macOS on Apple silicon | Foundry Local Core directly registers the backends packaged for that platform, such as CPU, WebGPU, or CUDA where supported |
| Windows ML | `foundry-local-sdk-winml` | Windows only | Windows ML discovers, acquires, registers, and services compatible EPs for the Windows device |

The application code at the top remains similar:

```text
Application
  |
  +--> Foundry Local Python API
         - select, download, load, and run a catalog model
```

The architecture below the API differs.

**Standard cross-platform path:**

```text
Application
  |
foundry-local-sdk
  |
Foundry Local Core
  |
ONNX Runtime
  |
Core-registered EP packaged for the platform
  |
CPU, GPU, or another supported device
```

Foundry Local ships the native Core and runtime dependencies appropriate for the
operating system. Core registers the packaged backend directly with ORT. This
design provides one Foundry Local programming model across Windows, Linux, and
macOS, although the available backends differ by platform.

**Windows ML path:**

```text
Application
  |
foundry-local-sdk-winml
  |
Foundry Local Core for Windows ML
  |
ONNX Runtime with Windows ML integration
  |
EP acquired and registered by Windows ML
  |
CPU, GPU, or NPU
```

Windows ML is the Windows-specific platform layer. It discovers EPs compatible
with the machine's hardware, acquires and registers them, and coordinates
runtime and driver compatibility. This path is useful when a Windows
application needs Windows-managed access to vendor CPU, GPU, or NPU
acceleration.

In both paths, Foundry Local Core still manages the catalog model, tokenization,
generation, and lifecycle. ORT still executes the model graph. The difference
is who supplies and manages the hardware-specific EP layer.

The two packages use different native Core distributions and must not be
installed in the same Python environment. Use separate virtual environments if
you need to compare them:

```powershell
# Standard cross-platform variant
py -3.12 -m venv .venv-foundry-standard
.\.venv-foundry-standard\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv-foundry-standard\Scripts\python.exe -m pip install foundry-local-sdk

# Windows ML variant
py -3.12 -m venv .venv-foundry-winml
.\.venv-foundry-winml\Scripts\python.exe -m pip install -e ".[foundry]"
```

In this repository, the `foundry` extra installs
`foundry-local-sdk-winml`. Installing an SDK only establishes software
readiness; runtime evidence is still required to prove which EP and device
executed a model.

For current platform and package details, see the official
[Foundry Local architecture](https://learn.microsoft.com/azure/foundry-local/concepts/foundry-local-architecture)
and
[SDK reference](https://learn.microsoft.com/azure/foundry-local/reference/reference-sdk-current).

This lab uses `foundry-local-sdk-winml`, which gets execution providers through
Windows ML ([Lesson 10](10_windows_ml.md)).

## Alias, variant, model ID

| Term | Example | What it identifies |
|---|---|---|
| Alias | `qwen2.5-0.5b` | A model family you ask for by name |
| Variant | `qwen2.5-0.5b-instruct-qnn-npu:1` | One build of that model for one EP and device |
| Model ID | same as the variant | The exact variant, with `:version` |

One alias can have several variants. Each variant is a **different artifact**:
different files, different quantization, different EP.

```mermaid
flowchart TB
    AL["Alias: qwen2.5-0.5b"]
    V1["qwen2.5-0.5b-instruct-qnn-npu:1<br/>NPU · QNNExecutionProvider · 442 MB"]
    V2["qwen2.5-0.5b-instruct-generic-gpu:4<br/>GPU · WebGpuExecutionProvider · 700 MB"]
    V3["qwen2.5-0.5b-instruct-generic-cpu:4<br/>CPU · CPUExecutionProvider · 822 MB"]
    AL --> V1
    AL --> V2
    AL --> V3

    classDef npu fill:#ffedd5,stroke:#ea580c,color:#431407,stroke-width:2px
    classDef gpu fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px
    classDef cpu fill:#dbeafe,stroke:#2563eb,color:#172554,stroke-width:2px
    class V1 npu
    class V2 gpu
    class V3 cpu
```

Same alias, three sizes. [Lesson 3](03_model_formats.md)'s rule applies: these are **not the same
artifact**. Results from one variant do not describe another.

### How the default variant is chosen

From observed behavior and the SDK source:

1. **Only variants whose EP is available are listed.** Before any EP was
   downloaded, each alias on the reference machine had exactly one variant.
2. **Variants arrive in priority order** from Foundry Local Core. On this
   machine: NPU, then GPU, then CPU.
3. **A cached variant can win.** The SDK prefers a higher-priority variant
   that is already cached.
4. **You can override it** with `model.select_variant(...)`.

## SDK or endpoint

| | Python SDK, in process | OpenAI-compatible endpoint |
|---|---|---|
| Start | `FoundryLocalManager.initialize(...)` | `manager.start_web_service()` |
| Call | `model.get_chat_client()` | HTTP `POST /v1/chat/completions` |
| Port | none | random unless configured; read `manager.urls` |
| Who can call | this Python process | any local process, including the lab |
| Used in this lesson | Steps 2-4 | Step 6 |

The lab's `foundry-local` adapter uses the endpoint, so the benchmark code is
the same as for llama.cpp ([Lesson 12](12_llama_cpp.md)) and cloud ([Lesson 13](13_local_vs_cloud.md)).

## Step 0: Prepare your PowerShell environment

Open PowerShell in the `local-ai-inference-lab` folder. Foundry Local uses its
own environment because it pins its own native ONNX Runtime ([Lesson 2](02_api_vs_runtime_vs_engine.md)):

```powershell
py -3.12 -m venv .venv-foundry
.\.venv-foundry\Scripts\python.exe -m pip install -e ".[foundry]"
```

Skip the first command if `.venv-foundry` already exists. Do not install the
standard `foundry-local-sdk` into the same environment.

All commands below call `.venv-foundry` directly, so you do not need to
activate it.

## Step 1: Read the path and readiness

```powershell
.\.venv-foundry\Scripts\python.exe -m local_ai_lab explain foundry-local
```

Shortened output:

```text
PATH: Foundry Local
Application
  | v
Foundry Local Python SDK or OpenAI-compatible endpoint
  | v
Foundry Local Core
  | v
ONNX Runtime
  | v
Windows ML-registered EP
  | v
unknown / runtime-managed
  | v
Catalog-selected optimized ONNX artifacts

YOU CONTROL
- catalog alias/model
- prompt
- generation parameters
- cache lifecycle

RUNTIME CONTROLS
- artifact selection/compilation
- tokenization
- KV cache
- generation

UNAVAILABLE foundry-local: Set LOCAL_AI_LAB_FOUNDRY_BASE_URL.
  Native Python SDK installed: True
```

Read the readiness line carefully:

- **`Native Python SDK installed: True`** — the SDK is ready for Steps 2-5.
- **`UNAVAILABLE ... Set LOCAL_AI_LAB_FOUNDRY_BASE_URL`** — the lab's
  *benchmark adapter* also needs a running endpoint. Step 6 provides it.

## Step 2: Start Core and list the catalog

[`foundry_explore.py`](scripts/foundry_explore.py) walks through Foundry
Local one layer at a time. With no options, it starts Core, lists EPs, and
lists the catalog:

```powershell
.\.venv-foundry\Scripts\python.exe .\lessons\scripts\foundry_explore.py
```

**Recorded** on the reference machine's **first** run, shortened:

```text
1. START - foundry-local-sdk 1.2.4
   Catalog name: https://ai.azure.com/api/eastus/ux/v1.0

2. EPs - manager.discover_eps():
   WebGpuExecutionProvider          registered=False
   QNNExecutionProvider             registered=False
   QNNExecutionProvider             registered=False

3. CATALOG - manager.catalog.list_models():
   phi-4-reasoning              1 variant(s)
   qwen2.5-0.5b                 1 variant(s)
   qwen2.5-1.5b                 1 variant(s)
   phi-3.5-mini                 1 variant(s)
   qwen3-0.6b                   1 variant(s)
   ...
```

- Core **discovered** a WebGPU EP and two QNN EP entries, but none is
  registered yet.
- Every alias has **one variant**: only the variant that needs no extra EP.

## Step 3: Register EPs and watch the variants appear

```powershell
.\.venv-foundry\Scripts\python.exe .\lessons\scripts\foundry_explore.py --register-eps --alias qwen2.5-0.5b
```

**Recorded**, shortened:

```text
2. EPs - manager.discover_eps():
   WebGpuExecutionProvider          registered=False
   QNNExecutionProvider             registered=False
   QNNExecutionProvider             registered=False
   download_and_register_eps: EP registration complete: 3 bootstrapper(s) succeeded in 5218ms. Available EPs: CPUExecutionProvider, WebGpuExecutionProvider, QNNExecutionProvider; registered=['WebGpuExecutionProvider', 'QNNExecutionProvider', 'QNNExecutionProvider']; failed=[]

3. CATALOG - manager.catalog.list_models():
   phi-4-reasoning              2 variant(s)
   qwen2.5-0.5b                 3 variant(s)
   qwen2.5-1.5b                 3 variant(s)
   phi-3.5-mini                 3 variant(s)
   qwen3-0.6b                   2 variant(s)
   ...

4. VARIANTS - default choice for 'qwen2.5-0.5b':
   Variant ID                                     Device Execution provider            Size MB  Cached
   qwen2.5-0.5b-instruct-qnn-npu:1                NPU    QNNExecutionProvider              442  False  <- selected
   qwen2.5-0.5b-instruct-generic-gpu:4            GPU    WebGpuExecutionProvider           700  False
   qwen2.5-0.5b-instruct-generic-cpu:4            CPU    CPUExecutionProvider              822  False
```

Interpret it:

- **Registering EPs changed the catalog.** `qwen2.5-0.5b` went from 1 variant
  to 3. The models did not change; what this machine can run did.
- **The NPU variant is the default.** If you load `qwen2.5-0.5b` without
  selecting a variant, you request the NPU build.
- **The NPU variant is the smallest file.** It is quantized for the NPU
  ([Lesson 6](06_execution_providers.md)), so the three variants are not numerically identical models.
- On later runs, the extra variants stayed visible even before re-registering,
  because the EP downloads persist. The run commands in Step 4 still pass
  `--register-eps` so each process has its EPs registered.

## Step 4: Run each variant

Select a device with `--device` and add `--run`. The first run of each variant
downloads it.

```powershell
.\.venv-foundry\Scripts\python.exe .\lessons\scripts\foundry_explore.py --register-eps --alias qwen2.5-0.5b --device CPU --run
.\.venv-foundry\Scripts\python.exe .\lessons\scripts\foundry_explore.py --register-eps --alias qwen2.5-0.5b --device GPU --run
```

**Recorded** CPU result, shortened:

```text
   Selected by you: qwen2.5-0.5b-instruct-generic-cpu:4

5. RUN - qwen2.5-0.5b-instruct-generic-cpu:4
   Download/cache check : 26.1s  path=...\cache\models\Microsoft\qwen2.5-0.5b-instruct-generic-cpu-4\v4
   Load                 : 3.5s
   Answer               : An API (Application Programming Interface) is like a bridge that connects different applications together. ...
   TTFT                 : 0.33s
   Streamed chunks/sec  : 31.8  (chunks are not guaranteed to be tokens)
```

**Recorded** GPU result, shortened:

```text
   Selected by you: qwen2.5-0.5b-instruct-generic-gpu:4

5. RUN - qwen2.5-0.5b-instruct-generic-gpu:4
   Download/cache check : 87.2s  path=...\cache\models\Microsoft\qwen2.5-0.5b-instruct-generic-gpu-4\v4
   Load                 : 2.9s
   Answer               : An API (Application Programming Interface) is like a bridge connecting different applications ...
   TTFT                 : 0.59s
   Streamed chunks/sec  : 68.7  (chunks are not guaranteed to be tokens)
```

Interpret it:

- **The two answers differ.** Different variants are different artifacts
  (Step 3), so their text can differ even at temperature 0.
- **One run is one sample.** A later CPU run on the same machine recorded
  TTFT 0.09 s and 139.7 chunks/s. [Lesson 9](09_prefill_decode_kv_cache.md) shows how to measure properly:
  repeat, discard a warm-up, and report medians.
- **Download time is not load time.** The script reports them separately,
  like the lab's `model_load_seconds`.

### The NPU variant

> **Last verified:** 2026-12-23. Tracked in [FACTS](FACTS.md) as F5 and F6; see [CURRENT_STATE](CURRENT_STATE.md) for changes.

Now run the default NPU variant:

```powershell
.\.venv-foundry\Scripts\python.exe .\lessons\scripts\foundry_explore.py --register-eps --alias qwen2.5-0.5b --device NPU --run
Write-Host "Exit code: $LASTEXITCODE"
```

**Recorded** on the reference machine:

```text
5. RUN - qwen2.5-0.5b-instruct-qnn-npu:1
   Download/cache check : 0.0s  path=...\cache\models\Microsoft\qwen2.5-0.5b-instruct-qnn-npu-1\v1
Exit code: -1073741819
```

The process ended during `model.load()` with no Python error. The exit code
`-1073741819` is `0xC0000005`, a native access violation. Running again with
`python -X faulthandler` reported `Windows fatal exception: stack overflow`
inside the SDK's native load call.

Treat this the way [Lesson 6](06_execution_providers.md) treated fallback: **a result, not a detail to
hide.**

| Claim | Classification | Evidence |
|---|---|---|
| A QNN NPU variant exists for this alias | Observed | Variant list |
| The variant downloaded | Observed | Cached path |
| The QNN EP registered in Foundry Local | Runtime-reported | `download_and_register_eps` result |
| The model ran on the NPU | **Not observed** | Process crashed during load |
| The NPU cannot run language models | **Unknown** | [Lesson 6](06_execution_providers.md)'s separate `onnxruntime-qnn` package ran on this NPU |

[Lesson 10](10_windows_ml.md) reproduces the same crash with the Windows ML QNN EP and no Foundry
Local, which narrows the cause to the provider package and runtime versions.
If your NPU run succeeds, compare your versions:

```powershell
Get-AppxPackage | Where-Object Name -Match 'QNN' | Select-Object Name, Version
.\.venv-foundry\Scripts\python.exe -m pip show foundry-local-sdk-winml foundry-local-core-winml onnxruntime-core
```

Reference versions: SDK and Core 1.2.4, `onnxruntime-core` 1.26.0, Windows ML
QNN EP package 2.2510.57.0.

## Step 5: Look inside the cache

The script prints each variant's path. Compare the CPU and NPU folders:

```powershell
$cache = "$env:USERPROFILE\.local_ai_lab\cache\models\Microsoft"
Get-ChildItem "$cache\qwen2.5-0.5b-instruct-generic-cpu-4\v4" | Select-Object Name, @{n='MB';e={[math]::Round($_.Length/1MB,1)}}
Get-ChildItem "$cache\qwen2.5-0.5b-instruct-qnn-npu-1\v1" | Select-Object Name, @{n='MB';e={[math]::Round($_.Length/1MB,1)}}
```

**Recorded**, model files only:

| CPU variant | MB | NPU variant | MB |
|---|---:|---|---:|
| `model.onnx` | 0.2 | `embeddings.onnx` | 81.1 |
| `model.onnx.data` | 822.0 | `context_ctx.onnx` | 8.0 |
| | | `context_ctx_qnn.bin` | 179.7 |
| | | `iterator_ctx.onnx` | 8.0 |
| | | `lm_head.onnx` | 150.1 |

Both folders also contain `genai_config.json` and tokenizer files.

Connect the dots:

- **Both are ONNX GenAI model directories** ([Lesson 3](03_model_formats.md)). Foundry Local Core
  orchestrates them like ORT GenAI does.
- **The CPU variant is one graph** with weights in `model.onnx.data`.
- **The NPU variant is a pipeline**: embeddings, then separate prefill
  (`context_ctx`) and decode (`iterator_ctx`) graphs ([Lesson 9](09_prefill_decode_kv_cache.md)), then the
  output layer.
- **`context_ctx_qnn.bin` is a precompiled EP context** ([Lesson 6](06_execution_providers.md)), so the
  HTP graph is not compiled from scratch at every load.

[Lesson 9](09_prefill_decode_kv_cache.md), Step 3 runs this CPU folder directly with ORT GenAI, without Foundry
Local. The model files are reusable; Foundry Local manages them.

## Step 6: Serve the model to the lab

Add `--serve` to keep the loaded model available through an OpenAI-compatible
endpoint:

```powershell
.\.venv-foundry\Scripts\python.exe .\lessons\scripts\foundry_explore.py --register-eps --alias qwen2.5-0.5b --device CPU --run --serve
```

**Recorded** ending:

```text
6. SERVE - OpenAI-compatible endpoint is running:
   $env:LOCAL_AI_LAB_FOUNDRY_BASE_URL = "http://127.0.0.1:61543/v1"
   Press Ctrl+C to stop the service and unload the model.
```

The port is random. Copy the printed line into a **second** PowerShell
window, then run the lab against the endpoint with
[`configs/models/qwen_0_5b_cpu.yaml`](../configs/models/qwen_0_5b_cpu.yaml):

```powershell
.\.venv\Scripts\Activate.ps1
$env:LOCAL_AI_LAB_FOUNDRY_BASE_URL = "http://127.0.0.1:<port>/v1"
python -m local_ai_lab runtimes
python -m local_ai_lab run --runtime foundry-local --model qwen_0_5b_cpu --workload chat --output results\lesson08.jsonl
```

`runtimes` should now report `READY foundry-local`. The `run` record uses the
same `TimingMetrics` fields that [Lesson 9](09_prefill_decode_kv_cache.md), Step 3 uses, so the two paths can be
compared in [Lesson 13](13_local_vs_cloud.md). Note that `execution_device` is still reported as
`unknown / runtime-managed`: the HTTP response does not identify a device.

This step was not recorded on the reference machine. Stop the service with
`Ctrl+C` in the first window when you are done.

## Exercise: predict, then verify

Use `--register-eps --alias <alias>` without `--run`, so nothing downloads.
For each alias, predict which variant is **selected by default**, and whether
`--device CPU` will find a variant.

1. `phi-3.5-mini`
2. `qwen3-0.6b`
3. `phi-4-mini`

**Recorded** answers:

| Alias | Variants listed | Default | `--device CPU` |
|---|---|---|---|
| `phi-3.5-mini` | NPU 2,063 MB · GPU 2,211 MB · CPU 2,590 MB | NPU | Found |
| `qwen3-0.6b` | GPU 529 MB · CPU 593 MB | GPU | Found |
| `phi-4-mini` | GPU 3,809 MB | GPU | `No CPU variant exists for this alias on this machine.` |

What this shows:

- **The default device depends on the alias,** not only on the machine.
- **An alias can lack a device entirely.** Requesting `phi-4-mini` on a
  machine without a usable GPU path is not the same request as on this one.
- **Record the variant ID with every result,** never just the alias.

## Common mistakes

### "I ran `qwen2.5-0.5b` on my laptop and my colleague's"

You may have run different variants: different files, quantization, EP, and
device. Compare variant IDs.

### "Foundry Local runs it on the NPU because there is an NPU variant"

The variant list shows what exists and what was requested. Step 4 showed the
NPU variant can be listed, downloaded, and selected, yet not run.

### "The catalog is the same everywhere"

The visible variants depend on which EPs are available on the machine.

### "The SDK is installed, so the lab adapter is ready"

The SDK runs in process. The lab's benchmark adapter needs the endpoint from
Step 6.

### "Load time is slow"

Separate download, load, and TTFT. The first run of a variant includes a
download that later runs skip.

## Troubleshooting

### `Access to the path '...\.local_ai_lab\logs' is denied`

Foundry Local Core writes logs and the model cache under
`%USERPROFILE%\.local_ai_lab` by default. If a policy blocks that folder, pass
another one with `--data-dir`, for example `--data-dir D:\foundry-lab`.
Avoid a OneDrive-synced folder: model files are large.

### The catalog fails to load

The catalog needs network access. The script then lists models already in the
cache; only those can be used offline.

### `No NPU variant exists for this alias`

Either the alias has no NPU build, or the QNN EP is not registered. Add
`--register-eps`.

### The process exits with no message during `--run`

Check `$LASTEXITCODE`. A native crash during load is a provider or version
problem; record it as in Step 4 and try another variant.

### `FoundryLocalManager is a singleton and has already been initialized`

`initialize()` can run once per process. Restart Python.

## Completion check

You are ready for [Lesson 9](09_prefill_decode_kv_cache.md) when all of the following are true:

- you can explain the difference between an alias, a variant, and a model ID;
- you observed, or can explain, why registering EPs changed the number of
  variants;
- you ran at least one variant and recorded its variant ID, load time, and
  TTFT;
- you can explain why two variants of one alias can give different answers;
- you can classify an NPU variant that exists but did not run;
- you can point out the NPU variant's separate prompt and token graphs and its
  precompiled EP context;
  and
- you know how to expose a loaded model to the lab through the endpoint.

Expected conclusion:

> Foundry Local lets me ask for a model by name while it manages EPs,
> downloads, caching, loading, and the token loop. The variant it selects
> determines the artifact and the device. I record the variant ID, treat
> listed devices as availability rather than proof, and measure each variant
> separately.

[Lesson 9](09_prefill_decode_kv_cache.md) uses this lesson's model to open the token loop: what happens during
TTFT (prefill), what happens while words stream (decode), and the KV cache that
connects them. [Lesson 10](10_windows_ml.md) then goes one layer down to Windows ML, the component that
discovered and registered this lesson's execution providers.
