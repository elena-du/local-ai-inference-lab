# 12 - llama.cpp

> **Builds on:** Lessons [3](03_model_formats.md), [6](06_execution_providers.md), [9](09_prefill_decode_kv_cache.md) · **You need:** llama.cpp; about 0.4 GB GGUF download · **Time:** about 60 min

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
    class API,RT,EP,MOD here
    class APP,HW dim
```

<details>
<summary><b>Warm-up: three questions from earlier lessons</b> (answer first, then open)</summary>

1. What did graph optimization do to the [Lesson 11](11_onnx_runtime.md) MLP?  
   *Rewrote 13 nodes into 3 fused nodes with identical output.*
2. How does a language model's KV cache appear to ONNX Runtime?  
   *As ordinary input and output tensors, `past_key_values` and `present`.*
3. Why are session creation, first run, and warm run timed separately?  
   *Each has a different one-time or per-request cost.*

</details>

Lessons 6-11 stayed in the ONNX world: ONNX files, ONNX Runtime, execution
providers. llama.cpp is a separate, complete stack. It has its own model
format (GGUF), its own tensor library (GGML), its own hardware backends, and
its own token loop and server.

It is popular because it is portable, small, fast on CPUs, and runs heavily
quantized models on almost any device.

The key idea of this lesson is:

> llama.cpp owns every layer from HTTP to hardware. Its **startup log** is your
> main evidence: it states the model's quantization, context size, backend
> device, and how many layers were offloaded. Read the log before you trust a
> number.

## Goals

By the end of this lesson, you should be able to:

1. place llama.cpp's components in the course's layer stack;
2. explain what a GGUF file contains and read a quantization name such as
   `Q4_K_M`;
3. explain layer offload (`-ngl`) and how it relates to [Lesson 6](06_execution_providers.md)'s graph
   partitioning;
4. name the settings that change results: context size, batch size, threads,
   offload, and KV-cache type;
5. measure prefill and decode separately with `llama-bench`;
6. find backend, device, and offload evidence in the server log; and
7. reconcile the server's own timings with the timings the lab measures.

> **About the outputs in this lesson.** llama.cpp could not be downloaded on
> the reference machine while this lesson was recorded. Log lines marked
> *documented* are quoted from the llama.cpp documentation. Other outputs show
> the **shape** to expect, with placeholders such as `<n>` instead of invented
> numbers. Record your own values.

## The llama.cpp stack

```mermaid
flowchart TB
    APP["Your app or the lab<br/>OpenAI-compatible HTTP"]
    SRV["llama-server<br/>HTTP API, request queue, batching"]
    ENG["libllama<br/>tokenizer, chat template, KV cache,<br/>prefill/decode loop, sampling"]
    GGML["GGML<br/>tensor library and graph"]
    subgraph BK["Backends (chosen at build and startup)"]
        direction LR
        CPU["CPU<br/>ARM64 / x64"]
        OCL["OpenCL<br/>Adreno GPU"]
        VK["Vulkan<br/>other GPUs"]
        HEX["Hexagon<br/>NPU, advanced build"]
    end
    GGUF["model.gguf<br/>weights + tokenizer + metadata"]

    APP --> SRV --> ENG --> GGML --> BK
    GGUF --> ENG

    classDef own fill:#ffedd5,stroke:#ea580c,color:#431407,stroke-width:2px
    classDef cpu fill:#dbeafe,stroke:#2563eb,color:#172554,stroke-width:2px
    classDef gpu fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px
    class SRV,ENG,GGML own
    class CPU cpu
    class OCL,VK gpu
```

Map it to the ONNX paths:

| Layer | Foundry Local ([Lesson 8](08_foundry_local.md)) | llama.cpp |
|---|---|---|
| API | SDK or OpenAI-compatible endpoint | `llama-server` OpenAI-compatible endpoint |
| Token loop, KV cache | Foundry Local Core | libllama |
| Graph executor | ONNX Runtime | GGML |
| Hardware connector | Execution provider | Backend |
| Model artifact | ONNX GenAI directory | One GGUF file |
| Who chooses the device | Catalog variant + EP | Build + startup flags |

## GGUF and quantization names

[Lesson 3](03_model_formats.md) introduced GGUF. One file contains:

- the weights, usually quantized;
- the tokenizer vocabulary and rules;
- the chat template; and
- metadata: architecture, layer count, context length, and more.

Compare that with [Lesson 8](08_foundry_local.md)'s ONNX GenAI **directory** of separate files.

Quantization names describe how weights are stored:

| Name | Meaning | Typical use |
|---|---|---|
| `F16`, `BF16` | 16-bit floats, no quantization | Reference quality, largest |
| `Q8_0` | 8-bit, simple blocks | Near-reference quality |
| `Q4_K_M` | 4-bit "K-quant", medium mix | Common default: good size/quality balance |
| `Q4_0` | 4-bit, simple blocks | Small; well supported by some GPU kernels |
| `IQ2_XS` and similar | about 2-bit | Very small; noticeable quality loss |

The number is roughly the bits per weight. `K` variants spend more bits on
sensitive tensors. `_S`, `_M`, `_L` are small, medium, and large mixes.

### Same family, different artifact

This lesson uses `Qwen/Qwen2.5-0.5B-Instruct-GGUF` at `Q4_K_M`, the same model
family as Lessons [8](08_foundry_local.md) and [9](09_prefill_decode_kv_cache.md). Its Hugging Face metadata lists a context length of
**8,192** tokens. The Foundry Local ONNX build of the same family lists
**32,768** in `genai_config.json`.

Same family, different format, quantization, and limits: [Lesson 3](03_model_formats.md)'s
**same-task**, not same-model, comparison. [Lesson 13](13_local_vs_cloud.md) builds on this.

## Layer offload: llama.cpp's partitioning

ONNX Runtime partitions a graph **node by node** across EPs ([Lesson 6](06_execution_providers.md)).
llama.cpp partitions mainly **layer by layer**. `-ngl N` (`--n-gpu-layers`)
puts N of the model's layers on the GPU; the rest stay on the CPU.

```mermaid
flowchart LR
    subgraph NG0["-ngl 0"]
        direction TB
        a1["Layers 1-24<br/>CPU"]
    end
    subgraph NG12["-ngl 12"]
        direction TB
        b1["Layers 1-12<br/>CPU"]
        b2["Layers 13-24<br/>GPU"]
        b1 -- "copy activations<br/>every token" --> b2
    end
    subgraph NG99["-ngl 99"]
        direction TB
        c1["All layers<br/>GPU"]
    end

    classDef cpu fill:#dbeafe,stroke:#2563eb,color:#172554,stroke-width:2px
    classDef gpu fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px
    class a1,b1 cpu
    class b2,c1 gpu
```

- `-ngl 99` means "as many as exist"; the log reports the real number.
- **Partial offload adds a boundary** that every token crosses, like [Lesson 6](06_execution_providers.md)'s
  copy nodes.
- **Fallback exists here too.** The OpenCL documentation states that an
  operation the backend does not support runs on the CPU.

## Settings that change the result

| Flag | Setting | Connects to |
|---|---|---|
| `-m` / `-hf` | Local GGUF file / Hugging Face repo and quantization | [Lesson 3](03_model_formats.md): artifact identity |
| `-c` | Context size in tokens | [Lesson 9](09_prefill_decode_kv_cache.md): KV-cache memory |
| `-ngl` | Layers offloaded to the GPU | [Lesson 6](06_execution_providers.md): partitioning |
| `-t` | CPU threads | [Lesson 11](11_onnx_runtime.md): threads |
| `-b`, `-ub` | Logical and physical batch size for prompt processing | [Lesson 9](09_prefill_decode_kv_cache.md): prefill chunking |
| `-fa` | Flash attention: `on`, `off`, `auto` | Attention memory and speed |
| `-ctk`, `-ctv` | KV-cache type for K and V, such as `f16` or `q8_0` | [Lesson 9](09_prefill_decode_kv_cache.md): cache precision |
| `-dev` | Which backend devices to use | Device selection |

Record every flag with every result. Two runs of "the same model" with
different `-c`, `-ngl`, or `-ctk` are different experiments.

## llama.cpp on Snapdragon X2

> **Last verified:** 2026-12-23. Tracked in [FACTS](FACTS.md) as F11 and F12; see [CURRENT_STATE](CURRENT_STATE.md) for changes.

| Backend | Status | How to get it |
|---|---|---|
| CPU | Native ARM64 | Any Windows ARM64 release |
| OpenCL (Adreno) | Supported on Adreno X2-85 and X2-90 | `llama-<tag>-bin-win-opencl-adreno-arm64.zip` |
| Vulkan | For non-Adreno GPUs | `llama-<tag>-bin-win-vulkan-arm64.zip` (also contains OpenCL) |
| Hexagon (NPU) | Requires building from source with the Hexagon SDK and signing its libraries with a trusted certificate | Not in the release zips; out of scope here |

`winget install llama.cpp` installs the Vulkan ARM64 zip on ARM64, which
includes the OpenCL backend. The OpenCL documentation also recommends copying
`adreno-opencl-kernels.dll` next to the executables for faster prompt
processing.

## Step 0: Install llama.cpp and prepare the lab

Install llama.cpp, then open a **new** PowerShell window so `PATH` updates:

```powershell
winget install llama.cpp
```

Or download a release zip from
<https://github.com/ggml-org/llama.cpp/releases>, extract it, and run the
commands below from that folder.

Check the installation and list devices:

```powershell
llama-server --version
llama-cli --list-devices
```

On Snapdragon X2 with the OpenCL backend, the documentation says the Adreno GPU
is listed as `GPUOpenCL`. If no GPU is listed, only CPU results are possible.

In the lab folder, activate `.venv`. No extra Python package is needed; the lab
talks to llama-server over HTTP:

```powershell
.\.venv\Scripts\Activate.ps1
```

## Step 1: Measure prefill and decode with `llama-bench`

`llama-bench` runs two separate tests, which map directly to [Lesson 9](09_prefill_decode_kv_cache.md):

| Test | Flag | [Lesson 9](09_prefill_decode_kv_cache.md) phase |
|---|---|---|
| `pp N` — prompt processing | `-p N` | Prefill |
| `tg N` — text generation | `-n N` | Decode |

Run both, on the CPU and fully offloaded, in one command. The first run
downloads about 0.4 GB:

```powershell
llama-bench -hf Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M -p 512 -n 128 -ngl 0,99
```

**Example shape** (placeholder values):

```text
| model   |   size | params | backend | ngl | test  |          t/s |
| ------- | -----: | -----: | ------- | --: | ----- | -----------: |
| <model> | <size> | <n> M  | <list>  |   0 | pp512 | <pp> ± <sd>  |
| <model> | <size> | <n> M  | <list>  |   0 | tg128 | <tg> ± <sd>  |
| <model> | <size> | <n> M  | <list>  |  99 | pp512 | <pp> ± <sd>  |
| <model> | <size> | <n> M  | <list>  |  99 | tg128 | <tg> ± <sd>  |
```

Read it:

- **Each row is one phase on one placement.** `t/s` means prompt tokens per
  second for `pp`, generated tokens per second for `tg`.
- **`± <sd>`** is the standard deviation over repetitions (5 by default).
  llama-bench already applies [Lesson 9](09_prefill_decode_kv_cache.md)'s "repeat and summarize" rule.
- llama-bench excludes tokenization and sampling. Its numbers are engine-only.

Now add context depth. `-d 4096` fills the KV cache with 4,096 tokens before
each test:

```powershell
llama-bench -hf Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M -p 512 -n 128 -ngl 0,99 -d 0,4096
```

Compare `tg128` at depth 0 and depth 4096. [Lesson 9](09_prefill_decode_kv_cache.md) predicts that decode
slows as the cache grows.

## Step 2: Start the server and read its log

Start llama-server on the CPU only. `--log-file` saves the log while it still prints to the window:

```powershell
llama-server -hf Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M -ngl 0 -c 4096 --host 127.0.0.1 --port 8080 --log-file results\llama-server-cpu.log
```

Leave this window open. In a **second** window, search the log for evidence:

```powershell
Select-String -Path results\llama-server-cpu.log -Pattern 'file type|n_ctx|offloaded|ggml_opencl: device|listening'
```

What to look for:

| Log content | Evidence for |
|---|---|
| `file type = Q4_K - Medium` (or similar) | Quantization actually loaded |
| `n_ctx = 4096` | Context size actually allocated |
| `offloaded <k>/<n> layers to GPU` | Layers placed on the GPU |
| `ggml_opencl: device: 'QUALCOMM Adreno(TM) ...'` | OpenCL device initialized |
| `listening on http://127.0.0.1:8080` | Server ready |

Log wording changes between releases. If a pattern finds nothing, open the log
and look for the same facts.

With `-ngl 0`, expect `offloaded 0/<n> layers to GPU`, or no offload line.

[Lesson 1](01_what_is_inference.md)'s labels apply:

| Claim | Classification | Evidence |
|---|---|---|
| The GPU is present | Observed (OS) | [Lesson 1](01_what_is_inference.md) hardware snapshot |
| The OpenCL backend initialized the Adreno GPU | Runtime-reported | `ggml_opencl: device:` line |
| All layers were placed on the GPU | Runtime-reported | `offloaded <n>/<n> layers to GPU` |
| Every operation ran on the GPU | **Unknown** | Unsupported operations run on the CPU; the log does not list them |
| The backend in the lab record | Configured | `LOCAL_AI_LAB_LLAMA_BACKEND` is set by you |

## Step 3: Run the lab and reconcile the timings

In the second window, point the lab at the server. The adapter reports
`LOCAL_AI_LAB_LLAMA_BACKEND` as **configured** evidence; set it to match the
startup flags:

```powershell
$env:LOCAL_AI_LAB_LLAMA_BASE_URL = "http://127.0.0.1:8080/v1"
$env:LOCAL_AI_LAB_LLAMA_BACKEND = "CPU (-ngl 0)"
python -m local_ai_lab runtimes
python -m local_ai_lab run --runtime llama-cpp --model qwen_0_5b_gguf --workload chat --output results\lesson11.jsonl
```

`runtimes` should report `READY llama-cpp: HTTP 200 from /models`.
[`qwen_0_5b_gguf.yaml`](../configs/models/qwen_0_5b_gguf.yaml) supplies the
model ID; a single-model llama-server answers with the model it loaded.

llama-server includes a `timings` object with its last streamed chunk. The lab
saves it as `server_metrics` in each record. Compare it with what the lab
measured, using
[`reconcile_timings.py`](scripts/reconcile_timings.py):

```powershell
python .\lessons\scripts\reconcile_timings.py results\lesson11.jsonl
```

**Example shape** (placeholder values):

```text
Record 1: llama-cpp / chat (cold)
  Prompt tokens   server prompt_n=<p>  cached cache_n=<c>  client=<p>
  Prefill         server prompt_ms   =   <ms> ms  (<rate> tokens/s)
  First token     client TTFT        =   <ms> ms
  Gap             client - server    =   <ms> ms  (outside prefill)
  Decode          server             = <n> tokens in <ms> ms  (<rate> tokens/s)
                  client             = <n> tokens, <rate> tokens/s
  End-to-end      client             =   <ms> ms
```

```mermaid
flowchart LR
    subgraph CLIENT["Client TTFT (lab clock)"]
        direction LR
        H["HTTP request<br/>and parsing"]
        T["Chat template<br/>tokenize"]
        P["Prefill<br/>server prompt_ms"]
        S["Sample<br/>first token"]
        R["Stream back"]
        H --> T --> P --> S --> R
    end

    classDef server fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px
    class P server
```

Interpret it:

- **Server `prompt_ms` is pure prefill** on llama.cpp's own clock.
- **Client TTFT is longer.** The gap is everything else: HTTP, templating,
  tokenization, sampling, and streaming. On a local server it is usually small.
  In [Lesson 13](13_local_vs_cloud.md), network time joins it.
- **`cache_n`** counts prompt tokens reused from an earlier request with the
  same prefix. Run the same command again: if `cache_n` is high, the server
  skipped most prefill. That second run is not comparable with the first.
- **Decode rates should agree closely.** A large gap between server and client
  decode rates points to streaming or client overhead.

## Step 4: Offload to the GPU and compare

Stop the server with `Ctrl+C`. Start it again with all layers on the GPU:

```powershell
llama-server -hf Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M -ngl 99 -c 4096 --host 127.0.0.1 --port 8080 --log-file results\llama-server-gpu.log
```

Check the evidence first:

```powershell
Select-String -Path results\llama-server-gpu.log -Pattern 'ggml_opencl: device|offloaded'
```

**From documentation**: example lines from llama.cpp's OpenCL guide, for a different
model:

```text
ggml_opencl: device: 'QUALCOMM Adreno(TM) ...'
load_tensors: offloaded 37/37 layers to GPU
```

Only if both kinds of line appear, record a GPU run:

```powershell
$env:LOCAL_AI_LAB_LLAMA_BACKEND = "OpenCL Adreno (-ngl 99)"
python -m local_ai_lab run --runtime llama-cpp --model qwen_0_5b_gguf --workload chat --output results\lesson11.jsonl
python -m local_ai_lab run --runtime llama-cpp --model qwen_0_5b_gguf --workload long_context --output results\lesson11.jsonl
python .\lessons\scripts\reconcile_timings.py results\lesson11.jsonl
```

Fill in this table from your results:

| | CPU `-ngl 0` | GPU `-ngl 99` |
|---|---:|---:|
| Layers offloaded (log) | | |
| Server prefill tokens/s | | |
| Server decode tokens/s | | |
| Client TTFT | | |
| Client − server gap | | |

## Exercise: predict, then verify

Predict, then check with Steps 1-4. These answers are reasoned from Lessons
5, 6, and 10, not recorded on the reference machine.

1. Moving from `-ngl 0` to `-ngl 99`, which `llama-bench` row should improve
   more: `pp512` or `tg128`?
2. You start the server with `-ngl 12` on this 24-layer model. What new cost
   appears, compared with `-ngl 0` and `-ngl 99`?
3. You change `-ctk f16 -ctv f16` to `-ctk q8_0 -ctv q8_0`. What happens to
   KV-cache memory, and what must you re-check?
4. You send the same long prompt twice. Why might the second TTFT be much
   lower, and how do you prove it?

Reasoned answers:

1. **`pp512`, most likely.** Prefill is parallel matrix work that suits the
   GPU. Decode reads all weights per token, so the gain is smaller and can even
   reverse for a tiny model, as [Lesson 9](09_prefill_decode_kv_cache.md) showed for Foundry Local's variants.
2. **A CPU↔GPU boundary every token**, with copies and synchronization, like
   [Lesson 6](06_execution_providers.md)'s partition boundaries. Partial offload can be slower than either
   extreme.
3. **About half the cache memory**, because 8-bit values replace 16-bit ones.
   Re-check output quality with the workload's correctness checks; cache
   quantization can change answers.
4. **Prompt caching.** The server reuses the matching prefix. The proof is
   `cache_n` in `server_metrics`, printed by `reconcile_timings.py`.

## Common mistakes

### "The server is running, so it uses the GPU"

Only the log shows the backend device and offloaded layer count. A CPU-only
build or `-ngl 0` runs entirely on the CPU and still answers correctly.

### "Q4_K_M of model X equals the ONNX INT4 of model X"

Different format, quantization method, tokenizer packaging, and even context
limit. That is a same-task comparison.

### Comparing a cached and an uncached run

Prompt caching can remove most prefill. Check `cache_n` before comparing TTFT.

### Forgetting the flags

`-c`, `-ngl`, `-b`, `-fa`, and `-ctk` all change results. Save the full command
line with the log.

### Trusting the lab's `backend` field

`LOCAL_AI_LAB_LLAMA_BACKEND` is what **you** typed: configured evidence. The
log is runtime-reported evidence.

## Troubleshooting

### `winget` or the release download is blocked

Download the zip on another network or ask your administrator. llama.cpp is a
single folder; no installer is required.

### `llama-cli --list-devices` shows no GPU

Install the latest Adreno GPU driver, and use an OpenCL or Vulkan ARM64 build.
CPU-only results are still valid for Steps 1-3.

### `runtimes` reports `UNAVAILABLE llama-cpp`

Check that the server window says it is listening, and that
`LOCAL_AI_LAB_LLAMA_BASE_URL` ends in `/v1`.

### `reconcile_timings.py` finds no records

It reads only records that contain llama-server `timings`. Check the
`--output` path used in Step 3.

### `-hf` cannot download the model

Download the `.gguf` file manually and use `-m C:\models\<file>.gguf` instead
of `-hf ...`.

## Completion check

You are ready for [Lesson 13](13_local_vs_cloud.md) when all of the following are true:

- you can draw llama.cpp's stack and map each part to its ONNX-path
  counterpart;
- you can explain what a GGUF file contains and read `Q4_K_M`;
- you can explain `-ngl` and why partial offload adds a boundary;
- you ran `llama-bench` and can say which row measures prefill and which
  measures decode;
- you found the quantization, context, and offload facts in a server log, or
  can explain where they would appear; and
- you can explain the gap between client TTFT and server `prompt_ms`, and what
  `cache_n` means.

Expected conclusion:

> llama.cpp is a complete inference stack built around one GGUF file. Its
> backends and layer offload decide where work runs, and its startup log is the
> evidence for that. The server reports its own prefill and decode timings,
> which I reconcile with client timings before attributing a difference to
> hardware.

[Lesson 13](13_local_vs_cloud.md) compares local paths with cloud inference, where the server's
hardware and runtime are hidden and the network joins the timing.
