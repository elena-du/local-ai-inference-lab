# 13 - Local vs cloud

> **Builds on:** Lessons [9](09_prefill_decode_kv_cache.md), [12](12_llama_cpp.md) · **You need:** `.venv`, the shared model; optionally a cloud key · **Time:** about 45 min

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
    class APP,API here
    class RT,EP,HW,MOD dim
```

<details>
<summary><b>Warm-up: three questions from earlier lessons</b> (answer first, then open)</summary>

1. Which log lines show that llama.cpp used the GPU?  
   *The OpenCL device line and `offloaded <k>/<n> layers to GPU`.*
2. Why is client TTFT longer than server `prompt_ms`?  
   *It adds HTTP, templating, tokenization, sampling, and streaming.*
3. What does `cache_n` count?  
   *Prompt tokens reused from an earlier request with the same prefix.*

</details>

Lessons 1-12 moved down the stack, from task APIs to tensors, and across
runtimes. This lesson steps back and compares everything with the remaining
option: sending the request to a model in the cloud.

Cloud inference hides almost every layer you studied: runtime, engine,
backend, hardware, and often the model's format and quantization. What you
can still observe is the **request, the response, the clock on your side,
and whatever the server chooses to report**.

The key idea of this lesson is:

> A local-vs-cloud number compares **paths**, not chips. Before you explain a
> difference, separate it into: different model or input, transport,
> server-reported work, and unknowns. Only then propose a cause.

## Goals

By the end of this lesson, you should be able to:

1. list what local and cloud inference each provide and cost;
2. decompose a client-observed cloud latency into its parts;
3. run a local baseline with medians and correctness checks;
4. add a cloud run without exposing credentials;
5. read the lab's `compare` output and its four evidence categories;
6. explain why the same model weights can receive different input; and
7. choose a starting inference path for a scenario, using evidence from the
   whole course.

The local baseline reuses the model from Lessons [8](08_foundry_local.md) and [9](09_prefill_decode_kv_cache.md). The cloud step is
optional and needs your own OpenAI-compatible endpoint and key.

## What each side gives you

| | Local (Lessons 6-12) | Cloud |
|---|---|---|
| Works offline | Yes, after setup | No |
| Data leaves the device | No | Yes |
| Model size limit | Your memory and device | Provider's hardware |
| Cost model | Hardware you own, energy | Per token or per request |
| Capacity | One device | Elastic, but shared and rate-limited |
| Who updates the model | You (or Windows, [Lesson 7](07_windows_ai_apis.md)) | Provider, sometimes without notice |
| Runtime and device evidence | Profiles, logs, providers | Usually none |
| Latency includes | Load, prefill, decode | Network, queueing, prefill, decode |

Neither column is better in general. [Lesson 7](07_windows_ai_apis.md) showed that even a local path can
hide its model and device; here, the cloud hides them by design.

## Where cloud time goes

```mermaid
flowchart LR
    subgraph CLIENT["Client-observed TTFT"]
        direction LR
        N1["Connect<br/>DNS, TCP, TLS"]
        U["Upload<br/>request"]
        Q["Queue<br/>wait for capacity"]
        P["Prefill<br/>server"]
        S["First token<br/>sampled"]
        N2["Download<br/>first chunk"]
        N1 --> U --> Q --> P --> S --> N2
    end

    classDef net fill:#e5e7eb,stroke:#4b5563,color:#111827,stroke-width:2px
    classDef wait fill:#fef3c7,stroke:#d97706,color:#451a03,stroke-width:2px
    classDef work fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px
    class N1,U,N2 net
    class Q wait
    class P,S work
```

Only the green boxes are model work. [Lesson 12](12_llama_cpp.md) measured the same split
locally: llama-server's `prompt_ms` versus the lab's TTFT. In the cloud, the
grey and yellow boxes are usually larger, vary from minute to minute, and are
rarely reported.

Consequences:

- **TTFT includes the network.** A faster cloud GPU can still lose to a local
  CPU on TTFT for short prompts.
- **Decode speed is mostly server-side,** once streaming starts, but the
  client sees it through the network.
- **Variance is higher.** Queueing depends on other users. Repeat runs, keep
  medians, and record the time of day.

## The lab's four evidence categories

`python -m local_ai_lab compare` and the benchmark report label every
difference with one category:

| Category | Means | Example |
|---|---|---|
| `CONFIGURED` | You chose it | Different model ID, format, or quantization |
| `RUNTIME-REPORTED` | A runtime or server said it | Session providers; generation orchestrator |
| `OBSERVED` | The lab measured or knows it | End-to-end latency; cloud transport present |
| `POSSIBLE EXPLANATION` | A hypothesis | Shown only when nothing else differs |

Read `CONFIGURED` lines first. If the models differ, the comparison is
**same-task**, and a latency gap may be about the model, not the hardware.

## Step 0: Prepare your PowerShell environment

Open PowerShell in the `local-ai-inference-lab` folder and activate `.venv`:

```powershell
.\.venv\Scripts\Activate.ps1
```

The local baseline uses the shared model from [Setup](00_setup.md).

## Step 1: Read the cloud path

```powershell
python -m local_ai_lab explain cloud
```

**Recorded**, shortened:

```text
PATH: OpenAI-compatible cloud inference
Application
  | v
OpenAI-compatible HTTP API
  | v
unknown / runtime-managed
  | v
unknown / runtime-managed
  | v
unknown / runtime-managed
  | v
Provider-managed model artifact

YOU CONTROL
- prompt
- published model identifier
- generation parameters

RUNTIME CONTROLS
- runtime, backend, hardware, batching, caching

MODEL FORMAT: unknown / runtime-managed
ACTUAL EXECUTION DEVICE: unknown / runtime-managed

CAVEATS
- Client-observed latency includes transport and queueing. It is not pure model
compute.
UNAVAILABLE cloud: Set LOCAL_AI_LAB_CLOUD_API_KEY; the endpoint was not
contacted.
```

Compare the `unknown` count with [Lesson 7](07_windows_ai_apis.md)'s Windows AI API: both hide the
runtime, engine, backend, and device. The difference is **where**: on your
device, or on someone else's.

Note the last line: without a key, the lab does not contact the endpoint at
all.

## Step 2: Record a local baseline with medians

[`lesson12_local.yaml`](../configs/benchmarks/lesson12_local.yaml) runs the
local CPU model through ORT GenAI on two workloads: 1 warm-up and 5 samples
each.

```powershell
python -m local_ai_lab benchmark --config lesson12_local
```

The command writes raw samples to `results\lesson12.jsonl` and a report to
`results\lesson12.md`. Recorded report, shortened:

```text
# Inference comparison report

**Comparison kind:** same-task

> Raw samples are authoritative. Cloud client timings include transport. Same-task is not apples-to-apples.

| Runtime | Model | Workload | Samples | E2E median (s) | TTFT median (s) | Correct |
|---|---|---|---:|---:|---:|---:|
| ort-genai | qwen2.5-0.5b-instruct-generic-cpu:4 | chat | 5 | 0.9886782000103267 | 0.07961760000034701 | 5/5 |
| ort-genai | qwen2.5-0.5b-instruct-generic-cpu:4 | structured-json | 5 | 1.6781780000019353 | 0.08273900000494905 | 0/5 |
```

Interpret it:

- **Local TTFT is about 0.08 s.** There is no network; TTFT is prefill plus
  the first decode step ([Lesson 9](09_prefill_decode_kv_cache.md)).
- **`chat` passed 5 of 5 checks. `structured-json` passed 0 of 5.** Fast and
  wrong is not a result to celebrate. Always read the `Correct` column next to
  the timings.

### Why `structured-json` failed

Every sample began with the same text:

```text
 Additionally, the API must be implemented using a function that takes in an input paramet...
```

The model did not answer; it **continued** the prompt as if it were a
document. The lab's `ort-genai` adapter sends the raw prompt text. It does not
wrap it in the model's **chat template**, the special markers that tell an
instruction-tuned model "this is a user message; answer it".

Foundry Local ([Lesson 8](08_foundry_local.md)) and llama-server ([Lesson 12](12_llama_cpp.md)) apply the chat template
from the model's files before tokenizing. So:

```mermaid
flowchart LR
    W["Same model weights<br/>qwen2.5-0.5b CPU variant"]
    A["Direct ORT GenAI adapter<br/>raw prompt text"]
    B["Foundry Local / llama-server<br/>chat template applied"]
    A --> W
    B --> W
    A -.-> R1["Continues the text"]
    B -.-> R2["Answers the request"]

    classDef bad fill:#fef3c7,stroke:#d97706,color:#451a03,stroke-width:2px
    classDef good fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px
    class R1 bad
    class R2 good
```

**Same model, different input.** Even with identical weights, a comparison is
not same-model unless the tokens fed to the model match. Record how each path
formats prompts.

## Step 3: Add a cloud run (optional)

You need an OpenAI-compatible endpoint, a model or deployment name, and a key.

First, describe the model in
[`configs/models/cloud_example.yaml`](../configs/models/cloud_example.yaml).
Replace `id` with the provider's model or deployment name. The record then
documents which model you called.

Set the endpoint and key **for this PowerShell session only**. `Read-Host`
keeps the key out of your command history:

```powershell
$env:LOCAL_AI_LAB_CLOUD_BASE_URL = "https://<your-endpoint>/v1"
$env:LOCAL_AI_LAB_CLOUD_API_KEY = Read-Host "API key"
python -m local_ai_lab runtimes
```

Never put the key in a YAML file, a script, or `results\`. The lab does not
read `.env` files on purpose.

Run the same workload as the local baseline, three times, into the same file:

```powershell
1..3 | ForEach-Object { python -m local_ai_lab run --runtime cloud --model cloud_example --workload chat --output results\lesson12.jsonl }
```

Each cloud record contains:

| Field | Value | Evidence kind |
|---|---|---|
| `timing.ttft_seconds` | Client clock, includes network | Observed |
| `usage.prompt_tokens`, `usage.completion_tokens` | Server's token counts | Runtime-reported |
| `evidence: developer_api` | Your base URL | Configured |
| `evidence: execution_device` | `unknown / runtime-managed` | Runtime-reported |
| `warnings` | `Client timing includes network transport.` | — |

`run` records one cold sample per call. For a fair median, compare the cloud
samples with each other first: how much do they vary?

## Step 4: Compare and classify

```powershell
python -m local_ai_lab compare ort-genai cloud --input results\lesson12.jsonl
```

Without a cloud record, the command stops with a clear message, recorded:

```text
Invalid value: No result for cloud in results\lesson12.jsonl
```

With a cloud record, the output has this shape (placeholders, not
measurements):

```text
──────────────────────── ort-genai vs cloud ────────────────────────
CONFIGURED: Different model: qwen2.5-0.5b-instruct-generic-cpu:4 vs <cloud model id>
  The model difference may affect compute, memory, and output quality.
CONFIGURED: Different model format: ONNX GenAI directory (Foundry Local catalog) vs provider-managed
  The model format difference may affect compute, memory, and output quality.
CONFIGURED: Different quantization: catalog-managed; see genai_config.json vs unknown
  The quantization difference may affect compute, memory, and output quality.
RUNTIME-REPORTED: execution_device: None vs unknown / runtime-managed
  Different providers or devices can change operator coverage, transfer overhead, and throughput.
RUNTIME-REPORTED: generation_orchestrator: ONNX Runtime GenAI vs None
  Different providers or devices can change operator coverage, transfer overhead, and throughput.
OBSERVED: At least one path uses cloud transport.
  Client-observed cloud latency includes network, queueing, and service overhead.
OBSERVED: End-to-end latency: <local>s vs <cloud>s
  The measurements differ; use the configured and runtime-reported facts above before attributing a cause.
```

`compare` uses the **latest** record for each runtime, so it compares one
sample with one sample. Use it to list differences, and the benchmark report or
raw samples for numbers.

Now classify the comparison with this worksheet:

| Question | Your answer |
|---|---|
| Same model and quantization? | Usually **no** → same-task |
| Same prompt tokens? (chat template, Step 2) | Check `usage.prompt_tokens` vs `timing.prompt_tokens` |
| Did both pass the correctness checks? | `correctness` in each record |
| How much of cloud TTFT is network and queueing? | **Unknown** unless the provider reports server timing |
| Which device ran the cloud request? | **Unknown** |
| What would make this a same-model comparison? | Same weights, quantization, template, and settings on both sides |

## Exercise: choose a starting path

For each scenario, choose the path to **test first**, and the evidence you
would collect before committing. Use the whole course.

1. A note-taking app must summarize meeting notes on a plane, with no network,
   on Copilot+ PCs only. The developer wants minimal setup.
2. A Windows app ships its own fine-tuned image classifier as ONNX and must
   use the NPU, GPU, or CPU of whatever device it lands on.
3. A developer tool runs a 0.5-billion-parameter chat model locally and wants
   to try several models quickly by name.
4. A research script needs the same quantized GGUF model on Windows, Linux, and
   macOS.
5. A support chatbot needs a model far larger than any laptop can hold, and
   must handle traffic spikes.

Reasoned answers:

| # | Start with | Lessons | Evidence before committing |
|---|---|---|---|
| 1 | Windows AI API (text task) | 7 | `GetReadyState` on target devices; model replacement plan; fallback for every non-`Ready` state |
| 2 | Windows ML | 6, 10, 11 | EP lifecycle per device; fallback disabled or profile; per-device correctness |
| 3 | Foundry Local | 8, 9 | Variant ID per device; TTFT and decode medians; correctness |
| 4 | llama.cpp | 3, 12 | Startup log (quantization, offload, context); `llama-bench` pp/tg per OS |
| 5 | Cloud | 13 | Client TTFT distribution, cost per request, rate limits, data policy |

None of these is final. Each is a hypothesis that the listed evidence confirms
or rejects. The living version of this guide, updated each quarter, is
[CURRENT_STATE](CURRENT_STATE.md).

## Common mistakes

### "The cloud GPU is faster, so the cloud wins"

The client sees network and queueing too. For short prompts, local TTFT can
win even on a CPU.

### Comparing two models and calling it a hardware result

Read the `CONFIGURED` lines first. Different models make it same-task.

### Ignoring the `Correct` column

Step 2's `structured-json` was fast and 0/5 correct.

### Assuming identical weights mean identical input

The chat template changes the tokens. Step 2 showed it can change correctness.

### Storing the key with the results

Keys go in session environment variables only. Results files are meant to be
shared.

## Troubleshooting

### `UNAVAILABLE cloud: Set LOCAL_AI_LAB_CLOUD_API_KEY`

The key is set per PowerShell window. Set it again in a new window.

### `HTTP 401` or `HTTP 404` from `/models`

401: wrong key. 404: the base URL is wrong or does not end in `/v1`. Some
providers use a different path for deployments; check their
OpenAI-compatibility documentation.

### `compare` says `No result for <runtime>`

Each runtime needs at least one record in the `--input` file. Check that every
`run` used the same `--output` path.

### The benchmark stops with `ort-genai is unavailable`

Install the GenAI extra (Step 0) and check that the model path in
`configs\models\qwen_0_5b_cpu.yaml` exists.

## Completion check

You are ready for the [capstone](99_capstone.md) when all of the following are true:

- you can list what local and cloud inference each provide and cost;
- you can decompose cloud TTFT and name which parts are model work;
- you recorded a local baseline with medians and read its correctness column;
- you can explain why identical weights can still receive different input;
- you ran, or can explain, a cloud comparison and classified each difference
  as configured, runtime-reported, observed, or unknown; and
- you can choose a starting path for a scenario and name the evidence that
  would confirm it.

Expected conclusion:

> Local and cloud inference differ in where the work runs, who controls the
> model, what crosses the network, and what evidence I can see. A single
> latency number mixes model choice, input formatting, transport, queueing, and
> hardware. I separate those first, check correctness next to speed, and
> label what I cannot see as unknown.

The [capstone](99_capstone.md) pulls the whole course into one claim → evidence table and one
end-to-end qualification exercise. For what has changed since these lessons
were recorded, see [CURRENT_STATE](CURRENT_STATE.md) and the [update notes](updates/).
