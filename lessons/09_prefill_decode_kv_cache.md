# 09 - Prefill, decode, and KV cache

> **Builds on:** Lessons [5](05_memory_and_data_movement.md), [6](06_execution_providers.md), [8](08_foundry_local.md) · **You need:** `.venv`, `.venv-foundry`, the shared model; 0.7 GB for the GPU variant · **Time:** about 60 min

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
    class RT here
    class APP,API,EP,HW,MOD dim
```

<details>
<summary><b>Warm-up: three questions from earlier lessons</b> (answer first, then open)</summary>

1. What is the difference between a Foundry Local alias and a variant?  
   *An alias names a model family; a variant is one build for one EP and device.*
2. What changed in the catalog after EPs were registered?  
   *More variants appeared: NPU and GPU builds became available.*
3. Why does a decode step read memory more than it computes?  
   *It reads every weight to produce one token ([Lesson 5](05_memory_and_data_movement.md)).*

</details>

Most lessons so far treated a model as one call that turns inputs into
outputs, like the sample graphs in [Lesson 6](06_execution_providers.md). A language model is different: it
produces text **one token at a time**, by running the model again and again.
[Lesson 1](01_what_is_inference.md) and [Lesson 8](08_foundry_local.md) ran one as a black box; this lesson opens it up.

That loop has two phases with very different costs:

- **Prefill** reads the whole prompt once.
- **Decode** produces the answer, one token per model run.

The **KV cache** connects the two phases. It stores work from earlier tokens
so each new token does not recompute the past.

The key idea of this lesson is:

> "How fast is this model?" has at least two answers. Time to first token
> mostly measures prefill. Tokens per second after that measures decode.
> A device can win one and lose the other.

## Goals

By the end of this lesson, you should be able to:

1. describe the token loop of a language model;
2. explain what prefill and decode do and why their costs differ;
3. explain what the KV cache stores, why it exists, and what it costs;
4. calculate KV-cache memory from a model's configuration;
5. define model load, TTFT, prefill rate, decode rate, and end-to-end time;
6. measure how prompt length changes TTFT and decode rate on a real model; and
7. explain why the NPU variant of a model ships separate prefill and decode
   graphs.

This lesson runs a NumPy-only demonstration and the 0.5-billion-parameter
model from [Setup](00_setup.md).

## The token loop

A language model never writes a whole answer at once. Each model run predicts
**one** next token. The runtime appends that token and runs the model again.

```mermaid
flowchart LR
    KV[("KV cache")]
    P["Prompt text"]
    T["Tokenizer<br/>text → token IDs"]
    PF["PREFILL<br/>run the model on<br/>all prompt tokens at once"]
    S1["Sample<br/>token 1"]
    DC["DECODE<br/>run the model on<br/>one new token"]
    S2["Sample<br/>next token"]
    STOP{"Stop token or<br/>max tokens?"}
    OUT["Detokenize<br/>token IDs → text"]

    KV ~~~ P
    P --> T --> PF --> S1 --> DC --> S2 --> STOP
    STOP -- "no" --> DC
    STOP -- "yes" --> OUT
    PF -- "writes" --> KV
    DC <-->|"reads all,<br/>writes one"| KV

    classDef prefill fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px
    classDef decode fill:#dbeafe,stroke:#2563eb,color:#172554,stroke-width:2px
    classDef cache fill:#ffedd5,stroke:#ea580c,color:#431407,stroke-width:2px
    class PF,S1 prefill
    class DC,S2 decode
    class KV cache
```

The runtime or orchestration layer owns this loop: Foundry Local Core, ORT
GenAI, llama.cpp, or a cloud service ([Lesson 2](02_api_vs_runtime_vs_engine.md)). Plain ONNX Runtime does not;
it runs one graph call when asked.

### Worked example: one sentence

Prompt: `The capital of France is`. Token IDs and choices below are
illustrative.

| Step | Who acts | What happens |
|---|---|---|
| 1. Tokenize | Orchestrator (e.g. ORT GenAI) | `"The capital of France is"` → `[450, 7483, 315, 9822, 374]` |
| 2. Prefill | Graph executor (e.g. ONNX Runtime) | Runs the model on all 5 tokens; returns **logits** (a score for every vocabulary token) and the first KV cache |
| 3. Sample | Orchestrator | Picks ` Paris` from the logits |
| 4. Decode | Graph executor | Runs the model on ` Paris` plus the cache; returns new logits and an updated cache |
| 5. Repeat | Both | Picks `.`, then a stop token |
| 6. Detokenize | Orchestrator | `[..., Paris, .]` → `"The capital of France is Paris."` |

The graph executor never chooses ` Paris`. It produces scores; the
orchestrator chooses.

### Sampling: how a token is chosen

The model returns logits, not a word. **Sampling** turns them into one token:

| Setting | Effect |
|---|---|
| Greedy, or `temperature: 0` | Always pick the highest score: repeatable |
| `temperature` above 0 | Spread the choice across more tokens: more varied |
| `top_k`, `top_p` | Only consider the top candidates |
| `seed` | Make random choices repeatable |

Sampling settings change both the text and the timing, so comparisons keep
them fixed. The lab's workloads use `temperature: 0.0` and `seed: 42`.

> **Two meanings of "decode."** A **decode step** runs the model for the next
> token. **Detokenizing**, sometimes also called decoding, turns token IDs back
> into text. This lesson always means the first.

## Two phases, two bottlenecks

| | Prefill | Decode |
|---|---|---|
| Input per model run | Every prompt token | One new token |
| Model runs | One (or a few chunks) | One per output token |
| Parallel work | High: many tokens share each weight read | Low: one token per weight read |
| Usual limit | Compute (matrix math) | Memory bandwidth (reading weights and cache) |
| Grows with | Prompt length | Answer length, and context length |
| User feels it as | Wait before the first word | Speed of streaming words |

Why the limits differ ([Lesson 5](05_memory_and_data_movement.md)):

- In **prefill**, the device reads each weight once and applies it to hundreds
  or thousands of tokens. That is large, parallel matrix math, the work GPUs and
  NPUs are built for.
- In **decode**, the device reads **every weight** to produce **one** token.
  Most time is spent moving data from memory, not computing. A faster memory
  path often matters more than more TOPS.

## The KV cache

Attention lets each token look at every earlier token. To do that, the model
computes two vectors per token in every layer: a **Key** (K) and a **Value**
(V).

Earlier tokens never change, so their K and V never change either. The KV cache
keeps them instead of recomputing them.

```mermaid
flowchart TB
    subgraph NO["Without a cache: token 101"]
        direction LR
        N1["Recompute K, V<br/>for tokens 1-100"] --> N2["Compute K, V<br/>for token 101"] --> N3["Attend"]
    end
    subgraph YES["With a KV cache: token 101"]
        direction LR
        C0[("Stored K, V<br/>tokens 1-100")] --> C2["Attend"]
        C1["Compute K, V<br/>for token 101 only"] --> C2
        C1 -- "append" --> C0
    end

    classDef waste fill:#fef3c7,stroke:#d97706,color:#451a03,stroke-width:2px
    classDef cache fill:#ffedd5,stroke:#ea580c,color:#431407,stroke-width:2px
    class N1 waste
    class C0 cache
```

The trade is memory for compute. The cache grows by a fixed amount for every
token in the conversation:

```text
KV bytes per token = 2 (K and V) × layers × KV heads × head size × bytes per value
```

### Calculate it for a real model

The model used in Step 2 ships a `genai_config.json` ([Lesson 3](03_model_formats.md)) containing:

```json
"head_size": 64,
"num_hidden_layers": 24,
"num_key_value_heads": 2
```

| Quantity | FP16 cache (2 bytes) | FP32 cache (4 bytes) |
|---|---:|---:|
| Values per token: 2 × 24 × 2 × 64 | 6,144 | 6,144 |
| Bytes per token | 12 KiB | 24 KiB |
| 4,096-token conversation | 48 MiB | 96 MiB |
| 32,768-token context (model maximum) | 384 MiB | 768 MiB |

The config does not state the cache data type, so the right column choice is
**unknown** until runtime evidence shows it. ([Lesson 11](11_onnx_runtime.md), Step 4 reads the
graph's inputs and finds that this model's CPU variant uses FP32.) Either way,
a full context window can approach the size of this small model's own weights.
Long context costs
memory, not just time.

> `num_key_value_heads` (2) is smaller than `num_attention_heads` (14). Many
> modern models share each K/V head across several query heads to shrink the
> cache. Without that, this cache would be 7 times larger.

## Timing vocabulary

```mermaid
flowchart LR
    L["Model load<br/>read weights,<br/>create sessions"]
    PF["Prefill<br/>whole prompt"]
    F["First token<br/>appears"]
    D["Decode<br/>token 2 … N"]
    E["Last token"]

    L --> PF --> F --> D --> E

    classDef load fill:#e5e7eb,stroke:#4b5563,color:#111827,stroke-width:2px
    classDef prefill fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px
    classDef decode fill:#dbeafe,stroke:#2563eb,color:#172554,stroke-width:2px
    class L load
    class PF,F prefill
    class D,E decode
```

| Term | Measures | Lab field (`TimingMetrics`) |
|---|---|---|
| Model load | Reading and preparing the model, once | `model_load_seconds` |
| TTFT | Request sent → first token received. Mostly prefill | `ttft_seconds` |
| Prefill rate | Prompt tokens ÷ prefill time | `prefill_tokens_per_second` |
| Decode rate | Output tokens ÷ time after the first token | `decode_tokens_per_second` |
| End-to-end | Request sent → last token received | `end_to_end_seconds` |
| Cold start | Load + first request | `cold_start_seconds` |

Two cautions:

- **A streamed chunk is not always a token.** Servers may group tokens or split
  them. Count tokens with the tokenizer or the server's `usage` field.
- **TTFT measured by a client includes everything before the first token**:
  request handling, tokenization, prefill, and network time for remote calls.

## How NPUs handle the two phases

[Lesson 6](06_execution_providers.md) showed that the QNN HTP path needs **static shapes**. Prefill and
decode have different shapes: prefill has many tokens, decode has one. A
compiled NPU graph cannot change shape at runtime.

The NPU variant of the Step 2 model solves this with **two compiled graphs**.
Its `genai_config.json` contains:

```json
"context_ctx":  { "filename": "context_ctx.onnx",  "run_on_token_gen": false },
"iterator_ctx": { "filename": "iterator_ctx.onnx", "run_on_prompt":   false },
"sliding_window": { "window_size": 64 }
```

```mermaid
flowchart LR
    PR["Prompt<br/>e.g. 150 tokens"]
    W["Split into fixed<br/>64-token windows"]
    CTX["context_ctx<br/>prefill graph<br/>static shape: 64 tokens"]
    IT["iterator_ctx<br/>decode graph<br/>static shape: 1 token"]
    KV[("KV cache")]

    PR --> W --> CTX --> KV
    KV <--> IT

    classDef npu fill:#ffedd5,stroke:#ea580c,color:#431407,stroke-width:2px
    class CTX,IT npu
```

- `context_ctx` runs only during prefill; `iterator_ctx` runs only during
  decode.
- Prompts are processed in fixed 64-token windows so the prefill shape never
  changes.
- The folder also contains `context_ctx_qnn.bin`, a precompiled **EP context**
  ([Lesson 6](06_execution_providers.md)) so the graph is not recompiled at every load.

CPU and GPU variants of the same model use one `model.onnx` with dynamic shapes
for both phases.

## Step 0: Prepare your PowerShell environment

This lesson needs `.venv` and `.venv-foundry`, plus the shared model, all
created in [Setup](00_setup.md). Open PowerShell in the `local-ai-inference-lab` folder and
activate `.venv`:

```powershell
.\.venv\Scripts\Activate.ps1
```

Step 2 calls `.venv-foundry` directly. Foundry Local is only the model source
here; you met it in [Lesson 8](08_foundry_local.md).

## Step 1: See the KV cache in a toy model

[`kv_cache_demo.py`](scripts/kv_cache_demo.py) builds one attention layer with
random weights. The outputs are meaningless; only the **amount of work**
matters. It times:

- prefill of the whole prompt;
- decode with a KV cache; and
- decode without a cache, recomputing K and V for every earlier token.

```powershell
python .\lessons\scripts\kv_cache_demo.py
```

**Recorded** (Snapdragon X2 Elite):

```text
Prompt tokens            : 1024
New tokens               : 64
d_model (toy, 1 layer)   : 512

Prefill, whole prompt    :     9.66 ms  (106,023 prompt tokens/s)
Decode WITH KV cache     :    0.767 ms/token  (1,303 tokens/s)
Decode WITHOUT KV cache  :    6.479 ms/token  (154 tokens/s)
Cache speed-up           :      8.4x

KV cache memory (this toy): 4,456,448 bytes for 1088 tokens
```

Read the two rates side by side:

- **Prefill: 106,023 tokens/s. Decode: 1,303 tokens/s.** The same layer
  processes tokens about 80 times faster when it gets them all at once.
- **The cache made decode 8.4 times faster** by skipping recomputation.

Now change only the prompt length:

```powershell
python .\lessons\scripts\kv_cache_demo.py --prompt-tokens 256
python .\lessons\scripts\kv_cache_demo.py --prompt-tokens 4096
```

| Prompt tokens | Prefill | Decode, with cache | Decode, no cache | Cache size |
|---:|---:|---:|---:|---:|
| 256 | 3.23 ms | 0.314 ms/token | 2.644 ms/token | 1.3 MB |
| 1,024 | 9.66 ms | 0.767 ms/token | 6.479 ms/token | 4.5 MB |
| 4,096 | 26.27 ms | 5.503 ms/token | 19.794 ms/token | 17.0 MB |

What changed:

- **Decode got slower even with the cache.** Each new token still reads the
  whole cache to attend to it. A longer conversation means more to read.
- **Cache memory grew linearly** with tokens.
- Your times will differ. The direction of each change should not.

## Step 2: Measure a real model

[`prefill_decode.py`](scripts/prefill_decode.py) loads `qwen2.5-0.5b` through
Foundry Local and asks the **same question** with longer and longer prompts. It
repeats a filler sentence before the question, so only prompt length changes.

Run the CPU variant first. It uses the shared model from [Setup](00_setup.md):

```powershell
.\.venv-foundry\Scripts\python.exe .\lessons\scripts\prefill_decode.py --device CPU
```

**Recorded**:

```text
Model   : qwen2.5-0.5b-instruct-generic-cpu:4
Samples : 3 per prompt (plus 1 discarded warm-up)

Prompt words Prompt tokens  TTFT median  Decode chunks/s
          20            55       0.210s             59.3
         314           447       1.202s             44.4
        1214          1647       9.025s             12.4
        4814          6447      73.228s              6.5
```

Then the GPU variant. Its first run downloads the GPU build (about 0.7 GB):

```powershell
.\.venv-foundry\Scripts\python.exe .\lessons\scripts\prefill_decode.py --device GPU
```

```text
Model   : qwen2.5-0.5b-instruct-generic-gpu:4
Samples : 3 per prompt (plus 1 discarded warm-up)

Prompt words Prompt tokens  TTFT median  Decode chunks/s
          20            55       0.113s             33.4
         314           447       0.422s             28.6
        1214          1647       1.448s             16.2
        4814          6447       7.769s             13.5
```

Put the two side by side:

| Prompt tokens | CPU TTFT | GPU TTFT | CPU decode | GPU decode |
|---:|---:|---:|---:|---:|
| 55 | 0.21 s | 0.11 s | **59.3** chunks/s | 33.4 chunks/s |
| 447 | 1.20 s | 0.42 s | **44.4** | 28.6 |
| 1,647 | 9.03 s | **1.45 s** | 12.4 | 16.2 |
| 6,447 | 73.23 s | **7.77 s** | 6.5 | **13.5** |

Interpret it:

- **TTFT is prefill.** It grew from 0.2 s to 73 s on the CPU when only the
  prompt grew. The GPU's parallel hardware made long prefill about 9 times
  faster.
- **Decode is a different race.** With short prompts, the CPU streamed faster
  than the GPU. Each decode step is small, so launch and synchronization
  overhead can outweigh the GPU's parallelism.
- **Long context slows decode on both devices,** as Step 1 predicted: every new
  token reads a larger KV cache.
- **"Which device is faster?" depends on the phase.** A long document with a
  short answer favors fast prefill. A chatbot with short prompts and long
  answers favors fast decode.

### Repeat before you conclude

A second run of the same commands, with 5 samples each, recorded:

| Prompt tokens | CPU TTFT, run 1 | CPU TTFT, run 2 | GPU TTFT, run 1 | GPU TTFT, run 2 |
|---:|---:|---:|---:|---:|
| 55 | 0.210 s | 0.412 s | 0.113 s | 0.113 s |
| 447 | 1.202 s | 2.500 s | 0.422 s | 0.336 s |
| 6,447 | 73.228 s | 57.594 s | 7.769 s | 6.651 s |

The CPU numbers varied by about 2 times between runs. Other processes,
power state, and temperature compete for the same CPU. The direction of every
conclusion above held in both runs; the exact values did not. Report medians,
repeat runs, and record conditions.

## Step 3: Read the lab's timing record

The lab's `ort-genai` adapter runs the **same CPU model files** directly
through ORT GenAI, with no Foundry Local in between. Point it at the model
downloaded in Step 2 with
[`configs/models/qwen_0_5b_cpu.yaml`](../configs/models/qwen_0_5b_cpu.yaml):

```powershell
python -m local_ai_lab run --runtime ort-genai --model qwen_0_5b_cpu --workload chat --output results\lesson06.jsonl
python -m local_ai_lab run --runtime ort-genai --model qwen_0_5b_cpu --workload long_context --output results\lesson06.jsonl
```

Each run appends one JSON record to `results\lesson06.jsonl`. Recorded timing
fields:

| Field | `chat` | `long_context` |
|---|---:|---:|
| `prompt_tokens` | 22 | 124 |
| `output_tokens` | 96 | 24 |
| `model_load_seconds` | 1.128 | 1.071 |
| `prefill_seconds` | 0.041 | 0.225 |
| `ttft_seconds` | 0.042 | 0.226 |
| `prefill_tokens_per_second` | 533 | 550 |
| `decode_tokens_per_second` | 178 | 174 |
| `end_to_end_seconds` | 0.580 | 0.363 |

What to notice:

- **Prefill rate stayed near 540 tokens/s,** so 5.6 times more prompt tokens
  cost 5.5 times more prefill time.
- **Decode rate stayed near 176 tokens/s** at these short context lengths.
- **`long_context` finished sooner** despite a 5.6 times longer prompt, because
  it generated 24 tokens instead of 96. End-to-end time alone hides which
  phase did the work.
- **Model load is separate.** It happens once per session, not per request.

> These numbers are tokens per second, not Step 2's chunks per second, and
> come from a different path. Do not compare them directly with Step 2.

## Exercise: predict, then verify

Predict each result before running it. Use the `chat` workload from Step 3 as
the baseline.

1. You double the prompt length. What happens to `prefill_seconds` and to
   `decode_tokens_per_second`?
2. You double `max_output_tokens` and keep the prompt. What happens to
   `ttft_seconds` and to `end_to_end_seconds`?
3. An application summarizes 20-page documents into three sentences. Another
   is a chat assistant with short questions and long answers. Using Step 2's
   table, which device would you test first for each?
4. A conversation grows to 30,000 tokens. Name two costs that grow, other than
   prefill time.

**Recorded** answers:

1. **Prefill roughly doubles** (Step 3: prefill rate stayed constant).
   **Decode rate stays similar** at short context; it falls only as the
   context becomes long (Steps 1 and 2).
2. **TTFT is unchanged**: the prompt did not change. **End-to-end grows** by
   about the extra tokens divided by the decode rate.
3. **Summarization: GPU first.** The work is mostly prefill, and the GPU
   prefilled long prompts about 9 times faster. **Chat: CPU is a reasonable
   first test** on this machine: it decoded short-context answers faster. Both
   are hypotheses to measure, not rules.
4. **KV-cache memory** (about 350-700 MiB for this model at 30,000 tokens) and
   **per-token decode time**, because each new token reads the whole cache.

## Common mistakes

### "Tokens per second" without a phase

A prefill rate and a decode rate can differ by 100 times. Always say which one.
`total_tokens_per_second` mixes both and is useful only for one fixed
workload.

### Comparing TTFT across different prompts

TTFT is mostly a function of prompt length. Two TTFT values are comparable only
when the prompt and its tokenization are the same.

### Treating streamed chunks as tokens

Step 2 counts chunks because the stream does not report tokens. Label them as
chunks, or count tokens with the tokenizer.

### Assuming the KV cache is free

It saves compute but costs memory that grows with every token in the
conversation. Long context can exhaust memory before it exhausts patience.

### Trusting one run

Step 2's CPU numbers varied by about 2 times between runs. Use medians from
several samples, and keep cold and warm runs separate.

## Troubleshooting

### `prefill_decode.py` fails to download the model

Foundry Local needs network access for its catalog and the first download.
Later runs use the cache. See [Setup](00_setup.md) and [Lesson 8](08_foundry_local.md).

### `run --runtime ort-genai` says the model directory was not found

`qwen_0_5b_cpu.yaml` points at Foundry Local's default cache under
`~\.local_ai_lab`. Complete the model step in [Setup](00_setup.md), or edit `path:` to the
folder that contains `genai_config.json`.

### `Unknown workload 'long-context'`

Workloads are selected by **file name**: use `long_context` (underscore). The
`id` inside the file is `long-context`.

### The 6,447-token prompt is very slow on the CPU

That is the result. Stop it with `Ctrl+C`, or pass fewer sizes:
`--repeats 1 50 200`.

## Completion check

You are ready for [Lesson 10](10_windows_ml.md) when all of the following are true:

- you can draw the token loop and mark where prefill, decode, and the KV cache
  appear;
- you can explain why prefill is usually compute-bound and decode is usually
  memory-bound;
- you calculated KV-cache size per token from `genai_config.json` values;
- you ran, or read, Steps 1-3 and can explain why TTFT grew with the prompt;
- you can explain why decode slows as context grows, even with a cache;
- you can name the lab's timing fields and which phase each measures; and
- you can explain why the NPU variant ships separate prefill and decode graphs.

Expected conclusion:

> A language model runs once over the whole prompt (prefill), then once per
> output token (decode). The KV cache trades memory for compute so decode does
> not repeat the past. TTFT measures mostly prefill; tokens per second after
> the first token measures decode. Devices can rank differently in each phase,
> so I measure both before choosing.

[Lesson 10](10_windows_ml.md) goes one layer below Foundry Local: Windows ML, the component that
discovered and registered the execution providers [Lesson 8](08_foundry_local.md) used.
