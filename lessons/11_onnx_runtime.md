# 11 - ONNX Runtime

> **Builds on:** Lessons [6](06_execution_providers.md), [9](09_prefill_decode_kv_cache.md), [10](10_windows_ml.md) · **You need:** `.venv`, the shared model · **Time:** about 45 min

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

1. Name the five stages of the Windows ML EP lifecycle.  
   *Discover, ready, register, list devices, run.*
2. Why must `ensure_ready_async()` run in every process?  
   *Readiness and registration do not persist between processes.*
3. What does ORT GenAI add on top of ONNX Runtime?  
   *Tokenization, the token loop, sampling, and KV-cache handling.*

</details>

Lessons [6](06_execution_providers.md) and [10](10_windows_ml.md) used ONNX Runtime to answer one question: **where** did each
node run? This lesson asks what the session does to your model **before and
during** `run()`, and what each stage costs.

Direct ORT is the lowest-level path in this course. You hand it an ONNX graph
and tensors; it hands back tensors. Everything between those two points is
controlled by **session options**.

The key idea of this lesson is:

> An `InferenceSession` rewrites your graph before it runs it. The graph that
> executes is often smaller than the file you loaded. Read what actually ran
> from the profile, and time creation, the first run, and later runs
> separately.

## Goals

By the end of this lesson, you should be able to:

1. describe the stages of an ORT session from load to warm run;
2. explain the four graph optimization levels and what each can change;
3. read the optimized graph from a profile and confirm the output did not
   change;
4. separate session creation, first-run, and warm-run cost;
5. explain intra-op threads and test whether more threads help;
6. read a model's input and output signature, including symbolic dimensions;
   and
7. explain how a language model's KV cache appears to ORT, and why ORT alone
   has no token loop.

Steps 1-3 build a small model in memory. Step 4 optionally reads the language
model downloaded in [Lesson 9](09_prefill_decode_kv_cache.md) or 8.

## The session lifecycle

```mermaid
flowchart LR
    F["model.onnx"]
    subgraph CREATE["InferenceSession(...) — session creation"]
        direction LR
        L["Load<br/>parse graph"]
        O["Optimize<br/>rewrite graph"]
        P["Partition<br/>assign EPs<br/>(Lesson 6)"]
        M["Plan memory<br/>and kernels"]
        L --> O --> P --> M
    end
    R1["First run()<br/>allocate buffers"]
    RN["Warm run()<br/>reuse everything"]

    F --> L
    M --> R1 --> RN

    classDef create fill:#ffedd5,stroke:#ea580c,color:#431407,stroke-width:2px
    classDef run fill:#dbeafe,stroke:#2563eb,color:#172554,stroke-width:2px
    class L,O,P,M create
    class R1,RN run
```

| Stage | Happens | Pays for |
|---|---|---|
| Session creation | Once per session | Parsing, optimization, EP assignment, compilation for compiling EPs |
| First `run()` | Once per session | Buffer allocation and one-time kernel setup |
| Warm `run()` | Every request | The actual math |

A server creates a session once and runs it many times. A command-line tool
that starts per request pays creation every time. Measure the stage your users
experience.

## Graph optimization levels

ORT rewrites the graph into an equivalent one that is cheaper to run. You
choose how far it goes with `SessionOptions.graph_optimization_level`:

| Level | Option | What it adds | Examples |
|---|---|---|---|
| Disabled | `ORT_DISABLE_ALL` | Nothing; graph runs as loaded | — |
| Basic | `ORT_ENABLE_BASIC` | Semantics-preserving rewrites that work for any EP | Constant folding, removing redundant nodes, simple fusions |
| Extended | `ORT_ENABLE_EXTENDED` | Larger fusions into ORT-specific operators | Fusing an activation into a matrix multiply |
| All | `ORT_ENABLE_ALL` (default) | Layout optimizations | Changing tensor memory layout for CPU convolutions |

Two rules:

- **Optimized ≠ different answer.** A correct rewrite produces the same
  output, within floating-point tolerance.
- **Fewer nodes ≠ fewer operations.** A fused node can do the same math with
  fewer launches and less memory traffic. The gain comes from removing
  overhead, not arithmetic.

## Threads

ORT's CPU EP can split work inside one operator across threads:

| Option | Controls | Default |
|---|---|---|
| `intra_op_num_threads` | Threads used **inside** one operator, such as one large matrix multiply | `0` = ORT chooses |
| `inter_op_num_threads` | Threads running **independent operators** at the same time | Used only with parallel execution mode |

More threads help only when an operator has enough work to split and the
bottleneck is compute. Small tensors, memory bandwidth, or other processes can
make extra threads useless or harmful.

## Step 0: Prepare your PowerShell environment

Open PowerShell in the `local-ai-inference-lab` folder and activate `.venv`:

```powershell
.\.venv\Scripts\Activate.ps1
python -c "import onnxruntime, numpy; print(onnxruntime.__version__)"
```

If the import fails, install the ONNX extra:

```powershell
python -m pip install -e ".[onnx]"
```

## Step 1: Watch the optimizer rewrite a graph

[`ort_session_lab.py`](scripts/ort_session_lab.py) builds a small
multilayer perceptron (MLP) in memory, with no download and no `onnx` package.
Each of its three layers is written the long way:

```mermaid
flowchart LR
    X["x<br/>[batch, 1024]"]
    subgraph LAYER["One layer, as written (× 3)"]
        direction LR
        WT["Wt<br/>constant"] --> T["Transpose"]
        T --> MM["MatMul"]
        MM --> A["Add b"] --> R["Relu"]
    end
    ID["Identity"]
    Y["y"]
    X --> MM
    R --> ID --> Y
```

The `Transpose` acts only on constant weights, so it can be computed once and
stored. `MatMul` + `Add` + `Relu` is a pattern ORT knows how to fuse. Run the
same model at every level:

```powershell
python .\lessons\scripts\ort_session_lab.py optimize
```

**Recorded** (Snapdragon X2 Elite, ORT 1.29.0):

```text
ONNX Runtime 1.29.0 | MLP 3x1024 | batch 64 | CPUExecutionProvider

disabled  13 nodes ran (max diff vs disabled 0.0e+00): Transpose, Transpose, Transpose, MatMul, Add, Relu, MatMul, Add, Relu, MatMul, Add, Relu, Identity
basic      6 nodes ran (max diff vs disabled 0.0e+00): Gemm, Relu, Gemm, Relu, Gemm, Relu
extended   3 nodes ran (max diff vs disabled 0.0e+00): FusedGemm, FusedGemm, FusedGemm
all        3 nodes ran (max diff vs disabled 0.0e+00): FusedGemm, FusedGemm, FusedGemm
```

```mermaid
flowchart LR
    D["Disabled<br/>13 nodes<br/>Transpose · MatMul · Add · Relu<br/>(×3) + Identity"]
    B["Basic<br/>6 nodes<br/>Gemm · Relu (×3)"]
    E["Extended / All<br/>3 nodes<br/>FusedGemm (×3)"]
    D -- "fold constant Transpose<br/>remove Identity<br/>MatMul + Add → Gemm" --> B
    B -- "Gemm + Relu<br/>→ FusedGemm" --> E

    classDef a fill:#e5e7eb,stroke:#4b5563,color:#111827,stroke-width:2px
    classDef b fill:#dbeafe,stroke:#2563eb,color:#172554,stroke-width:2px
    classDef c fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px
    class D a
    class B b
    class E c
```

Interpret it:

- **Basic** folded the constant `Transpose` nodes into the weights, removed
  `Identity`, and merged `MatMul` + `Add` into the standard ONNX `Gemm`.
- **Extended** fused each `Gemm` + `Relu` into `FusedGemm`, an ORT-specific
  operator. A plain ONNX tool would not recognize it.
- **All** changed nothing more here: its layout rewrites target convolutions.
- **The output was identical** at every level (`max diff 0.0e+00`). The graph
  changed; the result did not.
- This is the same profile reading as [Lesson 6](06_execution_providers.md). There it showed **which EP**
  ran each node; here it shows **which nodes** exist after optimization.

> An optimization only applies when the EP supports the result. `FusedGemm` is
> a CPU EP operator. A QNN or DirectML session would apply different rewrites.

## Step 2: Separate creation, first run, and warm runs

```powershell
python .\lessons\scripts\ort_session_lab.py lifecycle
```

**Recorded**, two consecutive runs:

```text
Session creation :    40.42 ms   (load + optimize + assign providers)
First run()      :     4.40 ms   (includes one-time allocation)
Warm run() median:     1.30 ms   (20 runs)

Session creation :    31.79 ms   (load + optimize + assign providers)
First run()      :    16.06 ms   (includes one-time allocation)
Warm run() median:     1.18 ms   (20 runs)
```

| Stage | Run 1 | Run 2 | Relative to warm |
|---|---:|---:|---:|
| Session creation | 40.4 ms | 31.8 ms | about 30 times |
| First run | 4.4 ms | 16.1 ms | 3-14 times |
| Warm run (median of 20) | 1.30 ms | 1.18 ms | 1 |

What this shows:

- **Creation dominates a single request.** If a tool creates a session per
  request, users pay creation every time.
- **The first run is noisy.** It varied by almost 4 times between runs. Never
  report it as the steady-state speed; [Lesson 9](09_prefill_decode_kv_cache.md)'s warm-up rule exists for this
  reason.
- **Warm runs are stable,** which is why benchmarks report their median.

The lab's `TimingMetrics` keeps these apart: `model_load_seconds`,
`cold_start_seconds`, and `warm_start_seconds`.

## Step 3: Test whether threads help

Predict first: on a 12-core CPU, will 4 threads be about 4 times faster than 1?

```powershell
python .\lessons\scripts\ort_session_lab.py threads
python .\lessons\scripts\ort_session_lab.py threads --width 2048 --batch 512
```

**Recorded**:

```text
ONNX Runtime 1.29.0 | MLP 3x1024 | batch 64 | CPUExecutionProvider

Logical CPUs: 12
intra_op_num_threads=1                median     0.70 ms
intra_op_num_threads=2                median     0.82 ms
intra_op_num_threads=4                median     0.64 ms
intra_op_num_threads=0 (ORT default)  median     0.68 ms
```

```text
Logical CPUs: 12
intra_op_num_threads=1                median    20.59 ms
intra_op_num_threads=2                median    19.74 ms
intra_op_num_threads=4                median    17.35 ms
intra_op_num_threads=0 (ORT default)  median    25.47 ms
```

On this machine, **thread count barely mattered**, even for the larger model
with 32 times more work. Four threads were at most 16% faster than one, and
ORT's default was the slowest in the larger run.

Apply the evidence rules before explaining it:

| Claim | Classification |
|---|---|
| More threads did not speed up this model here | Observed |
| The workload was too small to split | Unlikely for the larger run: it took about 20 ms per call |
| Memory bandwidth, a shared matrix unit, or other processes limited scaling | Possible explanations, not tested |
| More threads never help ORT | Not supported: this is one model on one machine |

The practical lesson: **measure thread settings; do not assume them.** The
default is a reasonable start, not a guaranteed best.

## Step 4: Read a real language model's signature

This step uses the shared model from [Setup](00_setup.md). Load only its graph file:

```powershell
$model = "$env:USERPROFILE\.local_ai_lab\cache\models\Microsoft\qwen2.5-0.5b-instruct-generic-cpu-4\v4\model.onnx"
@"
import onnxruntime as ort
s = ort.InferenceSession(r'$model', providers=['CPUExecutionProvider'])
ins, outs = s.get_inputs(), s.get_outputs()
print(len(ins), 'inputs;', len(outs), 'outputs')
for x in ins[:4] + [ins[-1]]: print('IN ', x.name, x.type, x.shape)
for x in outs[:3] + [outs[-1]]: print('OUT', x.name, x.type, x.shape)
"@ | python -
```

**Recorded**:

```text
50 inputs; 49 outputs
IN  input_ids tensor(int64) ['batch_size', 'sequence_length']
IN  attention_mask tensor(int64) ['batch_size', 'total_sequence_length']
IN  past_key_values.0.key tensor(float) ['batch_size', 2, 'past_sequence_length', 64]
IN  past_key_values.0.value tensor(float) ['batch_size', 2, 'past_sequence_length', 64]
IN  past_key_values.23.value tensor(float) ['batch_size', 2, 'past_sequence_length', 64]
OUT logits tensor(float) ['batch_size', 'sequence_length', 151936]
OUT present.0.key tensor(float) ['batch_size', 2, 'total_sequence_length', 64]
OUT present.0.value tensor(float) ['batch_size', 2, 'total_sequence_length', 64]
OUT present.23.value tensor(float) ['batch_size', 2, 'total_sequence_length', 64]
```

This connects Lessons [3](03_model_formats.md), [6](06_execution_providers.md), and [9](09_prefill_decode_kv_cache.md):

```mermaid
flowchart LR
    subgraph IN["Inputs (50)"]
        direction TB
        I1["input_ids<br/>new tokens"]
        I2["attention_mask"]
        I3["past_key_values.0-23<br/>.key / .value<br/>48 tensors"]
    end
    G["ORT session<br/>one model.onnx<br/>one call = one step"]
    subgraph OUT["Outputs (49)"]
        direction TB
        O1["logits<br/>score per vocabulary token"]
        O2["present.0-23<br/>.key / .value<br/>48 tensors"]
    end
    LOOP["ORT GenAI loop<br/>(not ORT)<br/>sample · append ·<br/>feed present → past"]

    IN --> G --> OUT
    O1 --> LOOP
    O2 --> LOOP
    LOOP -- "next call" --> IN

    classDef ort fill:#dbeafe,stroke:#2563eb,color:#172554,stroke-width:2px
    classDef loop fill:#ffedd5,stroke:#ea580c,color:#431407,stroke-width:2px
    class G ort
    class LOOP loop
```

Read it:

- **The KV cache is ordinary tensors.** ORT receives the past keys and values
  as inputs and returns updated ones as outputs. It does not know they are a
  cache.
- **Shape `[batch, 2, past_len, 64]`** is [Lesson 9](09_prefill_decode_kv_cache.md)'s formula: 2 KV heads × 64
  head size, per layer, per token. 24 layers × K and V = 48 tensors.
- **`tensor(float)`** means this CPU variant stores its cache in FP32. That
  answers [Lesson 9](09_prefill_decode_kv_cache.md)'s open question for this variant: 24 KiB per token.
- **Symbolic dimensions** such as `sequence_length` allow one graph to serve
  both prefill (many tokens) and decode (one token). The NPU variant in Lesson
  8 needed fixed shapes, so it shipped two graphs instead.
- **`logits` are scores, not text.** Choosing a token, appending it, and
  calling the graph again is the token loop. ORT GenAI, Foundry Local Core, or
  your own code must supply it.

This is why the lab's `onnx-runtime` adapter refuses prompts: direct ORT is a
tensor API.

## Session options cheat sheet

| Goal | Option |
|---|---|
| Choose rewrite depth | `options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL` |
| Save the optimized graph to inspect or reuse | `options.optimized_model_filepath = "model.opt.onnx"` |
| Per-node timing and placement | `options.enable_profiling = True`, then `session.end_profiling()` |
| CPU threads | `options.intra_op_num_threads = 4` |
| Forbid silent CPU fallback | `options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")` |
| Choose EPs by name | `InferenceSession(..., providers=[...])` |
| Choose EPs by device | `options.add_provider_for_devices([device], {})` |
| Quieter logs | `ort.set_default_logger_severity(3)` |

## Exercise: predict, then verify

Predict each answer, then check it with the commands in this lesson.

1. You save the `basic`-level graph with `optimized_model_filepath` and load
   it later with optimization disabled. How many nodes run?
2. Which Step 1 level would a non-CPU EP be least likely to use fully, and why?
3. In Step 2, a tool creates a new session for every request. Roughly what
   share of each request's time goes to session creation?
4. In Step 4, how many inputs would a 32-layer model with the same structure
   have?

**Recorded** answers:

1. **6.** The saved file already contains the `basic` rewrites, so loading it
   with optimization disabled runs `Gemm, Relu` × 3. Saving optimized graphs
   offline is a way to cut session-creation time.
2. **Extended.** It fuses into ORT-specific operators such as `FusedGemm`,
   which an accelerator EP may not implement. Basic rewrites stay within
   standard ONNX.
3. **About 65-90%.** Creation took 32-40 ms and the first run 4-16 ms, so
   creation was 66% of the first request in run 2 and 91% in run 1.
   Steady-state speed would be hidden almost completely.
4. **66.** `input_ids` + `attention_mask` + 32 layers × 2 (key and value).

## Common mistakes

### "The graph in my file is the graph that runs"

Step 1 showed 13 nodes become 3. Read the profile, or save the optimized graph.

### "A fused node is a different model"

The output was identical. Fusion changes how the work is scheduled, not what
is computed.

### "My first `run()` shows the model's speed"

It includes one-time setup and varied by almost 4 times. Warm up first.

### "More threads are always faster"

Step 3 showed little or no gain on this machine. Measure.

### "ORT can generate text if I give it a language model"

ORT runs one step and returns logits and updated KV tensors. The token loop
belongs to the layer above.

## Troubleshooting

### `ort_session_lab.py` prints different node lists

Fusion rules change between ORT versions and EPs. Record your ORT version with
your result.

### Step 4 cannot find `model.onnx`

Complete the model step in [Setup](00_setup.md), or change `$model` to your model folder.

### Step 4 is slow to start

Creating a session for an 822 MB model reads and optimizes all of it. That is
Step 2's session-creation cost at a larger scale.

## Completion check

You are ready for [Lesson 12](12_llama_cpp.md) when all of the following are true:

- you can name the stages of session creation and why they are separate from
  `run()`;
- you ran Step 1 and can explain what each optimization level changed, and why
  the output did not change;
- you can explain why creation, first-run, and warm-run times must be reported
  separately;
- you tested thread counts and can classify your result with the evidence
  labels;
- you can read a model's inputs and outputs, including symbolic dimensions; and
- you can explain how the KV cache appears to ORT and who owns the token loop.

Expected conclusion:

> An ORT session loads, rewrites, partitions, and plans a graph before running
> it, so the graph that runs can be much smaller than the file. Session
> creation, the first run, and warm runs have different costs. ORT executes one
> graph call on tensors; for a language model, the KV cache is just input and
> output tensors, and the token loop belongs to a layer above ORT.

[Lesson 12](12_llama_cpp.md) leaves ONNX behind: llama.cpp is a complete LLM engine with its own
model format, its own backends, and its own token loop.
