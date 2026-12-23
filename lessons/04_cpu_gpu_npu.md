# 04 - CPU, GPU, and NPU

> **Builds on:** Lessons [1](01_what_is_inference.md), [3](03_model_formats.md) · **You need:** nothing; conceptual · **Time:** about 40 min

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
    class HW here
    class APP,API,RT,EP,MOD dim
```

<details>
<summary><b>Warm-up: three questions from earlier lessons</b> (answer first, then open)</summary>

1. What is the difference between a model family and a model artifact?  
   *A family is the named model line; an artifact is one exact set of files.*
2. Which runtime consumes a GGUF file?  
   *llama.cpp.*
3. Does an ONNX file guarantee that a model runs on an NPU?  
   *No. The NPU's EP must support its operators, shapes, and data types.*

</details>

CPU, GPU, and NPU describe different kinds of processors. Each can execute
model computations, but they differ in flexibility, parallelism, supported data
types, power use, and software requirements.

No device type is automatically best for every model. The useful question is:

> Which device can execute this model and workload correctly, with the required
> latency, throughput, and power consumption?

The key idea of this lesson is:

> Processors are specialized for different **shapes of work**. A GPU or NPU wins
> only when the work is parallel enough, uses supported operations and number
> formats, and outweighs the cost of handing it over.

## Goals

By the end of this lesson, you should be able to:

1. describe the main architectural strengths of CPUs, GPUs, and NPUs;
2. explain why GPUs and NPUs can support the same operation names but different
   operation variants;
3. explain how parallelism, batching, and tensor shapes affect device fit;
4. explain how numeric precision affects speed and results; and
5. explain latency, throughput, utilization, power, and TOPS without treating
   them as interchangeable.

This is a conceptual lesson. It requires no command or model download.
[Lesson 5](05_memory_and_data_movement.md) adds memory and data movement, then combines both lessons in one
device-selection exercise.

## The three device types

### CPU

A **central processing unit (CPU)** is a general-purpose processor. It is
designed to handle varied instructions, branches, operating-system work, and
application control flow.

Modern CPUs contain multiple cores, vector instructions, caches, and optimized
math libraries. They are often a practical inference choice when:

- the model or workload is small;
- batch size is low;
- startup overhead matters;
- the graph contains unsupported or control-heavy operations;
- portability is more important than maximum accelerator throughput; or
- most request time is spent outside model execution—for example, resizing an
  image, tokenizing text, applying business rules, or formatting the result.

**CPU memory:** The CPU normally reads system memory directly. Small, fast
on-chip caches retain recently used data, while larger model weights and tensors
remain in system RAM. CPU inference does not need to copy tensors to a separate
accelerator, but performance can still be limited by cache misses and system
memory bandwidth.

```mermaid
flowchart LR
    TASKS["Different kinds of work"]

    subgraph CPU["CPU"]
        direction TB
        C1["Core 1<br/>general instructions"]
        C2["Core 2<br/>general instructions"]
        C3["Core 3<br/>general instructions"]
        CACHE["Shared caches and memory access"]
        C1 <--> CACHE
        C2 <--> CACHE
        C3 <--> CACHE
    end

    TASKS --> C1
    TASKS --> C2
    TASKS --> C3
    CACHE --> RESULT["Results"]

    classDef cpu fill:#dbeafe,stroke:#2563eb,color:#172554,stroke-width:2px
    class C1,C2,C3,CACHE cpu
    style CPU fill:#eff6ff,stroke:#2563eb,stroke-width:2px
```

The visual is conceptual, not a literal CPU diagram. A CPU has relatively few
powerful, flexible cores compared with the many simpler parallel units exposed
by accelerator architectures.

### GPU

A **graphics processing unit (GPU)** is designed to perform large amounts of
similar work in parallel. Neural models contain operations such as matrix
multiplication, convolution, activation, normalization, and elementwise tensor
calculations. A GPU can execute many variants of these operations through
programmable parallel kernels. Its backend can select or generate kernels for
many combinations of shapes, data types, layouts, and operation parameters.

GPUs are often effective when:

- the graph contains highly parallel operations;
- tensors are large enough to keep many compute units busy;
- the runtime provides optimized kernels for the model's operations;
- data can remain in GPU-accessible memory across operations; and
- enough work is available to offset dispatch and transfer overhead.

**GPU memory:** A discrete GPU normally has dedicated high-bandwidth memory,
often called VRAM. Model weights and tensors must be copied or made accessible
to that memory before GPU kernels use them. An integrated GPU usually shares the
computer's physical system memory with the CPU, although the runtime still
manages ownership, synchronization, and GPU-visible allocations.

```mermaid
flowchart LR
    TENSOR["Large tensor operation"]

    subgraph GPU["GPU"]
        direction TB
        SPLIT["Divide work into many similar pieces"]
        P1["Parallel units"]
        P2["Parallel units"]
        P3["Parallel units"]
        P4["Parallel units"]
        SPLIT --> P1
        SPLIT --> P2
        SPLIT --> P3
        SPLIT --> P4
    end

    TENSOR --> SPLIT
    P1 --> COMBINE["Combined tensor result"]
    P2 --> COMBINE
    P3 --> COMBINE
    P4 --> COMBINE

    classDef gpu fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px
    class SPLIT,P1,P2,P3,P4 gpu
    style GPU fill:#f0fdf4,stroke:#16a34a,stroke-width:2px
```

A GPU can be underused by a very small workload, frequent synchronization,
unsupported operations, or repeated transfers between CPU and GPU memory.

### NPU

A **neural processing unit (NPU)** is a specialized accelerator designed for
supported neural-network operations, usually with an emphasis on efficient
local inference.

A **neural-network operation** is one computation step in a model graph. An NPU
works on the same general kinds of operations listed for the GPU, including
matrix multiplication, convolution, activation, normalization, and elementwise
tensor calculations. However, it maps only supported variants of those
operations onto its specialized neural-compute paths. A complete model contains
many connected operations, and every operation has specific shapes, data types,
layouts, and parameters.

Some operation names appear in both the GPU and NPU sections because both
devices can perform parts of the same neural model. The difference is not simply
**which operation name** appears in the graph. The difference is the range of
variants each device can execute:

- a GPU is a broadly programmable parallel processor, so its backend can provide
  kernels for many workloads beyond neural inference and for many tensor
  configurations;
- an NPU provides specialized neural-compute paths, so its provider normally
  accepts a narrower set of operation variants, data types, shapes, layouts, and
  combinations; and
- the NPU can be more power-efficient when a graph matches those specialized
  paths, while the GPU can remain usable across a broader range of parallel
  workloads.

For example, both devices may support an operation called `MatMul`, but that
does not imply identical support:

```mermaid
flowchart TB
    OP["Model operation: MatMul"]

    subgraph GPUPATH["GPU path"]
        GK["Programmable GPU kernel"]
        GV["Supports a broad set of<br/>validated shapes and data types"]
        GK --> GV
    end

    subgraph NPUPATH["NPU path"]
        NC["NPU provider checks the exact variant"]
        NM["Supported shape + layout + precision<br/>maps to specialized neural hardware"]
        NF["Unsupported variant<br/>falls back or fails"]
        NC -->|"match"| NM
        NC -->|"no match"| NF
    end

    OP --> GK
    OP --> NC

    classDef gpu fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px
    classDef npu fill:#ffedd5,stroke:#ea580c,color:#431407,stroke-width:2px
    class GK,GV gpu
    class NC,NM,NF npu
```

The operation name is only the starting point. Provider support depends on the
complete operation definition and surrounding graph. An NPU can execute only
the variants that its hardware and software stack support.

NPUs can be effective when:

- the model uses supported operators, tensor shapes, and layouts;
- its data types and quantization match the NPU's optimized paths;
- the runtime has a compatible NPU execution provider or backend;
- enough of the graph can remain on the NPU; and
- power efficiency or sustained local execution matters.

**NPU memory:** PC NPUs are commonly integrated into the processor package and
use system memory for model weights and tensors rather than having large
dedicated memory like a discrete GPU. They also use small, fast on-chip memory
for data being actively processed. The NPU driver and runtime decide how tensors
are allocated, mapped, synchronized, and moved between system memory and those
on-chip buffers.

```mermaid
flowchart LR
    GRAPH["Model graph"]
    CHECK["Check operators,<br/>shapes, and precision"]

    subgraph NPU["NPU"]
        direction TB
        SUPPORTED["Supported neural operations"]
        FIXED["Specialized tensor pipelines"]
        LOCAL["Efficient on-device execution"]
        SUPPORTED --> FIXED --> LOCAL
    end

    FALLBACK["Unsupported work<br/>must fail or run elsewhere"]
    RESULT["Tensor result"]

    GRAPH --> CHECK
    CHECK -->|"supported"| SUPPORTED
    CHECK -->|"unsupported"| FALLBACK
    LOCAL --> RESULT

    classDef npu fill:#ffedd5,stroke:#ea580c,color:#431407,stroke-width:2px
    class SUPPORTED,FIXED,LOCAL npu
    style NPU fill:#fff7ed,stroke:#ea580c,stroke-width:2px
```

An NPU is specialized, not universally faster. A model that does not meet its
operator, shape, layout, or precision requirements may be partitioned across
devices, fall back to the CPU, or fail to load.

## Compare the devices

| Question | CPU | GPU | NPU |
|---|---|---|---|
| What is it designed for? | Many kinds of general computation | Large amounts of parallel computation | Efficient execution of supported neural-model operations |
| How flexible is it? | Most flexible: handles the widest range of work | Flexible for many parallel workloads | Least flexible: accepts a narrower set of neural operations and tensor configurations |
| How does it execute model work? | General instructions and vectorized math libraries | Programmable parallel kernels | Provider maps supported graph regions to specialized neural-compute paths |
| How well does it handle large parallel tensor operations? | Often adequate, but may have lower throughput | Often very strong | Often very strong when the exact operation variant is supported |
| How well does it handle branching or sequential control flow? | Strong | Usually less efficient than CPU | Usually limited |
| Which numeric formats does it support well? | Broad support; performance varies by CPU instructions | Depends on GPU hardware and backend kernels | Usually optimized for selected formats such as FP16 or INT8; exact support varies |
| What memory does it commonly use? | System RAM and CPU caches | Dedicated VRAM on discrete GPUs; shared system memory on integrated GPUs | Commonly shared system memory plus small on-chip buffers |
| What software is required? | Runtime CPU kernels | Compatible GPU backend or EP and driver | Compatible NPU backend or EP and driver |
| What is the main limitation? | May provide lower throughput for large parallel models | Dispatch, transfer, synchronization, and VRAM-capacity costs | Unsupported operations, shapes, layouts, or precision can cause fallback or failure |
| When is it a practical choice? | Broad compatibility, small workloads, and fallback | Models with enough supported parallel work | Qualified models where efficient local inference is important |

These are tendencies, not benchmark results. Actual performance depends on the
specific processor, model, runtime, provider, configuration, and workload.

## One inference request can use several processors

An application can use the CPU for orchestration and preprocessing even when
model operations run on an accelerator. A runtime can also partition a graph
because one device does not support every operation.

```mermaid
flowchart LR
    INPUT["Application input"]
    PRE["CPU<br/>preprocessing and orchestration"]
    COPY1["Transfer or shared-memory handoff"]
    ACCEL["GPU or NPU<br/>supported graph regions"]
    FALLBACK["CPU<br/>unsupported graph regions"]
    COPY2["Transfer or synchronization"]
    POST["CPU<br/>postprocessing"]
    OUTPUT["Application output"]

    INPUT --> PRE --> COPY1 --> ACCEL
    ACCEL -->|"unsupported operation"| FALLBACK
    FALLBACK -->|"resume accelerator work"| ACCEL
    ACCEL --> COPY2 --> POST --> OUTPUT

    classDef cpu fill:#dbeafe,stroke:#2563eb,color:#172554,stroke-width:2px
    classDef accelerator fill:#ffedd5,stroke:#ea580c,color:#431407,stroke-width:2px
    classDef movement fill:#e5e7eb,stroke:#4b5563,color:#111827,stroke-width:2px
    class PRE,FALLBACK,POST cpu
    class ACCEL accelerator
    class COPY1,COPY2 movement
```

The accelerator can still be used even when the CPU is active. The important
questions are:

- which operations ran on each provider;
- how often data moved or execution synchronized;
- whether fallback was expected;
- whether those costs improved or harmed the complete request; and
- whether the result still met correctness requirements.

[Lesson 5](05_memory_and_data_movement.md) explains the transfers between processors, and
[Lesson 6](06_execution_providers.md) shows how a runtime decides which processor gets each operation.

## Parallelism and workload shape

### Latency and throughput

**Latency** is the elapsed time for one unit of work, such as one inference
request or one generated token.

**Throughput** is the amount of work completed per unit of time, such as images
per second, requests per second, or tokens per second.

```mermaid
flowchart TB
    subgraph LATENCY["Latency question"]
        L1["One request starts"] --> L2["Processing"] --> L3["One request finishes"]
    end

    subgraph THROUGHPUT["Throughput question"]
        T1["Request 1"]
        T2["Request 2"]
        T3["Request 3"]
        T4["Request 4"]
        DONE["How many finish in one second?"]
        T1 --> DONE
        T2 --> DONE
        T3 --> DONE
        T4 --> DONE
    end
```

A system can have high throughput but poor single-request latency, or low
latency for one request but limited total throughput. Always state which metric
you measured.

### Batch size

A batch groups multiple inputs into one runtime call. Larger batches can expose
more parallel work and improve throughput, especially on a GPU. They also
increase memory use and can make an individual request wait longer.

Interactive generation commonly uses small batches, while offline image or
embedding workloads may use larger batches. The same device can behave
differently under those workloads.

### Tensor shapes

Tensor dimensions determine how much work is available and whether optimized
kernels apply. Some accelerators prefer or require fixed shapes. Dynamic input
lengths can trigger different kernels, additional compilation, padding, or an
unsupported path.

Record important shapes when comparing devices:

- batch size;
- image dimensions;
- audio duration;
- prompt length;
- context length; and
- generated token count.

## Precision and quantization

Processors support different numeric formats and accelerate them differently.
Common representations include FP32, FP16, BF16, INT8, and lower-bit
quantization schemes.

```mermaid
flowchart LR
    MODEL["Model representation"]
    TYPE["Data type and quantization"]
    KERNEL["Supported optimized kernel?"]
    FAST["Use accelerator path"]
    OTHER["Use another kernel,<br/>provider, or fail"]

    MODEL --> TYPE --> KERNEL
    KERNEL -->|"yes"| FAST
    KERNEL -->|"no"| OTHER
```

Lower precision can reduce model size, memory bandwidth, and compute cost. It
does not guarantee better performance. The runtime still needs compatible
kernels, and conversions or fallback can erase the expected benefit.

Precision can also change numerical results. Performance comparisons should
record the exact representation and verify output correctness. The
[quantization reference](reference_quantization.md) collects every format used in this course.

## Performance terms

### Utilization

Utilization estimates how busy a device was during an interval. It does not
directly measure useful model work. A device can show high utilization because
of another process, inefficient kernels, or data movement.

Conversely, a short request can finish before a low-frequency utilization
sampler captures it. Treat missing telemetry as unavailable evidence, not zero
utilization.

### TOPS and FLOPS

- **FLOPS** describes floating-point operations per second.
- **OPS** describes operations per second under a stated operation definition.
- **TOPS** means trillions of operations per second.

Advertised peak TOPS is a theoretical hardware capability measured under
specific data types and assumptions. It is not tokens per second, requests per
second, or guaranteed application performance.

```mermaid
flowchart LR
    PEAK["Advertised peak capability"]
    SUPPORT["Supported operations and precision"]
    MEMORY["Memory bandwidth and movement"]
    SOFTWARE["Runtime, kernels, and drivers"]
    WORKLOAD["Model shapes and workload"]
    OBSERVED["Observed application performance"]

    PEAK --> OBSERVED
    SUPPORT --> OBSERVED
    MEMORY --> OBSERVED
    SOFTWARE --> OBSERVED
    WORKLOAD --> OBSERVED
```

Peak capability is only one input to observed performance.

### Power and thermals

Processors produce heat and consume power while working. If a processor becomes
too hot or reaches its power limit, the system may reduce its clock speed to
protect the hardware. Clock speed controls how many processing cycles the
processor attempts each second. A lower clock speed means fewer cycles per
second, which reduces heat and power use but usually makes the workload run more
slowly. This slowdown is called **throttling**. A short test may finish before
throttling begins, while a longer test may run more slowly.

For example, a processor may slow from 3.0 GHz to 2.0 GHz when it becomes too
hot.

For repeatable comparisons, record:

- power mode and whether the machine is plugged in;
- warm-up procedure;
- run duration;
- concurrent applications;
- device temperature or throttling when observable; and
- whether samples are cold or warm.

## Exercise: predict, then verify

Predict each answer in one or two sentences, then compare with the answers
below.

1. A GPU classifies images in batches of 64. The application changes to one
   image at a time. Why might the GPU advantage shrink?
2. A ten-second benchmark and a ten-minute benchmark of the same model report
   different throughput. Name one likely cause.
3. A GPU and an NPU both list `MatMul` as supported. Why can they still accept
   different models or perform differently?

Answers:

1. A single image exposes less parallel work. Dispatch and synchronization
   overhead become a larger share of the request, so the CPU can match or beat
   the GPU on latency, depending on the model.
2. **Throttling.** A short run may finish before heat or power limits lower the
   clock speed; a longer run includes the slowdown.
3. The operation name is not the complete operation definition. Support and
   speed also depend on shape, layout, precision, parameters, and the
   provider's kernel.

You will meet all three effects again with measurements: batching and threads
in [Lesson 11](11_onnx_runtime.md), throttling-like run-to-run variance in [Lesson 9](09_prefill_decode_kv_cache.md), and operator
variants in [Lesson 6](06_execution_providers.md).

## Common mistakes

### "Higher TOPS means a faster model"

TOPS is a theoretical operation rate under particular assumptions. Model
throughput also depends on operator support, precision, memory bandwidth,
software, shapes, transfers, and fallback.

### "An NPU is a small GPU"

Both can accelerate parallel tensor work, but they expose different
architectures, supported operations, precision paths, software stacks, and
performance goals.

### "More utilization always means better performance"

Utilization measures activity, not completed useful work. Compare latency,
throughput, correctness, memory, and power under the same workload.

## Completion check

You are ready for [Lesson 5](05_memory_and_data_movement.md) when all of the following are true:

- you can explain the main workload strengths and limitations of CPU, GPU, and
  NPU devices;
- you can explain why a GPU and NPU can support the same operation name but not
  necessarily the same shapes, layouts, precision, or parameters;
- you can explain how batching and shapes change the amount of parallel work;
- you can explain why lower precision is not automatically faster;
- you can distinguish latency, throughput, utilization, and TOPS; and
- you answered the three exercise questions before reading the answers.

Expected conclusion:

> CPU, GPU, and NPU architectures favor different shapes of work. Parallelism,
> supported operations, precision, and power identify promising candidates, but
> controlled measurements are required to select a device.

[Lesson 5](05_memory_and_data_movement.md) follows the data: where weights and tensors live, and what it costs to
move them between processors.
