# 05 - Memory and data movement

> **Builds on:** Lesson [4](04_cpu_gpu_npu.md) · **You need:** nothing; conceptual · **Time:** about 40 min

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
    class HW,EP here
    class APP,API,RT,MOD dim
```

<details>
<summary><b>Warm-up: three questions from earlier lessons</b> (answer first, then open)</summary>

1. What is the difference between latency and throughput?  
   *Time for one unit of work versus work completed per unit of time.*
2. Why can a GPU's advantage shrink when the batch size drops to 1?  
   *Less parallel work, so launch and synchronization overhead dominate.*
3. Why is peak TOPS not the speed of your model?  
   *It ignores operator support, precision, memory bandwidth, software, and data movement.*

</details>

[Lesson 4](04_cpu_gpu_npu.md) compared processors by the work they do. This lesson follows the data
they work on. A processor can only compute on values that are in memory it can
reach, and moving those values costs time.

The key idea of this lesson is:

> An accelerator's compute capacity cannot help while it is waiting for data.
> Where weights and tensors live, and how often they move, often decides
> performance more than peak compute.

## Goals

By the end of this lesson, you should be able to:

1. trace model data from storage to system memory to accelerator-accessible
   memory;
2. distinguish system memory, dedicated VRAM, physically shared memory, and
   managed unified memory;
3. explain what Windows Task Manager's "Shared GPU memory" means;
4. explain why splitting a model across processors adds copies and
   synchronization; and
5. combine processor and memory facts into a justified starting-device
   hypothesis.

This is a conceptual lesson. It requires no command or model download.

## Memory and data movement

Model execution reads weights and intermediate tensors. Those values must be
available in memory accessible to the selected processor.

```mermaid
flowchart LR
    STORAGE["Model files on storage"]
    HOST["System memory"]
    DEVICE["Accelerator-accessible memory"]
    COMPUTE["GPU or NPU computation"]
    RESULT["Output tensors"]

    STORAGE -->|"model load"| HOST
    HOST -->|"copy, map, or shared access"| DEVICE
    DEVICE --> COMPUTE
    COMPUTE --> RESULT
    RESULT -->|"copy or shared access"| HOST
```

Depending on the platform, CPU and accelerator memory may be physically
separate, shared, or exposed through a unified memory architecture. Even with
shared physical memory, synchronization, layout conversion, and cache movement
can have a cost.

### Four memory terms that are easy to confuse

| Term | Physical arrangement | What software must manage |
|---|---|---|
| **System memory** | RAM primarily used by the CPU and operating system | Allocation, caching, and access by processes |
| **Dedicated GPU memory (VRAM)** | Separate memory physically attached to a discrete GPU | Transfers or mappings between system RAM and VRAM |
| **Physically shared or unified memory** | CPU and integrated accelerators use the same physical memory pool | Device-visible allocations, synchronization, caches, and layouts |
| **Managed or virtual unified memory** | One address-space abstraction can span physically separate memories | The driver/runtime migrates or maps data to the processor that needs it |

These terms describe different properties. A shared address space does not
necessarily mean shared physical memory, and shared physical memory does not
mean that every processor can access every allocation without coordination.

### Discrete GPU memory

Most discrete GPUs, including typical NVIDIA GeForce and RTX add-in GPUs, have
their own VRAM:

```mermaid
flowchart LR
    CPU["CPU"]
    RAM["System RAM"]
    LINK["PCIe or platform interconnect"]
    VRAM["Dedicated GPU memory<br/>VRAM"]
    GPU["Discrete GPU"]

    CPU <--> RAM
    RAM <-->|"copy or mapped transfer"| LINK
    LINK <--> VRAM
    VRAM <--> GPU
```

Keeping weights and intermediate tensors in VRAM avoids repeated transfers.
When a model does not fit, software may move data between RAM and VRAM, reduce
the model or batch size, or place some work on the CPU. Those choices can have a
large performance cost.

### Integrated GPU and NPU memory

Integrated GPUs and NPUs commonly share the system's physical memory pool with
the CPU:

```mermaid
flowchart TB
    MEMORY["Shared physical system memory"]
    CPU["CPU caches and cores"]
    GPU["Integrated GPU caches<br/>and compute units"]
    NPU["NPU on-chip buffers<br/>and compute units"]

    MEMORY <--> CPU
    MEMORY <--> GPU
    MEMORY <--> NPU
```

This can avoid a full copy into separate VRAM, but it is not zero-cost. The CPU,
GPU, and NPU can have different caches, tensor layouts, alignment requirements,
and synchronization rules. They also compete for memory capacity and bandwidth.

The exact architecture varies by product. Do not assume that every NPU shares
memory in the same way or that it can directly consume any CPU allocation.

<details>
<summary><b>Optional deep dive: how NVIDIA systems arrange memory</b> (needed only for
Workload D in the exercise)</summary>

### What NVIDIA "Unified Memory" means

NVIDIA systems use several memory arrangements. They are not simply three
generations in which each new arrangement replaces the previous one. Modern
discrete GPUs still use dedicated VRAM, and CUDA Unified Memory is a software
model that can operate on top of physically separate memory.

#### 1. Discrete GPU with explicit memory placement

Examples include desktop GeForce RTX cards such as the RTX 5090 and PCIe
data-center GPUs such as the H100 PCIe.

The CPU uses system RAM, while the GPU uses physically separate VRAM.
Applications or runtime libraries allocate GPU memory and explicitly transfer
the required weights and tensors.

```mermaid
flowchart LR
    RAM1["System RAM"]
    COPY1["Explicit transfer<br/>over PCIe or interconnect"]
    VRAM1["Dedicated GPU VRAM"]
    GPU1["Discrete GPU"]

    RAM1 --> COPY1 --> VRAM1 --> GPU1
```

Effects:

- **Latency:** an initial or repeated transfer adds latency, but planned copies
  are relatively predictable and can sometimes overlap with computation.
- **Capacity:** the active model data normally needs to fit in VRAM unless the
  application deliberately offloads or streams data.
- **Throughput:** keeping active tensors in VRAM avoids repeated transfers and
  helps the GPU sustain work. Insufficient VRAM can force offloading or smaller
  batches, reducing total work completed per second.

#### 2. CUDA Unified Memory over separate RAM and VRAM

CUDA-capable discrete GPUs can use **CUDA Unified Memory**, also called managed
memory. CPU and GPU code use one managed allocation and a unified virtual
address space, while system RAM and GPU VRAM remain physically separate. The
CUDA driver maps, prefetches, or migrates memory pages to the processor that
needs them.

The same discrete hardware can therefore use explicit placement or the Unified
Memory programming model. Examples include supported GeForce RTX and NVIDIA
data-center GPUs; exact features and behavior depend on the GPU, driver,
operating system, and interconnect.

```mermaid
flowchart LR
    PROGRAM["One managed allocation<br/>one programming view"]
    DRIVER["CUDA driver<br/>mapping and migration"]
    RAM["Physical system RAM"]
    VRAM["Physical GPU VRAM"]

    PROGRAM --> DRIVER
    DRIVER <--> RAM
    DRIVER <--> VRAM
```

Effects:

- **Latency:** first access to a page can trigger migration or a page fault,
  making latency less predictable. Prefetching and access hints can reduce this
  cost.
- **Capacity:** managed allocations can make data sets larger than VRAM easier
  to program, but repeatedly moving active pages between RAM and VRAM can make
  inference much slower.
- **Throughput:** managed memory can perform well while active pages remain near
  the GPU. Frequent migration or eviction consumes interconnect bandwidth,
  reduces work completed per second, and can increase tail latency.

Unified Memory improves programmability and can simplify data access. It does
not remove the physical transfer cost on a typical discrete GPU.

#### 3. Tightly coupled CPU-GPU memory

Some NVIDIA systems connect CPU and GPU memory much more closely. Two important
designs still need to be distinguished:

- **One shared physical memory pool:** NVIDIA Jetson systems, such as Jetson AGX
  Orin, use system-on-chip designs where CPU and integrated GPU share physical
  DRAM. NVIDIA DGX Spark with the GB10 Superchip is another example marketed
  with coherent unified system memory.
- **Coherent access across distinct memory pools:** NVIDIA Grace Hopper systems
  combine Grace CPU LPDDR memory and Hopper GPU HBM. The pools remain
  physically distinct, but a coherent high-bandwidth NVLink-C2C connection
  allows each processor to access the other's memory through one address space.

```mermaid
flowchart TB
    subgraph SHARED["Shared physical pool — Jetson AGX Orin / DGX Spark"]
        MEMORY1["Shared system memory"]
        CPU1["CPU"]
        GPU2["Integrated GPU"]
        MEMORY1 <--> CPU1
        MEMORY1 <--> GPU2
    end

    subgraph COHERENT["Coherent distinct pools — Grace Hopper"]
        CPUMEM["CPU LPDDR memory"]
        LINK2["Coherent NVLink-C2C"]
        GPUMEM["GPU HBM"]
        CPU2["Grace CPU"]
        GPU3["Hopper GPU"]
        CPU2 <--> CPUMEM
        CPUMEM <--> LINK2 <--> GPUMEM
        GPUMEM <--> GPU3
    end
```

Effects:

- **Latency:** avoiding a bulk PCIe copy can reduce transfer overhead. Accessing
  memory attached to the other processor can still be slower than using local
  cache or local high-bandwidth memory.
- **Capacity:** a larger CPU-GPU-visible memory space can accommodate larger
  models, longer contexts, or more resident model data.
- **Throughput:** reduced copy overhead and a larger visible memory space can
  keep the processors supplied with work. Throughput is still limited by local
  and remote memory bandwidth, cache behavior, compute, and runtime scheduling.
- **Placement still matters:** shared or coherent access does not make every
  memory location equally fast. Runtimes can still improve performance by
  placing frequently used tensors near the processor that consumes them.

</details>

More available memory can permit larger batches or more **concurrent** requests,
which may increase throughput. Once compute or memory bandwidth is saturated,
additional concurrency mainly increases queueing, contention, and latency.

On Windows, Task Manager's **Shared GPU memory** usually means system RAM that
Windows can make available to the GPU. It is not the same term as CUDA Unified
Memory, and it does not turn a discrete GPU's VRAM and system RAM into one
physical memory pool.

```mermaid
flowchart LR
    subgraph HOST["Computer"]
        direction TB
        RAM["Physical system RAM"]
        CPUUSE["Used by CPU and applications"]
        SHARE["Portion Windows can make<br/>available to the GPU<br/>Task Manager: Shared GPU memory"]
        RAM --> CPUUSE
        RAM --> SHARE
    end

    LINK["PCIe or platform interconnect"]

    subgraph CARD["Discrete graphics card"]
        direction TB
        VRAM["Physical dedicated VRAM<br/>Task Manager: Dedicated GPU memory"]
        GPU["GPU"]
        VRAM <--> GPU
    end

    SHARE <-->|"GPU accesses system RAM<br/>across the interconnect"| LINK
    LINK <--> GPU

    classDef system fill:#dbeafe,stroke:#2563eb,color:#172554,stroke-width:2px
    classDef shared fill:#fef3c7,stroke:#d97706,color:#451a03,stroke-width:2px
    classDef dedicated fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px
    class RAM,CPUUSE system
    class SHARE shared
    class VRAM,GPU dedicated
```

The yellow box remains part of physical system RAM. Windows reports it as
**shared GPU memory** because the GPU can use it when needed. The green VRAM box
is separate memory physically attached to the graphics card. Accessing shared
GPU memory can be slower than accessing local VRAM because data travels across
the interconnect and competes with other system-memory traffic.

Important memory considerations include:

- whether model weights fit in available memory;
- memory bandwidth while reading weights;
- intermediate activation size;
- KV-cache growth during text generation;
- copies between providers or devices;
- tensor layout and data-type conversion; and
- memory used by concurrent requests.

An accelerator's compute capacity cannot help while it is waiting for data.

## Partitions add copies

When an accelerator cannot run every operation, the runtime splits the model
into parts for different processors. Every boundary between parts is a place
where data moves:

```mermaid
flowchart LR
    N1["Supported ops<br/>accelerator"]
    C1["Copy or<br/>synchronize"]
    N2["Unsupported op<br/>CPU"]
    C2["Copy or<br/>synchronize"]
    N3["Supported ops<br/>accelerator"]

    N1 --> C1 --> N2 --> C2 --> N3

    classDef accel fill:#ffedd5,stroke:#ea580c,color:#431407,stroke-width:2px
    classDef cpu fill:#dbeafe,stroke:#2563eb,color:#172554,stroke-width:2px
    classDef move fill:#e5e7eb,stroke:#4b5563,color:#111827,stroke-width:2px
    class N1,N3 accel
    class N2 cpu
    class C1,C2 move
```

The grey boxes are this lesson's subject: data movement. One unsupported
operation in the middle of a model can cost more in copies than it saves in
compute. [Lesson 6](06_execution_providers.md) shows how ONNX Runtime makes these splits and how to see them.

## The software chain

Physical hardware also needs a complete software path before any data reaches
it:

```mermaid
flowchart LR
    APP["Application"]
    RUNTIME["Runtime or engine"]
    EP["Execution provider or backend"]
    DRIVER["Driver and device runtime"]
    DEVICE["CPU, GPU, or NPU"]

    APP --> RUNTIME --> EP --> DRIVER --> DEVICE
```

A missing or incompatible layer can prevent acceleration even when Windows
detects the device. [Lesson 6](06_execution_providers.md) turns this chain into the course's **evidence
ladder**: which observation proves which link.

## Exercise: choose a starting device

This exercise combines [Lesson 4](04_cpu_gpu_npu.md) (processors) with this lesson (memory). You do
not need to run a command, inspect your computer, or research a hardware
product.

The goal is not to declare a guaranteed winner. The goal is to form a justified
**starting hypothesis** and identify what could make that choice perform poorly.

### Workload A: interactive rules-heavy classifier

- One small request arrives at a time.
- The model uses small tensors and several branches.
- Custom preprocessing and business rules run before and after the model.
- Everything fits in system RAM.
- The priority is low latency for one request.

### Workload B: offline image classification

- The application processes thousands of same-size images.
- It can submit batches of 64 images.
- Most model work is convolution and matrix multiplication.
- Optimized GPU kernels support the complete graph.
- The model and batch fit in dedicated VRAM.
- The priority is images processed per second.

### Workload C: always-on audio detection

- Audio arrives continuously in fixed-size windows.
- The model uses static shapes and INT8 operations.
- Every operation variant is supported by the NPU provider.
- The model fits in shared system memory and the NPU's working buffers.
- The device must remain within a low power budget.

### Workload D: large interactive language model

- One user generates text at a time.
- The weights and growing KV cache exceed the discrete GPU's VRAM.
- CUDA Unified Memory can migrate pages between system RAM and VRAM.
- The prompt length varies.
- The priority is responsive token generation.
- No measured latency or throughput is provided.

### Part 1: complete the worksheet

For each workload, fill in:

| Workload | Best starting candidate | Priority metric | Why it may fit | Main risk or limitation |
|---|---|---|---|---|
| A |  |  |  |  |
| B |  |  |  |  |
| C |  |  |  |  |
| D |  |  |  |  |

Use these rules:

1. Select a device only when the scenario provides enough support.
2. Write **benchmark required** when the information does not justify one
   device.
3. Include memory behavior in every explanation.
4. Do not use peak TOPS as proof of application performance.

### Part 2: explain what changes

Answer each question in one or two sentences:

1. If one operation in Workload C is unsupported by the NPU, what two execution
   outcomes are possible?
2. Why can CUDA Unified Memory allow Workload D to run but still produce poor
   interactive latency?

### Worked answer

| Workload | Best starting candidate | Priority metric | Why it may fit | Main risk or limitation |
|---|---|---|---|---|
| A | CPU | Single-request latency | The CPU handles branches, small tensors, preprocessing, and application rules without an accelerator transfer | A larger or more parallel model could have lower throughput than on an accelerator |
| B | GPU | Images per second | A large batch exposes parallel work, optimized kernels support the graph, and tensors can remain in VRAM | Larger batches or models could exceed VRAM; transfers would reduce throughput |
| C | NPU | Sustained real-time processing within the power budget | Static INT8 work matches the stated NPU support, and the model fits its memory path | A shape, precision, or operation change could cause fallback or failure |
| D | Benchmark required | Interactive latency and tokens per second | The GPU may accelerate supported operations, but the active data exceeds VRAM | Page migration can add stalls and unpredictable latency; CPU, quantization, partial offload, and other configurations require measurement |

Part 2:

1. The runtime can place the unsupported operation on another provider, usually
   the CPU, or it can fail if fallback is disabled or no provider supports it.
2. Unified Memory makes a larger allocation accessible, but page faults,
   migration, and eviction between RAM and VRAM can pause generation. Those
   pauses directly harm interactive token latency.

### What the exercise establishes

Architecture and workload characteristics help narrow the candidates:

```mermaid
flowchart LR
    WORKLOAD["Workload requirements"]
    FIT["Operation, shape,<br/>precision, and memory fit"]
    CANDIDATE["Starting device hypothesis"]
    MEASURE["Correctness and performance measurement"]
    DECISION["Supported device choice"]

    WORKLOAD --> FIT --> CANDIDATE --> MEASURE --> DECISION
```

The exercise supports a starting hypothesis, not a measured performance claim.
Actual device selection still requires a compatible software path and a
controlled benchmark.

## Common mistakes

### "CPU fallback is always bad"

Fallback can make a model run correctly when an accelerator cannot execute an
operation. It becomes a problem when transfers outweigh acceleration or when
the goal is to prove complete accelerator offload.

### "Shared GPU memory means the GPU and CPU share one fast memory"

On a discrete GPU, Task Manager's **Shared GPU memory** is system RAM reached
across the interconnect. It is usually slower for the GPU than its own VRAM.

### "Shared physical memory means no copies"

Integrated GPUs and NPUs can share physical memory with the CPU and still need
synchronization, layout conversion, and cache work.

## Completion check

You are ready for [Lesson 6](06_execution_providers.md) when all of the following are true:

- you can trace model data from storage to the processor that uses it;
- you can distinguish dedicated VRAM, physically shared memory, and managed
  unified memory;
- you can explain what Task Manager's Shared GPU memory is;
- you can explain why partition boundaries add copies and synchronization;
- you completed the four-workload device-selection worksheet; and
- you can explain why the worksheet produces a starting hypothesis rather than
  proof that one device is fastest.

Expected conclusion:

> Model data must reach memory each processor can use, and every move between
> memories or processors costs time. Memory capacity, bandwidth, and the number
> of handoffs narrow the device choice as much as raw compute does.

[Lesson 6](06_execution_providers.md) explains how execution providers connect model operations to these
processors, and how to prove where each operation ran.
