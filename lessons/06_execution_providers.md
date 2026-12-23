# 06 - Execution providers

> **Builds on:** Lessons [3](03_model_formats.md), [4](04_cpu_gpu_npu.md), [5](05_memory_and_data_movement.md) · **You need:** `.venv`; optionally `.venv-winml` and `.venv-qnn` · **Time:** about 60 min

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
    class RT,EP here
    class APP,API,HW,MOD dim
```

<details>
<summary><b>Warm-up: three questions from earlier lessons</b> (answer first, then open)</summary>

1. What is the difference between dedicated VRAM and Task Manager's Shared GPU memory?  
   *VRAM is on the graphics card; shared GPU memory is system RAM the GPU reaches across the interconnect.*
2. Why do partition boundaries cost time?  
   *Data is copied or synchronized between processors at every boundary.*
3. Besides the device, what must exist for acceleration?  
   *A runtime, an EP or backend, and a working driver: the full software chain.*

</details>

Lessons [4](04_cpu_gpu_npu.md) and [5](05_memory_and_data_movement.md) described CPUs, GPUs, NPUs, and the memory between them. A runtime cannot use any of them
without software that knows how to turn model operations into work for that
device.

ONNX Runtime (ORT) uses **execution providers (EPs)** to execute model
operations on different hardware. Each EP identifies the nodes or subgraphs
it supports and executes them using its own kernels or underlying
hardware-specific libraries.

The key idea of this lesson is:

> Requesting an EP is not the same as using it. An EP can be unavailable,
> accepted by the session but assigned no work, or assigned only part of the
> graph. Only placement evidence shows where each operation ran.

## Goals

By the end of this lesson, you should be able to:

1. define an execution provider and place it in the inference software stack;
2. distinguish available, requested, session-registered, and actually used
   providers;
3. explain how provider order and graph partitioning assign nodes to EPs;
4. explain why CPU fallback exists and what it costs;
5. explain what `session.disable_cpu_ep_fallback` does and does not prove;
6. read node placement from an ORT profile;
7. explain why the QNN NPU path favors static-shape, statically quantized QDQ
   models; and
8. decide which evidence supports a claim such as "the model ran on the NPU."

This lesson runs small sample models that ship inside the `onnxruntime`
package. It does not download a model.

## What an execution provider is

An ONNX model is a graph of operator nodes such as `Conv`, `MatMul`, `Add`, and
`Sigmoid` ([Lesson 3](03_model_formats.md)). ORT owns the graph, the session, memory planning, and the
order of execution. It does not contain one universal implementation of every
operator for every device. Instead, it delegates execution to EPs.

```mermaid
flowchart LR
    APP["Application"]
    ORT["ONNX Runtime<br/>session, graph, partitioning"]
    EP1["CPU EP<br/>built-in CPU kernels"]
    EP2["GPU EP<br/>for example DirectML"]
    EP3["NPU EP<br/>for example QNN"]
    LIB1["CPU math libraries"]
    LIB2["GPU driver and API"]
    LIB3["NPU SDK and driver"]
    CPU["CPU"]
    GPU["GPU"]
    NPU["NPU"]

    APP --> ORT
    ORT --> EP1 --> LIB1 --> CPU
    ORT --> EP2 --> LIB2 --> GPU
    ORT --> EP3 --> LIB3 --> NPU

    classDef cpu fill:#dbeafe,stroke:#2563eb,color:#172554,stroke-width:2px
    classDef gpu fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px
    classDef npu fill:#ffedd5,stroke:#ea580c,color:#431407,stroke-width:2px
    class EP1,LIB1,CPU cpu
    class EP2,LIB2,GPU gpu
    class EP3,LIB3,NPU npu
```

An EP has two main responsibilities:

1. **Claim work:** inspect the graph and report which nodes, or groups of
   nodes, it can execute with the model's operator versions, shapes, data
   types, and attributes.
2. **Execute work:** run the claimed nodes, either one kernel per node or by
   compiling a claimed group into one device-specific program.

An EP is not a device. One device can be reached through several EPs, and one
EP can sometimes target more than one device. For example, a Qualcomm NPU is
reached through the QNN EP, while a GPU on the same computer can be reached
through DirectML.

### Execution providers you will encounter

| EP name | Typical target | Notes |
|---|---|---|
| `CPUExecutionProvider` | CPU | Built into every ORT build; the default fallback |
| `DmlExecutionProvider` | DirectX 12 GPU | DirectML; included in Windows ML and DirectML ORT builds |
| `QNNExecutionProvider` | Qualcomm NPU (HTP backend) or CPU/GPU backends | Uses the Qualcomm AI Engine Direct (QNN) SDK |
| `OpenVINOExecutionProvider` | Intel CPU, GPU, or NPU | Uses Intel OpenVINO |
| `VitisAIExecutionProvider` | AMD NPU | Uses the AMD Vitis AI stack |
| `CUDAExecutionProvider`, `TensorrtExecutionProvider` | NVIDIA GPU | Require matching CUDA and TensorRT libraries |
| `AzureExecutionProvider` | Remote Azure endpoint | Not a local device; appears in some standard ORT builds |

Which EPs exist in your Python environment depends on the installed ORT package,
not on the hardware. A CPU-only ORT wheel installed on a computer with an NPU
still lists only CPU-oriented providers. [Lesson 10](10_windows_ml.md) explains how Windows ML
discovers and registers vendor EPs.

## Four questions with four different answers

[Lesson 5](05_memory_and_data_movement.md) previewed the software chain from application to device. EPs
make it concrete. This is the course's **evidence ladder**: each question is
answered by a different API or artifact, and each rung is stronger evidence
than the one above it. Later lessons refer back to this table.

| Question | Evidence | What it establishes |
|---|---|---|
| Does the **device** exist? | OS hardware report ([Lesson 1](01_what_is_inference.md)) | Windows sees the device and its driver |
| Is the EP **available**? | `ort.get_available_providers()` | This ORT build can create the EP |
| Was the EP **requested**? | The `providers=[...]` list or model configuration | The application asked for it |
| Was the EP **registered** in the session? | `session.get_providers()` | Session creation accepted the EP |
| Did the EP **execute nodes**? | Per-node profile or EP-specific logs | Specific nodes ran through that EP |
| Was the device **busy** during the run? | Device telemetry | Activity during the interval, not which nodes |

```mermaid
flowchart LR
    A["Available<br/>get_available_providers"]
    R["Requested<br/>providers list"]
    S["Registered<br/>session.get_providers"]
    U["Used<br/>per-node profile"]

    A --> R --> S --> U

    A -. "missing: ORT warns<br/>and skips the EP" .-> X1["CPU-only session"]
    S -. "EP claims no nodes" .-> X2["Registered but idle"]
    U -. "EP claims some nodes" .-> X3["Partitioned graph"]

    classDef warn fill:#fef3c7,stroke:#d97706,color:#451a03,stroke-width:2px
    class X1,X2,X3 warn
```

Each later stage is stronger evidence than the earlier stages. You will
produce every outcome in the yellow boxes during this lesson.

## Provider order and graph partitioning

When a session is created, ORT passes the graph to EPs in the order of the
`providers` list. Each EP claims nodes that no earlier EP has claimed. Anything
left unclaimed is assigned to the CPU EP.

```mermaid
flowchart TB
    G["Model graph<br/>A → B → C → D"]
    P1["1. First EP in the list<br/>claims A, B, D"]
    P2["2. Next EP in the list<br/>claims nothing left that it supports"]
    P3["3. CPU EP<br/>receives unclaimed C"]
    RESULT["Partitions:<br/>[A, B] on EP 1<br/>[C] on CPU<br/>[D] on EP 1"]

    G --> P1 --> P2 --> P3 --> RESULT
```

Consequences of this rule:

- **Order is priority.** Put the most preferred EP first. Listing CPU first
  means the CPU EP claims everything it supports, which is everything.
- **Partitioning is per node, not per model.** One model can be split across
  several EPs.
- **The partition can be fragmented.** An unsupported node in the middle of a
  graph splits accelerator work into separate partitions.
- **ORT adds copies at boundaries.** When neighboring partitions use different
  memory, ORT inserts copy nodes such as `MemcpyToHost` and `MemcpyFromHost`.
  Those copies are real work with real latency ([Lesson 5](05_memory_and_data_movement.md)).

```mermaid
flowchart LR
    IN["Input"]
    subgraph ACC1["Accelerator partition 1"]
        A["Conv"] --> B["Relu"]
    end
    C1["Copy to CPU memory"]
    subgraph CPUPART["CPU partition"]
        C["Unsupported op"]
    end
    C2["Copy to accelerator memory"]
    subgraph ACC2["Accelerator partition 2"]
        D["MatMul"]
    end
    OUT["Output"]

    IN --> A
    B --> C1 --> C --> C2 --> D --> OUT

    classDef move fill:#e5e7eb,stroke:#4b5563,color:#111827,stroke-width:2px
    class C1,C2 move
    style ACC1 fill:#ffedd5,stroke:#ea580c
    style ACC2 fill:#ffedd5,stroke:#ea580c
    style CPUPART fill:#dbeafe,stroke:#2563eb
```

### Kernel-based and compiling EPs

EPs execute claimed work in one of two broad styles:

| Style | How it executes | How it appears in a profile |
|---|---|---|
| Kernel-based | Runs one registered kernel per ONNX node | One entry per original node, such as `Sigmoid_0` |
| Compiling | Fuses a claimed subgraph into one node and compiles it for the device | One fused node with a provider-chosen name |

The CPU EP is kernel-based. DirectML, QNN, OpenVINO, and TensorRT compile
claimed subgraphs. A compiled node hides the original operators inside it, so a
profile shows *that* the provider ran the subgraph but not each original
operator separately.

Compiling can make session creation much slower than a single inference run.
Some providers, including QNN, can save the compiled result as an **EP context**
model so later sessions load faster. Record load time separately from inference
time.

## CPU fallback

Because the CPU EP takes every unclaimed node, ORT can run most valid models
even when an accelerator supports only part of them. This is **CPU fallback**.

| Fallback helps when | Fallback hurts when |
|---|---|
| The goal is to run the model correctly | The goal is to prove where the model ran |
| Unsupported nodes are cheap | Unsupported nodes are expensive |
| Partition boundaries are few | Many boundaries add copies and synchronization |
| Developers want broad compatibility | A device claim must be qualified |

Fallback is silent by default. A session can register an NPU EP, run
successfully, and still perform most or all of its work on the CPU.

### Disabling CPU fallback

ORT provides a session configuration entry that turns silent fallback into an
error:

```python
options = ort.SessionOptions()
options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
```

With this entry, session creation fails if any node would be assigned to the
CPU EP. The failure happens before inference.

What it proves and does not prove:

| It proves | It does not prove |
|---|---|
| No graph node was assigned to the CPU EP | The model is faster on the accelerator |
| Every node was claimed by a requested non-CPU EP | Outputs are numerically correct |
| The requested EP did not silently disappear | Which hardware block the EP used internally |
|  | That application preprocessing ran on the accelerator |

When more than one non-CPU EP is requested, disabling CPU fallback still allows
nodes to be split among those EPs. Use one non-CPU EP when qualifying a single
device.

## The QNN NPU path

The lab's `onnx_qnn_example` template targets Qualcomm's NPU through
`QNNExecutionProvider` with `backend_type: htp`. **HTP** is the Hexagon Tensor
Processor backend, the NPU path. The QNN EP also has a CPU backend, which is
useful for testing but is not NPU execution.

The HTP path is a specialized accelerator path, so it applies the [Lesson 4](04_cpu_gpu_npu.md)
constraints strictly:

- **Static shapes.** HTP compiles the graph for fixed tensor dimensions. Inputs
  with dynamic dimensions must be fixed before the graph can be compiled.
- **Quantized integer data.** HTP is designed primarily for quantized models,
  such as INT8 or INT16 activations with INT8 weights. FP16 execution depends on
  the HTP generation and provider options, so qualify it explicitly.
- **Supported operator variants.** Every node must use an operator, version,
  shape, and attribute combination that the QNN EP supports.

### Why static QDQ quantization matters

An **INT8** model can store weights as 8-bit integers but still compute in
floating point. The difference is how it handles activations (layer outputs).

| Method | Weights | Activations |
|---|---|---|
| Weight-only | INT8 | Stay in floating point |
| Dynamic | INT8 | Use scales calculated during each inference |
| Static | INT8 | Use scales set beforehand using calibration data |

**Static** means the scales are fixed, not the activations. **QDQ** is how
ONNX marks where to quantize and dequantize values around an operator:

```mermaid
flowchart LR
    Q1["QuantizeLinear<br/>fixed scale, zero point"]
    DQ1["DequantizeLinear"]
    OP["Conv / MatMul"]
    Q2["QuantizeLinear<br/>fixed scale, zero point"]
    DQ2["DequantizeLinear"]

    Q1 --> DQ1 --> OP --> Q2 --> DQ2
```

Fixed scales let QNN compile this pattern into one quantized HTP operation
when the operator is supported and tensor dimensions are fixed.

## Step 0: Prepare your PowerShell environment

Open PowerShell in the `local-ai-inference-lab` folder (the folder containing
`pyproject.toml` and `.venv`). If your terminal is in its parent folder,
`Local-Inference`, enter the lab folder first:

```powershell
Set-Location .\local-ai-inference-lab
```

All commands below assume this working directory. Activate the environment
used in the previous lessons:

```powershell
.\.venv\Scripts\Activate.ps1
```

If the activation script is missing, create the environment first with
`py -3.12 -m venv .venv`, then retry activation.

Confirm that ONNX Runtime and NumPy are importable:

```powershell
python -c "import onnxruntime, numpy; print(onnxruntime.__version__)"
```

If the import fails, install the ONNX extra:

```powershell
python -m pip install -e ".[onnx]"
```

Step 4 optionally uses the Windows ML environment, `.venv-winml`, which provides
an ORT build that includes the DirectML GPU provider. Create it with the
`.venv-winml` commands in the [README](../README.md) if you want to run that
step yourself. The lesson shows recorded output if you do not have it.

## Step 1: List available providers

Run:

```powershell
python -c "import onnxruntime as ort; print(ort.__version__); print(ort.get_available_providers())"
```

**Recorded** with the standard ARM64 ORT package:

```text
1.29.0
['AzureExecutionProvider', 'CPUExecutionProvider']
```

Interpret it:

- the standard PyPI wheel provides CPU execution only;
- `AzureExecutionProvider` calls remote endpoints; it is not a local GPU or NPU;
- the absence of `QNNExecutionProvider` or `DmlExecutionProvider` describes this
  package, not the computer's hardware; and
- your version and list may differ.

Newer ORT versions can also list EP-to-device pairings:

```powershell
python -c "import onnxruntime as ort; print([(d.ep_name, str(d.device.type)) for d in ort.get_ep_devices()])"
```

```text
[('CPUExecutionProvider', 'OrtHardwareDeviceType.CPU')]
```

This shows which device type an available EP reports. It still says nothing
about which nodes will run there.

## Step 2: Read node placement from a profile

The lab provides a small script,
[`lessons/scripts/ep_placement.py`](scripts/ep_placement.py). It:

1. loads a sample model bundled with `onnxruntime`;
2. creates a session with the providers you request;
3. enables ORT profiling and runs inference once with generated input; and
4. prints which provider ran each node, read from the profile.

Run the default `sigmoid` model on the CPU:

```powershell
python .\lessons\scripts\ep_placement.py
```

**Recorded**, versions may differ:

```text
ONNX Runtime version : 1.29.0
Available providers  : ['AzureExecutionProvider', 'CPUExecutionProvider']
Model                : sigmoid.onnx
Requested providers  : ['CPUExecutionProvider']
CPU fallback disabled: False
Session providers    : ['CPUExecutionProvider']

Node placement from the profile:
  Node                         Operator             Provider
  Sigmoid_0                    Sigmoid              CPUExecutionProvider
```

### Understand the sample model and its input

The default model is a single-operation graph, not a trained neural network:

```mermaid
flowchart LR
    GEN["Script: make_feed()<br/>60 synthetic float32 values in [0, 1)<br/>seed = 0"]
    subgraph MODEL["ONNX model: test_sigmoid"]
        X["Input tensor: x<br/>shape [3, 4, 5]"]
        S["Sigmoid operator<br/>y = 1 / (1 + exp(-x))<br/>profile label: Sigmoid_0"]
        Y["Output tensor: y<br/>shape [3, 4, 5]"]
        X --> S --> Y
    end
    GEN --> X
```

`Sigmoid` applies the same formula independently to each of the 60 numbers.
For example, `0.8506242` becomes approximately `0.7006981`. There are no
learned weights, hidden layers, or training steps in this model.

Read the placement row from left to right:

| Column | Example | Meaning |
|---|---|---|
| Node | `Sigmoid_0` | Runtime profile label for the executed node; `_0` distinguishes the label, not a tensor dimension or input value |
| Operator | `Sigmoid` | The computation performed by the node |
| Provider | `CPUExecutionProvider` | The backend that actually executed the node |

There is **no input dataset file**. The script's `make_feed()` reads the input
name and shape from the model and generates a NumPy array in memory. Seed `0`
makes the input reproducible. These synthetic values test execution placement,
not model accuracy.

The model itself is bundled in the active environment under
`Lib\site-packages\onnxruntime\datasets\sigmoid.onnx`. Despite the folder name,
this is a model file, not the input dataset.

### Why the ONNX file looks unreadable in a text editor

ONNX uses binary Protocol Buffers serialization. If you open the model as text,
you may see readable strings such as `Sigmoid` and `test_sigmoid` mixed with
control-character labels such as `SOH`, `STX`, and `DC2`, or replacement
characters. Those represent binary bytes interpreted by the editor, not model
layers, input values, or errors in the file. The editor's line numbers do not
correspond to graph nodes. Do not edit or save the model as text.

To inspect its input and output metadata without installing another package,
run this from the lab folder with the environment activated:

```powershell
@'
import onnxruntime as ort
from onnxruntime.datasets import get_example

path = get_example("sigmoid.onnx")
session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
print("Model:", path)
print("Graph:", session.get_modelmeta().graph_name)
for label, tensors in [("Input", session.get_inputs()), ("Output", session.get_outputs())]:
    for tensor in tensors:
        print(label, tensor.name, tensor.type, tensor.shape)
'@ | python -
```

The graph name is `test_sigmoid`; input `x` and output `y` both have type
`tensor(float)` (float32) and shape `[3, 4, 5]`. This inspects the interface,
not the full internal graph. Use an ONNX-aware graph viewer for arbitrary
models; do not upload private models to third-party services.

### Try a model with several nodes

Now run a model with several nodes:

```powershell
python .\lessons\scripts\ep_placement.py --model logreg_iris
```

```text
Node placement from the profile:
  Node                         Operator             Provider
  LinearClassifier             LinearClassifier     CPUExecutionProvider
  Normalizer                   Normalizer           CPUExecutionProvider
  ZipMap                       ZipMap               CPUExecutionProvider
```

`logreg_iris` is a scikit-learn logistic-regression classifier converted to
ONNX. Its operators come from the `ai.onnx.ml` domain for classical machine
learning, not from the neural-network operators that accelerators usually
target. Remember that detail for Step 4.

The profile is the strongest placement evidence in this lesson. Every row is a
node that executed, with the provider that executed it.

## Step 3: Request a provider that is not available

Request the QNN EP in the standard environment, where it does not exist:

```powershell
python .\lessons\scripts\ep_placement.py --provider QNNExecutionProvider
```

```text
Requested providers  : ['QNNExecutionProvider']
CPU fallback disabled: False
WARNING              : Specified provider 'QNNExecutionProvider' is not in available provider names.Available providers: 'AzureExecutionProvider, CPUExecutionProvider'
Session providers    : ['CPUExecutionProvider']

Node placement from the profile:
  Node                         Operator             Provider
  Sigmoid_0                    Sigmoid              CPUExecutionProvider
```

The application asked only for QNN. ORT issued a warning, created a CPU session,
and ran inference successfully. Without reading the warning or checking
`session.get_providers()`, the application might report an NPU run that never
happened.

This is the first silent-fallback outcome: **requested but unavailable**.

## Step 4: Observe partitioning with a GPU provider

This step uses the Windows ML environment, whose ORT build includes DirectML. If
you do not have `.venv-winml`, read the recorded output.

Run `sigmoid` with DirectML first and CPU second:

```powershell
.\.venv-winml\Scripts\python.exe .\lessons\scripts\ep_placement.py --provider DmlExecutionProvider --provider CPUExecutionProvider
```

```text
ONNX Runtime version : 1.25.2
Available providers  : ['DmlExecutionProvider', 'CPUExecutionProvider']
Requested providers  : ['DmlExecutionProvider', 'CPUExecutionProvider']
Session providers    : ['DmlExecutionProvider', 'CPUExecutionProvider']

Node placement from the profile:
  Node                         Operator             Provider
  DmlFusedNode_0_0             DmlFusedNode_0_0     DmlExecutionProvider
```

DirectML claimed the `Sigmoid` node and compiled it into a fused node. The
original operator name is no longer visible; the provider column is the
evidence.

Now run `logreg_iris` with the same providers:

```powershell
.\.venv-winml\Scripts\python.exe .\lessons\scripts\ep_placement.py --model logreg_iris --provider DmlExecutionProvider --provider CPUExecutionProvider
```

```text
Session providers    : ['DmlExecutionProvider', 'CPUExecutionProvider']

Node placement from the profile:
  Node                         Operator             Provider
  LinearClassifier             LinearClassifier     CPUExecutionProvider
  Normalizer                   Normalizer           CPUExecutionProvider
  ZipMap                       ZipMap               CPUExecutionProvider
```

`session.get_providers()` lists DirectML, yet DirectML executed nothing.
DirectML does not implement these `ai.onnx.ml` operators, so every node fell
back to the CPU.

This is the second silent-fallback outcome: **registered but idle**. A real
model is often between the two extremes, with some nodes on the accelerator and
some on the CPU.

## Step 5: Disable CPU fallback

Repeat both models with only DirectML requested and fallback disabled.

```powershell
.\.venv-winml\Scripts\python.exe .\lessons\scripts\ep_placement.py --provider DmlExecutionProvider --disable-cpu-fallback
```

```text
Requested providers  : ['DmlExecutionProvider']
CPU fallback disabled: True
Session providers    : ['DmlExecutionProvider', 'CPUExecutionProvider']

Node placement from the profile:
  Node                         Operator             Provider
  DmlFusedNode_0_0             DmlFusedNode_0_0     DmlExecutionProvider
```

```powershell
.\.venv-winml\Scripts\python.exe .\lessons\scripts\ep_placement.py --model logreg_iris --provider DmlExecutionProvider --disable-cpu-fallback
```

```text
SESSION CREATION FAILED: [ONNXRuntimeError] : 1 : FAIL : This session contains graph nodes that are assigned to the default CPU EP, but fallback to CPU EP has been explicitly disabled by the user.
```

Interpret the results:

- `sigmoid` passed qualification: every node was claimed by DirectML.
- `logreg_iris` failed at session creation. The failure is the useful result: it
  reports unsupported nodes instead of hiding them.
- In the successful run, `session.get_providers()` still lists
  `CPUExecutionProvider`. ORT keeps the CPU EP registered for internal work even
  when graph nodes cannot be assigned to it. That list is therefore not
  placement evidence.

Finally, try disabling fallback while explicitly requesting only the CPU:

```powershell
python .\lessons\scripts\ep_placement.py --disable-cpu-fallback
```

Recent ORT versions reject this as a contradiction:

```text
SESSION CREATION FAILED: [ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Conflicting session configuration: explicitly added the CPU EP to the session, but also disabled fallback to the CPU EP via session configuration options.
```

When qualifying an accelerator, do not include `CPUExecutionProvider` in the
providers list together with disabled fallback.

## Step 6: Compare the CPU and QNN templates

Display both model templates:

```powershell
Get-Content .\configs\models\onnx_cpu_example.yaml
Get-Content .\configs\models\onnx_qnn_example.yaml
```

The fields that differ are:

```yaml
# onnx_cpu_example.yaml
quantization: fp32
path: C:\models\replace-me.onnx
provider: CPUExecutionProvider
```

```yaml
# onnx_qnn_example.yaml
quantization: int8-qdq
path: C:\models\replace-me.qdq.onnx
provider: QNNExecutionProvider
provider_options:
  backend_type: htp
  disable_cpu_fallback: true
```

The lab's direct ORT adapter,
[`onnx_runtime.py`](../src/local_ai_lab/adapters/onnx_runtime.py), applies
these settings as follows:

| Template field | What the adapter does |
|---|---|
| `provider` | Passes it as the only entry in `providers` |
| `provider_options` | Passes provider settings such as `backend_type` to the EP |
| `disable_cpu_fallback: true` | Removes it from provider options and sets `session.disable_cpu_ep_fallback=1` instead |
| (always) | Enables profiling so node placement can be inspected |
| (always) | Raises an error if the requested provider is missing from `session.get_providers()` |

The last row catches Step 3, **requested but unavailable**. It cannot catch
Step 4, **registered but idle**, because the provider does appear in the
session list. That is why the QNN template also disables CPU fallback, and why
the profile remains the final evidence.

## Step 7: Real NPU execution with QNN EP

Steps 1-5 qualified claims about DirectML (GPU). This step runs the same kind
of check against a real Qualcomm Hexagon NPU, using `QNNExecutionProvider`,
the same provider Step 3 requested in an environment that didn't have it.

This step requires a Windows ARM64 Snapdragon device. Create an isolated
environment and install the QNN package (see the README):

```powershell
py -3.12 -m venv .venv-qnn
.\.venv-qnn\Scripts\python.exe -m pip install -e ".[qnn]"
```

`onnxruntime-qnn` is a **plugin** execution provider: unlike the built-in CPU
and DirectML EPs used so far, it is not statically linked into `onnxruntime`.
`ort.get_available_providers()` will not list it until it is registered, and
`providers=["QNNExecutionProvider"]` silently does nothing until then — a
third silent-fallback shape, this time at the registration step rather than
the node-placement step. The `qnn_placement.py` script handles registration
and then targets a discovered device directly, instead of a provider name
string:

```powershell
.\.venv-qnn\Scripts\python.exe .\lessons\scripts\qnn_placement.py --disable-cpu-fallback
```

**Recorded** from a Snapdragon X2 Elite device:

```text
Discovered OrtEpDevices:
  CPUExecutionProvider   vendor=Microsoft  type=OrtHardwareDeviceType.CPU
  QNNExecutionProvider   vendor=Qualcomm   type=OrtHardwareDeviceType.NPU
  QNNExecutionProvider   vendor=Qualcomm   type=OrtHardwareDeviceType.GPU

Model                : sigmoid.onnx
Requested backend    : htp (NPU)
CPU fallback disabled: True
Session providers    : ['QNNExecutionProvider', 'CPUExecutionProvider']
Session creation succeeded with CPU fallback disabled: every node in this graph was genuinely claimed by the QNN backend above. That is the same disable-fallback proof used for DirectML in Step 5, applied to the real QNN plugin EP.
Output sample        : [0.7006836 0.6542969 0.625    ]
Compare this against the CPU-only run in Step 1/Step 2 (expected ~0.7006981 for the first value). A numeric difference, not just a different provider list, is further evidence that different hardware math actually executed: HTP uses reduced-precision arithmetic even for a float32 graph.
```

The device list is itself evidence rule #2 in action: it reports one NPU and
one GPU device under `QNNExecutionProvider`, from the installed Qualcomm AI
Runtime SDK — proof the devices exist, not proof this model used either one.
The disable-fallback success is the same proof technique from Step 5: since
CPU fallback was impossible, `Sigmoid` could only have run if HTP accepted it.
The slightly different output value (`0.7006836` instead of CPU's
`0.7006981`) is corroborating evidence beyond the provider list: HTP runs
float32 graphs through reduced-precision hardware math, so a real placement
change should also change the numbers slightly, not just the reported
provider.

Now repeat Step 4's `logreg_iris` comparison against the real NPU:

```powershell
.\.venv-qnn\Scripts\python.exe .\lessons\scripts\qnn_placement.py --model logreg_iris --disable-cpu-fallback
```

```text
Model                : logreg_iris.onnx
Requested backend    : htp (NPU)
CPU fallback disabled: True

SESSION CREATION FAILED: [ONNXRuntimeError] : 1 : FAIL : This session contains graph nodes that are assigned to the default CPU EP, but fallback to CPU EP has been explicitly disabled by the user.
With CPU fallback disabled, this failure means at least one node could not be claimed by the requested QNN backend.
```

`ai.onnx.ml` operators (`LinearClassifier`, `Normalizer`, `ZipMap`) aren't
QNN-eligible either, on any backend. With fallback allowed instead, the
session succeeds but is **registered but idle** again:

```powershell
.\.venv-qnn\Scripts\python.exe .\lessons\scripts\qnn_placement.py --model logreg_iris
```

```text
Session providers    : ['QNNExecutionProvider', 'CPUExecutionProvider']
Output sample        : [0 0 0]
```

Same pattern as DirectML in Step 4: `QNNExecutionProvider` is listed, and
nothing ran on it.

## Exercise: predict, then verify

This course is self-paced: instead of grading a hypothetical teammate's
claim, predict the result of each command below, then run it yourself (or
check the recorded output if you don't have a Snapdragon device) and see if
you were right. Each command gives an unambiguous pass/fail answer; there is
no row left to argue about.

For each command: will session creation **succeed** or **fail**, and why?

1. `.\.venv-qnn\Scripts\python.exe .\lessons\scripts\qnn_placement.py --backend-type gpu --disable-cpu-fallback`
2. `.\.venv-qnn\Scripts\python.exe .\lessons\scripts\qnn_placement.py --model mul_1 --disable-cpu-fallback`
3. `.\.venv-qnn\Scripts\python.exe .\lessons\scripts\qnn_placement.py --model logreg_iris --backend-type gpu --disable-cpu-fallback`

**Recorded** answers:

1. **Succeeds.** `Sigmoid` is also QNN-eligible on the GPU (Adreno) backend.
   Its output (`0.7006981`) matches the CPU reference almost exactly — unlike
   HTP, this GPU backend's float32 math doesn't drift. Session providers:
   `['QNNExecutionProvider', 'CPUExecutionProvider']`.
2. **Succeeds.** `mul_1` is a single elementwise `Mul`, QNN-eligible on HTP
   like `Sigmoid`. Output: `[0.85058594 1.2734375  1.5332031]`.
3. **Fails**, the same way HTP did. `ai.onnx.ml` operators aren't
   QNN-eligible on the GPU backend either — the unsupported-operator domain,
   not the backend choice, is what fails both runs.

If your own run disagreed with a recorded answer, that disagreement is itself
useful evidence: compare your `Discovered OrtEpDevices` list and QAIRT/driver
versions against this lesson's reference device before assuming the script is
wrong.

## Troubleshooting

### `No module named numpy` or `No module named onnxruntime`

Install the ONNX extra in the active environment:

```powershell
python -m pip install -e ".[onnx]"
```

### Red `[E:onnxruntime:...]` lines appear before the script output

ORT writes its own error log to the console before raising an exception. The
`SESSION CREATION FAILED` line printed by the script is the same error.

### `Init provider bridge failed` warning in `.venv-winml`

ORT logs this when an optional shared provider library is not loaded. It does
not prevent the DirectML or CPU providers from running.

### My GPU or NPU provider is missing

Check which ORT package is installed in the active environment. The standard
`onnxruntime` wheel does not include DirectML or QNN. Provider packages and
Windows ML provider registration are covered in Lessons [10](10_windows_ml.md) and [11](11_onnx_runtime.md).

### The profile does not show the original operator names

Compiling providers replace a claimed subgraph with one fused node. Use the
provider column for placement. Provider-specific profiling, such as QNN's own
profiling options, can show detail inside the compiled graph.

## Completion check

You are ready for [Lesson 7](07_windows_ai_apis.md) when all of the following are true:

- you ran `ep_placement.py` and read node placement from the profile;
- you can explain the difference between available, requested, registered, and
  used providers;
- you can explain how provider order determines which EP claims each node;
- you can explain why partition boundaries add copies and synchronization;
- you reproduced, or can explain, **requested but unavailable** and
  **registered but idle** fallback;
- you can explain what `session.disable_cpu_ep_fallback` proves and does not
  prove;
- you can explain why the QNN HTP path favors static-shape, statically
  quantized QDQ models; and
- you compared the CPU and QNN templates (Step 6) and predicted the three
  QNN results in the exercise before checking them.

Expected conclusion:

> An execution provider claims graph nodes it supports and executes them on a
> device. Provider lists describe intent and registration, not placement.
> Qualifying a device requires a single accelerator EP, CPU fallback disabled,
> a successful run, a per-node profile, and a correctness check.

Lessons 1-6 built the vocabulary: layers, formats, processors, memory, and
execution providers. [Lesson 7](07_windows_ai_apis.md) starts the tour of real inference paths at the top
of the stack: task-specific Windows AI APIs, where Windows owns the model, the
runtime, and the device.
