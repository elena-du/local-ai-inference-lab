# 10 - Windows ML

> **Builds on:** Lessons [6](06_execution_providers.md), [7](07_windows_ai_apis.md), [8](08_foundry_local.md) · **You need:** `.venv-winml` · **Time:** about 40 min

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

1. Which phase does TTFT mostly measure?  
   *Prefill.*
2. What does the KV cache trade?  
   *Memory for compute: it stores keys and values so decode does not recompute them.*
3. Why does the NPU variant ship separate prefill and decode graphs?  
   *The NPU needs static shapes, and the two phases have different shapes.*

</details>

[Lesson 8](08_foundry_local.md) called `download_and_register_eps()` and three execution providers
appeared. This lesson opens that box.

**Windows ML** is Microsoft's Windows-supported distribution of ONNX Runtime,
plus a catalog that installs and updates hardware-specific execution providers
for you. You still bring your own ONNX model and write ordinary ORT code. What
changes is **where the EPs come from**.

The key idea of this lesson is:

> An EP passes through five stages before it does useful work:
> **discovered → ready → registered → device listed → graph executed.**
> Each stage is separate evidence. A device can be listed and still fail to
> run a model.

## Goals

By the end of this lesson, you should be able to:

1. explain what Windows ML adds to ONNX Runtime and what it leaves to you;
2. distinguish included EPs from EPs the catalog downloads on demand;
3. walk an EP through discover, ready, register, list devices, and run;
4. explain why readiness must be ensured in every process;
5. target an EP by **device** rather than by provider name;
6. qualify a device with CPU fallback disabled, as in [Lesson 6](06_execution_providers.md); and
7. record a native provider crash and the version facts needed to explain it.

This lesson uses the sample models bundled with `onnxruntime`. No model is
downloaded.

## What Windows ML adds

```mermaid
flowchart TB
    APP["Your app<br/>your ONNX model, your ORT code"]

    subgraph WINML["Windows ML"]
        direction TB
        ORT["ONNX Runtime<br/>Windows-supported build"]
        INC["Included EPs<br/>CPU · DirectML"]
        CAT["ExecutionProviderCatalog<br/>finds EPs for this hardware"]
    end

    subgraph DL["Downloaded on demand"]
        direction LR
        QNN["QNN<br/>Qualcomm"]
        WGPU["WebGPU<br/>Microsoft"]
        OV["OpenVINO<br/>Intel"]
        VAI["VitisAI<br/>AMD"]
        NV["TensorRT RTX<br/>NVIDIA"]
    end

    APP --> ORT
    ORT --> INC
    CAT --> DL
    DL -- "registered into" --> ORT

    classDef app fill:#dbeafe,stroke:#2563eb,color:#172554,stroke-width:2px
    classDef win fill:#ffedd5,stroke:#ea580c,color:#431407,stroke-width:2px
    classDef ep fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px
    class APP app
    class ORT,INC,CAT win
    class QNN,WGPU,OV,VAI,NV ep
```

| | Direct ORT ([Lesson 6](06_execution_providers.md)) | Windows ML |
|---|---|---|
| ORT build | You install a wheel | Windows-supported build; optionally shared by all apps |
| CPU EP | Included | Included |
| DirectML GPU EP | Only in some builds | Included (Microsoft now labels it legacy) |
| Vendor NPU/GPU EPs | You find, install, and ship them | Catalog downloads and updates them |
| Your ONNX model and session code | You | You |
| Tokenizer, token loop | You, or ORT GenAI | You, or ORT GenAI |

Windows ML is **not** a model catalog and **not** a token loop. Foundry Local
([Lesson 8](08_foundry_local.md)) adds those on top of it.

Downloaded EPs need Windows 11 24H2 (build 26100) or later and a compatible
driver. Each EP documents its own hardware list.

## The EP lifecycle

```mermaid
flowchart LR
    D["1. Discover<br/>catalog lists EPs<br/>for this hardware"]
    R["2. Ready<br/>ensure_ready_async<br/>install or prepare"]
    G["3. Register<br/>register_execution_<br/>provider_library"]
    L["4. Devices<br/>ort.get_ep_devices"]
    X["5. Run<br/>session on one device;<br/>profile or fallback check"]

    D --> R --> G --> L --> X

    D -. "NOT_PRESENT" .-> F1["Not installed"]
    R -. "FAILURE" .-> F2["Could not prepare"]
    X -. "crash or<br/>CPU fallback" .-> F3["Listed, not proven"]

    classDef warn fill:#fef3c7,stroke:#d97706,color:#451a03,stroke-width:2px
    class F1,F2,F3 warn
```

| Stage | API | Answers | Ready states / results |
|---|---|---|---|
| Discover | `ExecutionProviderCatalog.get_default().find_all_providers()` | Which EPs suit this machine? | `READY`, `NOT_READY`, `NOT_PRESENT` |
| Ready | `provider.ensure_ready_async()` | Can this process use it? May download | `SUCCESS`, `FAILURE`, `IN_PROGRESS` |
| Register | `ort.register_execution_provider_library(name, library_path)` | Does ORT in this process know it? | Raises an error on failure |
| Devices | `ort.get_ep_devices()` | Which EP-device pairs can a session target? | List of `OrtEpDevice` |
| Run | `options.add_provider_for_devices([device], {})` + session | Did the graph run? | Output, profile, or failure |

Stages 1-3 are the same check → prepare → use pattern as Windows AI APIs
([Lesson 7](07_windows_ai_apis.md)). Stages 4-5 are [Lesson 6](06_execution_providers.md)'s evidence chain.

### Target a device, not a name

Plugin EPs ([Lesson 6](06_execution_providers.md)'s QNN) are selected through a discovered device:

```python
devices = [d for d in ort.get_ep_devices() if str(d.device.type).endswith("NPU")]
options = ort.SessionOptions()
options.add_provider_for_devices(devices[:1], {})
session = ort.InferenceSession("model.onnx", sess_options=options)
```

One EP can expose several devices. On this machine, the QNN EP lists both an
NPU and a GPU device. A provider **name** alone does not say which you get.

## Step 0: Prepare your PowerShell environment

Open PowerShell in the `local-ai-inference-lab` folder. Windows ML uses its own
environment because it replaces the standard `onnxruntime` wheel:

```powershell
py -3.12 -m venv .venv-winml
.\.venv-winml\Scripts\python.exe -m pip install -e ".[winml]"
```

Skip the first command if `.venv-winml` exists. Use a native Python
distribution, not Microsoft Store Python; on ARM64, use ARM64 Python.

All commands below call `.venv-winml` directly.

## Step 1: Compare the two ORT distributions

```powershell
.\.venv\Scripts\python.exe -m local_ai_lab runtimes
.\.venv-winml\Scripts\python.exe -m local_ai_lab runtimes
```

Relevant lines, recorded:

```text
# .venv
READY onnx-runtime: ONNX Runtime is importable.
  Available EPs: AzureExecutionProvider, CPUExecutionProvider
UNAVAILABLE windows-ml: Install the supported Windows ML Python packages ...

# .venv-winml
READY windows-ml: ONNX Runtime is importable.
  Available EPs: DmlExecutionProvider, CPUExecutionProvider
READY onnx-runtime: ONNX Runtime is importable.
  Available EPs: DmlExecutionProvider, CPUExecutionProvider
```

- The Windows ML build **includes DirectML**. The standard wheel does not.
- Neither list shows QNN. Downloaded EPs appear only after Steps 2-4.
- `.venv-winml` also prints `Init provider bridge failed` once at startup. ORT
  logs this when an optional shared library is missing; it does not stop CPU
  or DirectML ([Lesson 6](06_execution_providers.md), Troubleshooting).

## Step 2: Discover

[`winml_providers.py`](scripts/winml_providers.py) prints each lifecycle stage.
With no options, it stops after discovery and listing devices:

```powershell
.\.venv-winml\Scripts\python.exe .\lessons\scripts\winml_providers.py
```

**Recorded** on the Snapdragon X2 Elite reference machine:

```text
ONNX Runtime version : 1.25.2
Built-in EPs         : ['DmlExecutionProvider', 'CPUExecutionProvider']

1. DISCOVER - Windows ML catalog for this machine:
   WebGpuExecutionProvider    state=NOT_PRESENT
   QNNExecutionProvider       state=NOT_READY

2. READY - skipped (add --ensure-ready)

3. REGISTER - ort.register_execution_provider_library():
   WebGpuExecutionProvider    skipped: NOT_PRESENT
   QNNExecutionProvider       skipped: NOT_READY

4. DEVICES - ort.get_ep_devices():
   CPUExecutionProvider       vendor=Microsoft  type=CPU
   DmlExecutionProvider       vendor=Microsoft  type=GPU

5. RUN - skipped (add --run CPU|GPU|NPU)
```

Interpret it:

- The catalog offered **two** EPs for this hardware: WebGPU and QNN.
- **`NOT_PRESENT`**: the WebGPU EP package is not installed.
- **`NOT_READY`**: the QNN EP package is installed on this machine but not
  prepared for this process.
- **No NPU device is listed.** Without stage 2 and 3, ORT cannot see the NPU.

## Step 3: Ready and register

```powershell
.\.venv-winml\Scripts\python.exe .\lessons\scripts\winml_providers.py --ensure-ready
```

**Recorded**:

```text
1. DISCOVER - Windows ML catalog for this machine:
   WebGpuExecutionProvider    state=NOT_PRESENT
   QNNExecutionProvider       state=NOT_READY

2. READY - ensure_ready_async():
   WebGpuExecutionProvider    FAILURE (Failed to ensure provider ready.)
   QNNExecutionProvider       SUCCESS

3. REGISTER - ort.register_execution_provider_library():
   WebGpuExecutionProvider    skipped: NOT_PRESENT
   QNNExecutionProvider       registered

4. DEVICES - ort.get_ep_devices():
   CPUExecutionProvider       vendor=Microsoft  type=CPU
   DmlExecutionProvider       vendor=Microsoft  type=GPU
   QNNExecutionProvider       vendor=Qualcomm   type=NPU
   QNNExecutionProvider       vendor=Qualcomm   type=GPU
```

Interpret it:

- **QNN became usable in this process:** `SUCCESS`, `registered`, and two new
  devices, an NPU and a GPU.
- **WebGPU failed to become ready.** The reference run had restricted network
  access, so a download failure is the most likely cause; the diagnostic text
  does not say. Record it as `FAILURE`, cause unknown.
- **One provider, two devices.** Step 4 must choose a device, not a name.

Now run Step 2's command again. It prints `QNNExecutionProvider
state=NOT_READY` again. **Readiness is per process.** Every app start must call
`ensure_ready_async()` before registering. When the package is already
installed, this is fast; when it is missing, it can download.

## Step 4: Run on each device

Run `sigmoid` on the DirectML GPU with CPU fallback disabled, as in [Lesson 6](06_execution_providers.md):

```powershell
.\.venv-winml\Scripts\python.exe .\lessons\scripts\winml_providers.py --ensure-ready --run GPU --disable-cpu-fallback
```

```text
5. RUN - sigmoid.onnx in a child process
   Target device     : DmlExecutionProvider (GPU)
   Session providers : ['DmlExecutionProvider', 'CPUExecutionProvider']
   Output sample     : [0.7006981 0.6540663 0.6250729]
```

The session was created with CPU fallback disabled, so DirectML claimed every
node. This is the same proof as [Lesson 6](06_execution_providers.md), Step 5, now reached through Windows
ML's device API.

Now the same check with `logreg_iris`, whose `ai.onnx.ml` operators no GPU EP
supports:

```powershell
.\.venv-winml\Scripts\python.exe .\lessons\scripts\winml_providers.py --ensure-ready --run GPU --model logreg_iris --disable-cpu-fallback
```

```text
5. RUN - logreg_iris.onnx in a child process
   Target device     : DmlExecutionProvider (GPU)
   SESSION CREATION FAILED: [ONNXRuntimeError] : 1 : FAIL : This session contains graph nodes that are assigned to the default CPU EP, but fallback to CPU EP has been explicitly disabled by the user.
```

Same result as [Lesson 6](06_execution_providers.md): an honest failure instead of a silent CPU run.

Finally, the NPU:

```powershell
.\.venv-winml\Scripts\python.exe .\lessons\scripts\winml_providers.py --ensure-ready --run NPU --disable-cpu-fallback
```

```text
4. DEVICES - ort.get_ep_devices():
   ...
   QNNExecutionProvider       vendor=Qualcomm   type=NPU
   QNNExecutionProvider       vendor=Qualcomm   type=GPU

5. RUN - sigmoid.onnx in a child process
   PROCESS CRASHED: exit code 0xC0000005
   The provider failed natively during session creation or execution.
   Record the ORT and EP package versions before drawing conclusions.
```

The script runs step 5 in a **child process** because a native crash cannot be
caught by Python. Without that isolation, the whole program would exit
silently.

### Classify the NPU result

| Stage | Result | Evidence |
|---|---|---|
| Discovered | Yes | `QNNExecutionProvider state=NOT_READY` |
| Ready | Yes | `SUCCESS` |
| Registered | Yes | `registered` |
| Device listed | Yes | `QNNExecutionProvider ... type=NPU` |
| Graph executed | **No** | Session creation crashed (`0xC0000005`; faulthandler: stack overflow) |

Four stages passed. The fifth, the only one that proves execution, failed.
[Lesson 8](08_foundry_local.md) hit the same crash when Foundry Local loaded its QNN NPU model, and
both use the same Windows ML QNN EP package.

### Narrow it down with versions

> **Last verified:** 2026-12-23. Tracked in [FACTS](FACTS.md) as F6 and F7; see [CURRENT_STATE](CURRENT_STATE.md) for changes.

```powershell
Get-AppxPackage | Where-Object Name -Match 'QNN' | Select-Object Name, Version
```

```text
Name                                             Version
----                                             -------
MicrosoftCorporationII.WinML.Qualcomm.QNN.EP.1.8 1.8.30.0
Microsoft.WinML.Qualcomm.QNN.EP.Framework.2      2.2510.57.0
MicrosoftCorporationII.WinML.Qualcomm.QNN.EP.2   2.2510.57.0
```

| Path | ORT | QNN EP | NPU `sigmoid` with fallback disabled |
|---|---|---|---|
| [Lesson 6](06_execution_providers.md): `onnxruntime-qnn` wheel | 1.32.0 | 2.9.0 (pip) | **Succeeded** |
| [Lesson 10](10_windows_ml.md): Windows ML | 1.25.2 | 2.2510.57.0 (catalog) | **Crashed** |

The NPU, driver, and model were the same. What differed was the ORT build and
the QNN EP package. One more fact from Microsoft Learn: the Windows ML QNN EP
page lists **Snapdragon X Elite (X1E) and X Plus (X1P)** as requirements. The
reference machine is a **Snapdragon X2 Elite**, which is not on that list.

Classify the explanation honestly:

- **Observed:** the Windows ML QNN EP crashed on this machine; the pip QNN EP
  did not.
- **Possible explanation:** this EP package version does not support the X2
  Elite NPU.
- **Not proven:** a newer catalog EP package could change the result. Re-run
  Step 4 after Windows ML updates its QNN EP.

## Exercise: predict, then verify

Predict each result before running it:

1. A new process runs `winml_providers.py --run NPU`, without `--ensure-ready`.
2. A new process runs `winml_providers.py --ensure-ready --run GPU`. Which
   device is used: DirectML or the QNN GPU device?
3. You run Step 4's GPU command **without** `--disable-cpu-fallback` on
   `logreg_iris`. Does session creation succeed?

**Recorded** answers:

1. **`No registered device of type NPU.`** Readiness and registration are per
   process; without them, ORT cannot see the NPU.
2. **DirectML.** The script picks the first GPU device in
   `ort.get_ep_devices()`, and the built-in DirectML device is listed before
   the QNN GPU device. To target the QNN GPU, filter by `ep_name` as well as
   device type.
3. **It succeeds,** and every node runs on the CPU: **registered but idle**,
   [Lesson 6](06_execution_providers.md)'s second silent-fallback shape.

## Common mistakes

### "Windows ML is a different runtime from ORT"

It is a Windows-supported ORT build. Your session code is ordinary ORT code.

### "The catalog listed QNN, so my model runs on the NPU"

Discovery is stage 1 of 5. Only stage 5, with fallback disabled or a profile,
shows execution.

### "I called `ensure_ready_async()` once during setup"

Readiness is per process. Call it at every start before registering.

### "I asked for the GPU, so DirectML ran it"

One machine can list several GPU devices from different EPs. Record
`ep_name` and device type together.

### "The provider crashed, so the NPU does not work"

Step 4 shows a crash with one EP package. [Lesson 6](06_execution_providers.md) ran the same NPU with
another. Record versions before concluding.

## Troubleshooting

### `Windows ML projections are not installed`

Run the script with `.venv-winml\Scripts\python.exe`, not `.venv`.

### `pip` fails inside `.venv-winml` with `cannot import name 'certifi'`

The environment's `pip` installation is damaged. Recreate the environment:
delete `.venv-winml` and repeat Step 0. Listing packages does not require pip:

```powershell
.\.venv-winml\Scripts\python.exe -c "import importlib.metadata as m; print([(d.metadata['Name'], d.version) for d in m.distributions() if 'onnx' in d.metadata['Name'].lower() or 'wasdk' in d.metadata['Name'].lower()])"
```

### `ensure_ready_async()` returns `FAILURE`

The EP package may need to be downloaded. Check network access, the Windows
build (24H2 or later), and the device driver.

### The script ends with `PROCESS CRASHED`

The provider crashed natively. Record the output of Step 4's version commands
and try the same model through [Lesson 6](06_execution_providers.md)'s `.venv-qnn` path.

## Completion check

You are ready for [Lesson 11](11_onnx_runtime.md) when all of the following are true:

- you can explain what Windows ML adds to ORT and what it leaves to you;
- you can name the five lifecycle stages and the API for each;
- you observed, or can explain, why readiness must be ensured in every process;
- you can target an EP through a discovered device;
- you ran a device check with CPU fallback disabled through Windows ML; and
- you can classify an EP that is listed but crashes, and name the version facts
  needed to explain it.

Expected conclusion:

> Windows ML is a Windows-supported ONNX Runtime plus a catalog that installs
> and updates vendor execution providers. An EP must be discovered, made ready,
> and registered in each process before its devices appear. A listed device is
> availability, not execution; only a successful run with fallback disabled, or
> a profile, shows where the graph ran.

[Lesson 11](11_onnx_runtime.md) stays in ONNX Runtime and looks inside the session itself: graph
optimization, threading, and the cost of each stage of a run.

> Windows ML has since added a second, experimental engine (CGC) and new API
> layers. The [December 2026 update note](updates/2026-12_windows-ml-cgc.md) maps them, and
> [CURRENT_STATE](CURRENT_STATE.md) says when to use each.
