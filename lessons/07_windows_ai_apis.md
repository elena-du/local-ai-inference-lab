# 07 - Windows AI APIs

> **Builds on:** Lessons [2](02_api_vs_runtime_vs_engine.md), [6](06_execution_providers.md) · **You need:** nothing to install; one PowerShell command · **Time:** about 30 min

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
    class API here
    class APP,RT,EP,HW,MOD dim
```

<details>
<summary><b>Warm-up: three questions from earlier lessons</b> (answer first, then open)</summary>

1. Name the rungs of the evidence ladder, from weakest to strongest.  
   *Device exists, EP available, requested, registered, nodes executed (plus device telemetry).*
2. What does `session.disable_cpu_ep_fallback` turn into an error?  
   *Any graph node that would have been placed on the CPU EP.*
3. What does "registered but idle" mean?  
   *The session lists the EP, but the profile shows it executed no nodes.*

</details>

Lessons 2-6 showed that every inference path has layers: API, runtime,
engine, EP, hardware, and model. Some paths expose those layers. Windows AI
APIs hide almost all of them.

A Windows AI API offers a **task**, such as "recognize the text in this image"
or "answer this prompt". Windows supplies and services the model, chooses the
hardware, and runs the token loop. Your application asks whether the task is
ready, then calls it.

The key idea of this lesson is:

> With a task API, you trade control for convenience. You cannot choose the
> model, runtime, or device, so the most important thing you can observe is
> **readiness**: is this feature available on this device, for this app,
> right now?

## Goals

By the end of this lesson, you should be able to:

1. place Windows AI APIs in the API → runtime → EP → hardware stack;
2. list the main Windows AI APIs and the hardware each supports;
3. explain the readiness pattern: `GetReadyState`, `EnsureReadyAsync`, then
   `CreateAsync`;
4. interpret every `AIFeatureReadyState` value and the action it requires;
5. explain the app requirements: package identity and the `systemAIModels`
   capability;
6. explain why this Python lab cannot call these APIs directly, and how a
   companion process can bridge them; and
7. plan for a model that Windows replaces underneath your app.

This lesson does not run a model. It inspects the lab's description of the
path, records what Windows reports about installed components, and designs a
bridge contract.

## Where Windows AI APIs sit

```mermaid
flowchart TB
    APP["Your app<br/>C# or C++, packaged"]
    API["Windows AI API<br/>e.g. LanguageModel, TextRecognizer"]

    subgraph HIDDEN["Owned by Windows: not visible to your app"]
        direction TB
        RT["Runtime and engine"]
        LOOP["Tokenizer, KV cache,<br/>prefill/decode loop"]
        EP["Backend / EP"]
        HW["NPU, GPU, or CPU<br/>per API"]
        MODEL["System model<br/>serviced by Windows"]
        RT --> LOOP --> EP --> HW
        MODEL --> RT
    end

    APP --> API --> RT

    classDef app fill:#dbeafe,stroke:#2563eb,color:#172554,stroke-width:2px
    classDef hidden fill:#e5e7eb,stroke:#4b5563,color:#111827,stroke-width:2px
    class APP,API app
    class RT,LOOP,EP,HW,MODEL hidden
```

Compare with the layers other paths expose to you:

| Decision | Direct ORT ([Lesson 6](06_execution_providers.md)) | ORT GenAI ([Lesson 9](09_prefill_decode_kv_cache.md)) | Windows AI API |
|---|---|---|---|
| Which model | You | You | Windows |
| Model updates | You | You | Windows Update |
| Token loop and KV cache | You, or not applicable | ORT GenAI | Windows |
| Which EP and device | You request | Model configuration | Windows, per API |
| What you observe | Profile, providers | Timing, config | Ready state, result |

## The APIs and their hardware

> **Last verified:** 2026-12-23. Tracked in [FACTS](FACTS.md) as F1; see [CURRENT_STATE](CURRENT_STATE.md) for changes.

Microsoft groups these APIs under **Microsoft Foundry on Windows**. Current
hardware support, from Microsoft Learn (updated December 2026):

| API | Task | NPU (Copilot+ PC) | GPU | CPU |
|---|---|---|---|---|
| Phi Silica (`LanguageModel`) | Text generation and chat | Available | NVIDIA and AMD only | Not supported |
| Text Recognition | Text from images (OCR) | Available | No | No |
| Image Super Resolution | Upscale and sharpen | Available | No | No |
| Image Description | Describe an image in text | Available | No | No |
| Image Segmentation | Find objects in an image | Available | No | No |
| Object Erase | Remove objects from an image | Available | No | No |
| Image Generation | Create images | Available, downloaded on demand | No | No |
| Speech Recognition | Speech to text | Experimental | No | Experimental |
| Video Super Resolution | Upscale video | Scenario-dependent | Scenario-dependent | Scenario-dependent |

Read this table with the evidence rules:

- **"Available" is a support statement,** not proof that your device is ready.
  Readiness is checked at runtime.
- **NPU is the default on Copilot+ PCs,** but selection and fallback are
  per-API. Video Super Resolution documents a fixed NPU, then GPU, then CPU
  priority, chosen once when the session is created.
- **Model delivery differs.** The Phi Silica NPU model is preinstalled on
  Copilot+ PCs. Its GPU model and the Image Generation model are downloaded on
  demand, can be several GB, and can be removed by the user.

## The readiness pattern

Most Windows AI APIs follow the same three-step pattern:

```mermaid
flowchart LR
    G["GetReadyState()<br/>cheap check,<br/>no side effects"]
    D{"State?"}
    E["EnsureReadyAsync()<br/>may download a model<br/>through Windows Update"]
    C["CreateAsync()<br/>create the API object"]
    U["Use it<br/>e.g. GenerateResponseAsync"]
    F["Fallback UI<br/>explain why the feature<br/>is unavailable"]

    G --> D
    D -- "Ready" --> C --> U
    D -- "NotReady" --> CONSENT["Ask the user<br/>(large download)"] --> E --> C
    D -- "any other value" --> F

    classDef ok fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px
    classDef warn fill:#fef3c7,stroke:#d97706,color:#451a03,stroke-width:2px
    class C,U ok
    class F,CONSENT warn
```

In C#, for Phi Silica:

```csharp
using Microsoft.Windows.AI;
using Microsoft.Windows.AI.Text;

if (LanguageModel.GetReadyState() == AIFeatureReadyState.NotReady)
{
    var result = await LanguageModel.EnsureReadyAsync();
}

using LanguageModel languageModel = await LanguageModel.CreateAsync();
var response = await languageModel.GenerateResponseAsync("Provide the molecular formula for glucose.");
```

### Every ready state and what to do

`GetReadyState()` returns an `AIFeatureReadyState`:

| Value | Meaning | Your app should |
|---|---|---|
| `Ready` | Model installed and usable | Call `CreateAsync` |
| `NotReady` | Supported, but not installed yet | Ask consent, then `EnsureReadyAsync` |
| `NotSupportedOnCurrentSystem` | OS or hardware cannot run it | Hide or replace the feature |
| `DisabledByUser` | User removed or turned it off | Respect it; explain where to re-enable |
| `CapabilityMissing` | App manifest lacks `systemAIModels` | Fix the app; `EnsureReadyAsync` would fail with access denied |
| `NotCompatibleWithSystemHardware` | No NPU, or the NPU does not qualify | Fallback, such as a cloud path ([Lesson 13](13_local_vs_cloud.md)) |
| `OSUpdateNeeded` | Windows version too old | Ask for an OS update; may need a major upgrade |

The last three values were added in Windows App SDK 2.0. Some APIs differ: for Video Super Resolution, readiness calls are optional capability checks and do not download a model. Check each API's page.

Two warnings:

- **`Ready` can revert.** Disk cleanup or user removal can return the state to
  `NotReady`. Check readiness every time the feature starts, not once at
  install.
- **Readiness is not device evidence.** `Ready` says the feature can run. It
  does not report which processor ran a request.

### You have seen this pattern before

[Lesson 10](10_windows_ml.md) will show the same shape one layer lower, for execution providers:

| Step | Windows AI API | Windows ML EP ([Lesson 10](10_windows_ml.md)) |
|---|---|---|
| Check, no side effects | `GetReadyState()` | `provider.ready_state` |
| Prepare, may download | `EnsureReadyAsync()` | `provider.ensure_ready_async()` |
| Use | `CreateAsync()` | register EP, create session |

## App requirements

A Windows AI API checks **who is asking**. The app needs:

1. **Package identity.** The app is packaged with MSIX, or has identity
   through a sparse package. A plain `python.exe` has no package identity.
2. **The `systemAIModels` capability** in `Package.appxmanifest`:

   ```xml
   <Capabilities>
      <systemai:Capability Name="systemAIModels"/>
   </Capabilities>
   ```

3. **The Windows App SDK.** Use a current stable release. Phi Silica no longer
   needs a Limited Access Feature (LAF) unlock token from Windows App SDK
   **2.6.4**. Older SDK versions keep their legacy unlock flow.
4. **A supported device, OS build, and region.** Phi Silica is not available in
   China. Phi Silica on GPU also needs an Insider Experimental build, Developer
   Mode, and the latest driver from NVIDIA or AMD.

## Why this lab has no Python call

The official surfaces are C# and C++ WinRT projections that require package
identity. Python has neither. The lab therefore reports this path as
`UNAVAILABLE` on purpose, instead of inventing an unofficial binding.

A practical design is a **companion process**: a small packaged C# app with
the capability, which Python talks to over a narrow local protocol.

```mermaid
flowchart LR
    PY["Python lab<br/>no package identity"]
    subgraph PKG["Packaged C# companion<br/>identity + systemAIModels"]
        direction TB
        SRV["Local endpoint<br/>named pipe or 127.0.0.1"]
        RS["GetReadyState /<br/>EnsureReadyAsync"]
        CALL["CreateAsync +<br/>API call"]
        SRV --> RS --> CALL
    end
    WIN["Windows AI API"]

    PY -- "JSON request" --> SRV
    CALL --> WIN
    SRV -- "JSON response<br/>+ readiness evidence" --> PY

    classDef py fill:#dbeafe,stroke:#2563eb,color:#172554,stroke-width:2px
    classDef pkg fill:#ffedd5,stroke:#ea580c,color:#431407,stroke-width:2px
    class PY py
    class SRV,RS,CALL pkg
```

The bridge must not hide the readiness pattern. Python must still be able to
see `NotReady` and decide whether to trigger a download.

## Model replacement: Phi Silica → Aion Instruct

> **Last verified:** 2026-12-23. Tracked in [FACTS](FACTS.md) as F2; see [CURRENT_STATE](CURRENT_STATE.md) for changes.

Windows owns the model, so Windows can **replace** it. Microsoft has
documented exactly that:

| Date | Change |
|---|---|
| December 2026 | Aion Instruct begins rolling out to Windows Insider devices. Phi Silica remains; a Controlled Feature Rollout chooses the active model |
| January 2027 | Aion Instruct rolls out to retail devices; Phi Silica is removed |

What this means for an app built on the API:

- **Outputs can change without an app update.** Prompts tuned for one model
  may behave differently on its replacement.
- **LoRA adapters must be retrained** for the new model.
- **A benchmark is a snapshot.** Record the date, OS build, and SDK version
  with every result, because the model behind the API is not under your
  control.

This is the cost of the convenience in this lesson's key idea.

## Step 0: Prepare your PowerShell environment

Open PowerShell in the `local-ai-inference-lab` folder and activate `.venv`:

```powershell
.\.venv\Scripts\Activate.ps1
```

No extra package is required.

## Step 1: Read the lab's description of the path

```powershell
python -m local_ai_lab explain windows-ai-api
```

**Recorded**, shortened:

```text
PATH: Windows AI task-specific APIs
Application
  | v
Windows AI task-specific WinRT API
  | v
Windows-managed implementation
  | v
unknown / runtime-managed
  | v
Windows-selected backend
  | v
NPU where the specific API contract guarantees it
  | v
Windows-managed system model

YOU CONTROL
- task inputs
- limited API-specific options

RUNTIME CONTROLS
- model lifecycle and hidden inference details

WINDOWS CONTROLS
- model distribution, compatibility and hardware selection

MODEL FORMAT: unknown / runtime-managed
ACTUAL EXECUTION DEVICE: unknown / runtime-managed

UNAVAILABLE windows-ai-api: No official Python surface exists. Use the C#/C++
WinRT companion approach in lesson 07 and gate each API on GetReadyState().
```

Count the `unknown / runtime-managed` entries: runtime, model format, and
actual device. That is not missing work in the lab. It is the definition of a
task API: those layers belong to Windows.

## Step 2: Record what Windows reports as installed

Windows ships AI infrastructure as system packages. List the ones relevant to
this course:

```powershell
Get-AppxPackage | Where-Object Name -Match '^MicrosoftWindows\.Client\.(CoreAI|AIX)$|WinAppRuntime\.Main' | Select-Object Name, Version
```

**Recorded** on the Snapdragon X2 Elite reference machine:

```text
Name                                          Version
----                                          -------
MicrosoftCorporationII.WinAppRuntime.Main.1.5 5001.373.1736.0
MicrosoftCorporationII.WinAppRuntime.Main.2   2.7.2.0
MicrosoftWindows.Client.AIX                   1000.28000.3784.0
MicrosoftWindows.Client.CoreAI                1000.28000.3779.0
```

Classify it with [Lesson 1](01_what_is_inference.md)'s labels:

| Claim | Classification | Why |
|---|---|---|
| Windows AI component packages are installed | Observed | Listed by `Get-AppxPackage` |
| Windows App Runtime 2.x is installed | Observed | Listed by `Get-AppxPackage` |
| Phi Silica (or Aion Instruct) is `Ready` | Unknown | Only `GetReadyState()` inside a packaged app answers this |
| Text Recognition would run on the NPU | Unknown | Support table plus readiness, not a package name |

Your list may differ by Windows build. An empty result is a valid observation.

## Step 3: Design the bridge contract

Design the JSON that the Python lab and the C# companion would exchange. A
good contract keeps the readiness pattern visible and labels every value with
its evidence kind.

First, write your own request and response for a text-generation call. Then
compare with the reference design below.

Reference request:

```json
{
  "api": "LanguageModel",
  "action": "generate",
  "ensure_ready": false,
  "input": { "prompt": "Explain an API in one sentence." }
}
```

Reference response when the model is ready:

```json
{
  "api": "LanguageModel",
  "ready_state": "Ready",
  "ensure_ready_called": false,
  "output": { "text": "An API is a contract that lets software request services." },
  "timing": { "create_seconds": 0.41, "end_to_end_seconds": 1.87 },
  "evidence": [
    { "claim": "ready_state", "value": "Ready", "kind": "runtime-reported", "source": "LanguageModel.GetReadyState" },
    { "claim": "windows_app_sdk", "value": "2.7.2", "kind": "observed", "source": "companion package dependency" },
    { "claim": "execution_device", "value": "unknown / runtime-managed", "kind": "runtime-reported", "source": "API does not report a device" }
  ]
}
```

Reference response when it is not ready:

```json
{
  "api": "LanguageModel",
  "ready_state": "NotReady",
  "ensure_ready_called": false,
  "output": null,
  "error": "Model not installed. Resend with ensure_ready=true after user consent."
}
```

The numeric values in these examples are placeholders, not measurements.

Check your design against these rules:

| Rule | Why |
|---|---|
| `ready_state` is in every response | The caller must see `NotReady` instead of a generic failure |
| Downloads need an explicit `ensure_ready: true` | `EnsureReadyAsync` can start a multi-GB download |
| The device is reported as unknown | The API does not report it; do not guess |
| Timing is measured inside the companion | Excludes pipe or HTTP time, like [Lesson 13](13_local_vs_cloud.md)'s server vs client timing |
| SDK version and date are recorded | The model behind the API can change |

## Common mistakes

### "My PC has an NPU, so Phi Silica is ready"

NPU presence is hardware evidence. Readiness is a separate runtime answer that
also depends on OS build, region, user settings, app capability, and model
installation.

### "I checked readiness once at install"

`Ready` can revert after disk cleanup or user removal. Check each time the
feature starts.

### "I can call `EnsureReadyAsync` silently"

It can start a multi-GB background download. Ask the user first.

### "The API is slow, so I'll switch it to the GPU"

You cannot. Device selection belongs to Windows. If you need device control,
use a lower-level path: Foundry Local ([Lesson 8](08_foundry_local.md)), Windows ML ([Lesson 10](10_windows_ml.md)), or
ONNX Runtime ([Lesson 11](11_onnx_runtime.md)).

### "My benchmark from last month still holds"

The system model can be serviced or replaced. Re-measure after OS updates and
record the date.

## Completion check

You are ready for [Lesson 8](08_foundry_local.md) when all of the following are true:

- you can draw the Windows AI API stack and mark which layers are hidden;
- you can explain `GetReadyState` → `EnsureReadyAsync` → `CreateAsync`, and
  what each `AIFeatureReadyState` value requires your app to do;
- you can name the two app requirements: package identity and the
  `systemAIModels` capability;
- you ran `explain windows-ai-api` and can explain why the lab reports it as
  `UNAVAILABLE`;
- you classified the installed-package list as observed and API readiness as
  unknown; and
- you designed a bridge contract that exposes readiness and labels the device
  as unknown.

Expected conclusion:

> Windows AI APIs offer tasks, not models. Windows owns the model, runtime, and
> device, and can replace the model over time. What my app controls is the
> input and the readiness flow, so I check readiness every time and treat the
> execution device as unknown.

[Lesson 8](08_foundry_local.md) moves one level down: Foundry Local, where you choose the model but
the runtime still manages its files, variants, and execution providers.
