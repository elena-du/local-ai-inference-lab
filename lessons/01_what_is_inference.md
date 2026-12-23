# 01 - What is inference?

> **Builds on:** [Setup](00_setup.md) · **You need:** `.venv`, the shared model · **Time:** about 30 min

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
    class APP,HW here
    class API,RT,EP,MOD dim
```

Inference is the process of using a trained model to produce an output from an
input. Training changes the model's parameters; inference uses those parameters.

For a language model, an application builds a prompt, a tokenizer converts
text to token IDs, the model computes scores for the next token, and a sampler
picks tokens one at a time. Other models have different inputs and outputs: an
image classifier accepts an image and returns class scores.

The key idea of this lesson is:

> Running a model is easy. Knowing **what ran it, and where**, is the skill this
> course teaches. Start every claim by labelling it **observed**,
> **configured**, or **unknown**.

## Goals

By the end of this lesson, you should be able to:

1. run a language model locally with a few lines of code;
2. run the lab's environment and hardware diagnostics;
3. distinguish a physical device from software that can use it;
4. distinguish an installed execution provider (EP) from proof that a model ran
   on that EP; and
5. label diagnostic claims as **observed**, **configured**, or **unknown**.

## Step 0: Prepare your PowerShell environment

Complete [Setup](00_setup.md) first. Then open PowerShell in the
`local-ai-inference-lab` folder and activate the core environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

You activate it once per new terminal window.

Confirm that the active Python belongs to the virtual environment:

```powershell
python -c "import sys; print(sys.executable)"
```

The printed path should end with `.venv\Scripts\python.exe`.

## Step 1: Run a model on your PC

Bring your own model, run it yourself. [`first_inference.py`](scripts/first_inference.py) is about 20
lines of ONNX Runtime GenAI code. It loads the shared model folder from Setup
and answers one question:

```powershell
python .\lessons\scripts\first_inference.py
```

**Recorded** (reference machine, December 2026):

```text
Loaded model in 1.2s from C:\Users\<you>\.local_ai_lab\cache\models\Microsoft\qwen2.5-0.5b-instruct-generic-cpu-4\v4

Q: In one sentence: what is inference in machine learning?
A: Inference refers to the process of using knowledge from data to make predictions or decisions based on that knowledge.

22 tokens in 0.12s, all on this PC.
```

That is inference: a trained model (a folder of files) plus a runtime (ORT
GenAI) produced an answer, with no network. Ask your own question:

```powershell
python .\lessons\scripts\first_inference.py --question "Name three uses of an NPU."
```

Now the question this course is built around: **which processor produced that
answer, the CPU, the GPU, or the NPU?** Write down your guess. The rest of this
lesson shows that the honest answer, so far, is **unknown**.

## Step 2: Run `doctor`

```powershell
python -m local_ai_lab doctor
```

`doctor` reports two different kinds of information:

- OS details and hardware detected by Windows; and
- readiness of each optional inference path in the active Python environment.

Your exact device names and readiness results will differ. A shortened example
looks like this:

```text
OS: Microsoft Windows 11 Pro build 26100
Architecture: AMD64
CPU: Example Processor
GPU present: Example Graphics Adapter (OK)
NPU present: Example Neural Processor (OK)
Presence does not prove an inference workload used that device.

UNAVAILABLE windows-ai-api: ...
UNAVAILABLE foundry-local: ...
UNAVAILABLE windows-ml: ...
READY onnx-runtime: ONNX Runtime is importable.
  Available EPs: CPUExecutionProvider
  [runtime-reported] available_execution_providers:
  CPUExecutionProvider (onnxruntime)
UNAVAILABLE ort-genai: ...
UNAVAILABLE llama-cpp: ...
UNAVAILABLE cloud: ...
```

Interpret this example as follows:

- `GPU present` and `NPU present` are **observed hardware presence** reported by
  Windows.
- `READY onnx-runtime` means this Python environment can load ONNX Runtime. It
  does not mean that a model has run.
- `Available EPs: CPUExecutionProvider` means this ONNX Runtime installation
  currently exposes only its CPU execution provider.
- The GPU and NPU can exist even when ORT exposes only the CPU EP. Accelerators
  require compatible drivers and provider-specific software.
- `UNAVAILABLE` is not a failure for this lesson. Most runtimes are optional,
  and different runtime distributions may require separate virtual
  environments.

Optional runtimes may remain `UNAVAILABLE`; they are not required to complete
this lesson.

## Step 3: Record the hardware snapshot

Run:

```powershell
python -m local_ai_lab hardware --output results\hardware.json
```

The command prints JSON and saves the same snapshot to
`results\hardware.json`. A shortened example is:

```json
{
  "architecture": "AMD64",
  "cpu": {
    "name": "Example Processor"
  },
  "devices": [
    {
      "kind": "GPU",
      "name": "Example Graphics Adapter",
      "status": "OK"
    },
    {
      "kind": "NPU",
      "name": "Example Neural Processor",
      "status": "OK"
    }
  ]
}
```

This output is evidence that the operating system reported those devices. It
does not identify which device an inference runtime selected.

A missing GPU or NPU entry is a valid result and does not prevent lesson
completion.

## Step 4: Classify the evidence

Use these definitions:

| Label | Meaning | Example |
|---|---|---|
| **Observed** | Reported by the OS, runtime, or a measured run | Windows reports an NPU; ORT reports `CPUExecutionProvider` |
| **Configured** | Requested by a setting, command, or model configuration | A configuration requests `QNNExecutionProvider` |
| **Unknown** | Not demonstrated by current evidence | Which device executed model operators |

Create a small table for your machine. For example:

| Claim | Classification | Evidence |
|---|---|---|
| Windows reports a GPU | Observed | `GPU` entry in `hardware` output |
| Windows reports an NPU | Observed if listed; otherwise not observed by this command | `NPU` entry in `hardware` output |
| ONNX Runtime is installed | Observed | `READY onnx-runtime` |
| ORT can see the CPU EP | Observed | `Available EPs: CPUExecutionProvider` |
| ORT can use the NPU | Unknown | NPU presence alone is insufficient |
| Step 1's answer was computed on the CPU | Unknown | The script reported no device; the CPU model variant suggests it, but suggestion is not evidence |
| Step 1's answer was computed on the GPU or NPU | Unknown | No provider or profile evidence was collected |

Hardware detection, EP availability, and actual operator execution are three
separate observations.

## Exercise: predict, then verify

Predict each answer, then check it against this lesson.

1. `doctor` reports `NPU present`. Does that change your answer to Step 1's
   question, which processor produced the answer?
2. You install a package that adds a GPU execution provider. `doctor` now lists
   it. Has the model run on the GPU?
3. The model folder from Setup is named `...-generic-cpu-...`. Is that observed
   evidence that the CPU ran Step 1?

Answers:

1. **No.** Presence is observed hardware; which processor executed the model is
   still unknown.
2. **No.** An available provider is a capability. [Lesson 6](06_execution_providers.md) shows how to
   prove what actually executed.
3. **No, it is configured intent.** The folder name says what the artifact was
   built for. Only runtime evidence shows what ran.

## Troubleshooting

### `No module named local_ai_lab`

First verify that the previously installed virtual environment is active:

```powershell
.\.venv\Scripts\Activate.ps1
python -c "import sys; print(sys.executable)"
```

If the environment has never been installed, complete [Setup](00_setup.md). Use the same
Python environment for installation and for lab commands.

### `No model at ...` from `first_inference.py`

Complete the model step in [Setup](00_setup.md), or pass your own ONNX GenAI model folder
with `--model`.

### ORT shows only `CPUExecutionProvider`

This is a valid result. The standard ONNX Runtime package may expose only the
CPU EP. Seeing a GPU or NPU in the hardware snapshot does not automatically add
an ORT provider for it. Lessons [6](06_execution_providers.md), [10](10_windows_ml.md), and [11](11_onnx_runtime.md) cover EPs, Windows ML, and direct
ORT in detail.

### Optional runtimes say `UNAVAILABLE`

This is expected unless you installed their extras and completed any external
configuration they require. Record the result; do not treat it as a failure of
this exercise.

## Completion check

You are ready for [Lesson 2](02_api_vs_runtime_vs_engine.md) when all of the following are true:

- `first_inference.py` answered a question on your PC;
- `python -m local_ai_lab doctor` completes and you can identify at least one
  runtime as `READY` or explain why all are `UNAVAILABLE`;
- `results\hardware.json` exists and contains your OS, CPU, architecture, and
  any Windows-reported accelerator devices;
- you can explain why `NPU present` does not mean that inference used the NPU;
- you can explain why `CPUExecutionProvider` can be the only ORT EP even when a
  GPU and NPU are present; and
- your evidence table labels the device that ran Step 1 as **unknown**,
  because nothing in this lesson measured it.

Expected conclusion:

> I ran a model locally and recorded the hardware and runtime capabilities of my
> environment. I have not yet proved which device ran the model. That gap is
> what the rest of the course closes.

Keep `results\hardware.json`; later lessons can compare runtime execution
evidence with this baseline.
