# Current state of local inference on Windows

**Last verified: 2026-12-23.** This page is **replaced**, not appended, at each
quarterly update. History lives in the [update notes](updates/README.md); the
individual facts and their sources are in [FACTS](FACTS.md).

The core lessons teach concepts that change slowly. This page holds what
changes quickly: product status, support lists, and the path decision guide.

## Status of each path

| Path | Status | Lessons |
|---|---|---|
| Windows AI APIs (Phi Silica → Aion Instruct) | GA; model replacement rolling out Dec 2026 - Jan 2027 | [7](07_windows_ai_apis.md) |
| Foundry Local (`foundry-local-sdk-winml` 1.2.x) | Available | [8](08_foundry_local.md) |
| Windows ML: ONNX Runtime APIs + catalog EPs | **GA** | [10](10_windows_ml.md), [11](11_onnx_runtime.md) |
| Windows ML: Runtime API, Task APIs, CG EP, CGC | **Experimental** (2.9.42) | [Dec 2026 note](updates/2026-12_windows-ml-cgc.md) |
| ONNX Runtime (direct, cross-platform) | GA | [6](06_execution_providers.md), [11](11_onnx_runtime.md) |
| ORT GenAI | Preview | [1](01_what_is_inference.md), [9](09_prefill_decode_kv_cache.md) |
| llama.cpp | Active open source; OpenCL supports Adreno X2 | [12](12_llama_cpp.md) |
| Cloud (OpenAI-compatible) | Provider-specific | [13](13_local_vs_cloud.md) |

## Choose a path

Start from what you have and what you need:

```mermaid
flowchart TB
    Q0{"Do you need your<br/>own model?"}
    WAI["Windows AI APIs<br/>Lesson 7"]
    Q1{"Shipping to<br/>production now?"}
    Q2{"Model format?"}
    Q3{"Want models<br/>by catalog name?"}
    FL["Foundry Local<br/>Lesson 8"]
    ORTP["Windows ML<br/>ONNX Runtime APIs<br/>Lessons 10-11"]
    LC["llama.cpp<br/>Lesson 12"]
    TASKP["Windows ML Task APIs<br/>or WinMLServer"]
    RTP["Windows ML Runtime API<br/>or CG EP"]

    Q0 -- "no, a standard task" --> WAI
    Q0 -- "yes" --> Q1
    Q1 -- "yes" --> Q3
    Q3 -- "yes" --> FL
    Q3 -- "no, my ONNX" --> ORTP
    Q3 -- "no, my GGUF" --> LC
    Q1 -- "no, exploring" --> Q2
    Q2 -- "SafeTensors or GGUF LLM" --> TASKP
    Q2 -- "ONNX, want CGC" --> RTP

    classDef ga fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px
    classDef exp fill:#fef3c7,stroke:#d97706,color:#451a03,stroke-width:2px
    class WAI,FL,ORTP,LC ga
    class TASKP,RTP exp
```

The green paths are usable in production; check each product's own support
terms. The yellow paths are experimental.

| If you… | Start with | Because | Lessons |
|---|---|---|---|
| Need a standard task and accept a Windows-owned model | Windows AI APIs | No model to ship; readiness-gated | [7](07_windows_ai_apis.md) |
| Want local LLMs by name, managed downloads and variants | Foundry Local | Catalog picks a variant per device | [8](08_foundry_local.md) |
| Ship your own ONNX model to production on mixed hardware | Windows ML ONNX Runtime APIs | GA; vendor EPs installed and updated by Windows | [6](06_execution_providers.md), [10](10_windows_ml.md), [11](11_onnx_runtime.md) |
| Need the same code on Windows, Linux, and macOS | ONNX Runtime directly, or llama.cpp | Cross-platform | [11](11_onnx_runtime.md), [12](12_llama_cpp.md) |
| Want to try a Hugging Face SafeTensors or GGUF LLM on the GPU | Windows ML Task APIs | No conversion; token loop included | [Dec 2026 note](updates/2026-12_windows-ml-cgc.md) |
| Have OpenAI SDK code and want a local model behind it | WinMLServer, Foundry Local, or llama-server | All three expose an OpenAI-compatible endpoint | [8](08_foundry_local.md), [12](12_llama_cpp.md), [Dec 2026 note](updates/2026-12_windows-ml-cgc.md) |
| Have ORT code and want to try CGC | ORT + CG EP | One added EP; measure against the Runtime API | [11](11_onnx_runtime.md), [Dec 2026 note](updates/2026-12_windows-ml-cgc.md) |
| Build a Windows-only multi-model pipeline with explicit placement | Windows ML Runtime API | Execution targets per stage; zero-copy inputs | [Dec 2026 note](updates/2026-12_windows-ml-cgc.md) |
| Need a model larger than the device can hold | Cloud | Capacity | [13](13_local_vs_cloud.md) |

## The reference machine today (Snapdragon X2 Elite)

Combine this course's measurements with today's support statements:

| Path | Evidence from this course | Status for this machine today |
|---|---|---|
| ORT APIs + DirectML GPU | `sigmoid` ran with fallback disabled ([Lesson 10](10_windows_ml.md)) | Works; DirectML is now labelled legacy |
| ORT APIs + WebGPU EP (via Foundry Local) | GPU variant ran; fast long prefill (Lessons [8](08_foundry_local.md) and [9](09_prefill_decode_kv_cache.md)) | Works; WebGPU EP is no longer experimental from Windows ML 2.5.96 |
| ORT APIs + catalog QNN EP (NPU) | Crashed at session creation (Lessons [8](08_foundry_local.md) and [10](10_windows_ml.md)) | QNN EP requirements list X1 Elite and X1 Plus, not X2. Re-test after EP updates |
| pip `onnxruntime-qnn` (NPU) | Ran with fallback disabled ([Lesson 6](06_execution_providers.md)) | Works, outside Windows ML's catalog |
| CGC on the Adreno GPU | Not tested | Experimental; vendor acceleration first on NVIDIA, so expect the shared fallback path |
| CGC on the NPU | — | Not available yet: NPU is in progress |
| Task APIs, llama.cpp loader | Not tested | llama.cpp's OpenCL backend supports Adreno X2 ([Lesson 12](12_llama_cpp.md)) |

Label it honestly: on this machine, **CGC acceleration is unknown**, and the
NPU through Windows ML is **observed to fail** with the current catalog QNN
EP.
