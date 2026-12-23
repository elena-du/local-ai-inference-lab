# Volatile facts register

Product facts change faster than concepts. Every claim in the course that is
likely to go stale is listed here with its source and the date it was last
checked. At each quarterly update, re-verify every row, edit the listed lesson
in place, and update the date. See the [update process](updates/README.md).

**Last full review: 2026-12-23.**

| # | Fact as taught | Lesson | Source to re-check | Last verified |
|---|---|---|---|---|
| F1 | Windows AI API hardware table (NPU, GPU, CPU per API) | [7](07_windows_ai_apis.md) | Microsoft Learn: *What are Windows AI APIs?* | 2026-12-23 |
| F2 | Phi Silica is replaced by Aion Instruct: Insider Dec 2026, retail Jan 2027 | [7](07_windows_ai_apis.md) | Microsoft Learn: *Get started with Phi Silica* | 2026-12-23 |
| F3 | Phi Silica needs no LAF token from Windows App SDK 2.6.4 | [7](07_windows_ai_apis.md) | Same page, *LAF compatibility* | 2026-12-23 |
| F4 | `AIFeatureReadyState` has 7 values | [7](07_windows_ai_apis.md) | Windows App SDK API reference | 2026-12-23 |
| F5 | Foundry Local SDK/Core 1.2.4; `qwen2.5-0.5b` has NPU, GPU, CPU variants on Snapdragon X2 | [8](08_foundry_local.md) | `foundry_explore.py --register-eps --alias qwen2.5-0.5b` | 2026-12-21 |
| F6 | Catalog QNN EP 2.2510.57.0 crashes at session creation on Snapdragon X2 | [8](08_foundry_local.md), [10](10_windows_ml.md) | `winml_providers.py --ensure-ready --run NPU` | 2026-12-21 |
| F7 | Windows ML QNN EP requirements list X1 Elite and X1 Plus only | [10](10_windows_ml.md) | Microsoft Learn: *Windows ML execution providers* | 2026-12-23 |
| F8 | WebGPU EP is non-experimental from Windows ML 2.5.96; DirectML is labelled legacy | [10](10_windows_ml.md), [CURRENT_STATE](CURRENT_STATE.md) | Same page | 2026-12-23 |
| F9 | `onnxruntime-qnn` 2.9.0 runs `sigmoid` on the X2 NPU with fallback disabled | [6](06_execution_providers.md) | `qnn_placement.py --disable-cpu-fallback` | 2026-12-21 |
| F10 | ORT 1.29 optimization levels fold the MLP from 13 to 6 to 3 nodes | [11](11_onnx_runtime.md) | `ort_session_lab.py optimize` | 2026-12-21 |
| F11 | llama.cpp OpenCL supports Adreno X2-85/X2-90; release zip names; `winget` installs the Vulkan ARM64 zip | [12](12_llama_cpp.md) | llama.cpp `docs/backend/OPENCL.md` | 2026-12-21 |
| F12 | llama.cpp Hexagon backend needs a source build and signed HTP libraries | [12](12_llama_cpp.md) | llama.cpp `docs/backend/snapdragon/windows.md` | 2026-12-21 |
| F13 | Windows ML Runtime API, Task APIs, CG EP, and CGC are experimental (2.9.42) | [CURRENT_STATE](CURRENT_STATE.md), [Dec 2026 note](updates/2026-12_windows-ml-cgc.md) | Microsoft Learn: Runtime API and Task APIs overviews | 2026-12-23 |
| F14 | CGC is GPU-only; vendor acceleration first on NVIDIA 621.47; NPU in progress | [CURRENT_STATE](CURRENT_STATE.md), [Dec 2026 note](updates/2026-12_windows-ml-cgc.md) | Microsoft Learn: *The CGC backend in Windows ML* | 2026-12-23 |
| F15 | CGC validated model list includes Qwen2.5-0.5B-Instruct | [Dec 2026 note](updates/2026-12_windows-ml-cgc.md) | Same page, *Recommended models* | 2026-12-23 |
| F16 | Recorded timings (TTFT, decode, load) on the reference machine | [1](01_what_is_inference.md), [8](08_foundry_local.md), [9](09_prefill_decode_kv_cache.md), [11](11_onnx_runtime.md), [13](13_local_vs_cloud.md) | Re-run the lesson scripts | 2026-12-21 |

## How to use this register

- **A fact changed:** edit the listed lesson in place, mark the change in that
  quarter's update note, and update **Last verified**.
- **A fact still holds:** update **Last verified** only.
- **A new volatile fact enters a lesson:** add a row here in the same change.
