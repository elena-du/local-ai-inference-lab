# 99 - Capstone: qualify one path end to end

This page closes the core course. It always stays last, after [Lesson 13](13_local_vs_cloud.md) and
any lessons added later. It contains no new concepts: it connects the ones you
have.

The key idea of the capstone is:

> A claim about local inference is only as strong as the weakest rung of
> evidence under it.

## Claim → evidence

Everything in the core lessons reduces to matching each claim with the evidence
that supports it:

| Claim | Not enough | Enough | Lesson |
|---|---|---|---|
| "The device exists" | — | OS hardware report | [1](01_what_is_inference.md) |
| "The path is installed" | Documentation | `doctor` / `runtimes` READY | [1](01_what_is_inference.md), [2](02_api_vs_runtime_vs_engine.md) |
| "These are the same model" | Same name or alias | Same weights, quantization, template, settings | [3](03_model_formats.md), [8](08_foundry_local.md), [13](13_local_vs_cloud.md) |
| "The EP is usable" | Listed by a catalog | Ready + registered + device listed | [6](06_execution_providers.md), [10](10_windows_ml.md) |
| "The model ran on the NPU" | EP or device listed | Fallback disabled and success, or per-node profile | [6](06_execution_providers.md), [10](10_windows_ml.md) |
| "The GPU ran the LLM" | Server started | Log: device initialized, layers offloaded | [12](12_llama_cpp.md) |
| "Path A is faster" | One run | Medians of warm samples, phase by phase | [9](09_prefill_decode_kv_cache.md), [11](11_onnx_runtime.md) |
| "It is fast" | Tokens/s with no phase | TTFT and decode rate, separately | [9](09_prefill_decode_kv_cache.md) |
| "It works" | Text was returned | Correctness checks passed | [13](13_local_vs_cloud.md) |
| "The cloud is slower" | Client end-to-end time | Server timing vs client timing; same model | [12](12_llama_cpp.md), [13](13_local_vs_cloud.md) |

And the README's five evidence rules, now with a lesson behind each:

1. **Configured is not observed** (Lessons [6](06_execution_providers.md), [12](12_llama_cpp.md), and [13](13_local_vs_cloud.md)).
2. **Device presence is not workload placement** (Lessons [1](01_what_is_inference.md), [4](04_cpu_gpu_npu.md), and [10](10_windows_ml.md)).
3. **Provider availability is not full graph offload** (Lessons [6](06_execution_providers.md) and [10](10_windows_ml.md)).
4. **A fallback is a result, not a detail to hide** (Lessons [6](06_execution_providers.md), [8](08_foundry_local.md), and [10](10_windows_ml.md)).
5. **Unknown is better than invented certainty** (Lessons [7](07_windows_ai_apis.md), [11](11_onnx_runtime.md), and [13](13_local_vs_cloud.md)).

## Capstone exercise: qualify one path on your machine

Pick **one** path you have working, for example the shared model through ORT
GenAI ([Lesson 9](09_prefill_decode_kv_cache.md)), a Foundry Local variant ([Lesson 8](08_foundry_local.md)), or a small ONNX model on
a GPU or NPU EP ([Lesson 6](06_execution_providers.md)). Fill in this report, one row per rung of the
[evidence ladder](06_execution_providers.md):

| Rung | Your evidence | Label: observed, configured, runtime-reported, or unknown |
|---|---|---|
| Device exists | | |
| Path installed and ready | | |
| Exact artifact (ID, format, quantization, template) | | |
| Provider or backend requested | | |
| Provider or backend registered | | |
| Work actually placed (profile, fallback disabled, or log) | | |
| Timing, by phase, median of warm samples | | |
| Correctness check passed | | |

Then write three sentences:

1. **The claim** you can now make, and the rung that limits it.
2. **The biggest unknown**, and which lesson's technique would remove it.
3. **What would change your conclusion** if [CURRENT_STATE](CURRENT_STATE.md) changes next quarter.

A complete report has no empty "Label" cells. "Unknown" is a valid label; an
empty cell is not.

## Where to go next

- [CURRENT_STATE](CURRENT_STATE.md): what is true today, and which path to choose.
- [Update notes](updates/README.md): what has changed since the lessons were recorded.
- [Glossary](glossary.md) and [quantization reference](reference_quantization.md): look-ups.
