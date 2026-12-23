# Quantization reference

A look-up page. The lessons teach each idea where it is first needed; this page
collects them in one place.

**Quantization** stores model numbers with fewer bits. It usually shrinks the
model and its memory traffic, and can speed it up on hardware with matching
kernels. It can also change outputs, and a format an accelerator does not
support can force fallback or failure.

## Number formats

| Format | Bits per value | Typical use in this course |
|---|---:|---|
| FP32 | 32 | Reference precision; the CPU model's KV cache ([Lesson 11](11_onnx_runtime.md)) |
| FP16 / BF16 | 16 | GPU and NPU computation; common KV-cache type |
| INT8 | 8 | NPU paths such as QNN HTP ([Lesson 6](06_execution_providers.md)) |
| 4-bit schemes | about 4 | Small LLMs: GGUF `Q4_K_M` ([Lesson 12](12_llama_cpp.md)), ONNX INT4 |

Fewer bits are not automatically faster: the runtime needs kernels for that
format on that device ([Lesson 4](04_cpu_gpu_npu.md)).

## How INT8 is applied

| Method | Weights | Activations (layer outputs) | Where it matters |
|---|---|---|---|
| Weight-only | INT8 | Stay floating point | Smaller files; compute still floating point |
| Dynamic | INT8 | Scaled during each run | CPU-friendly; scales are not fixed |
| Static (QDQ) | INT8 | Fixed scales from calibration | Required for NPU compilation such as QNN HTP ([Lesson 6](06_execution_providers.md)) |

In ONNX, static quantization is marked with `QuantizeLinear` and
`DequantizeLinear` (QDQ) pairs around each operator.

## GGUF quantization names (llama.cpp)

| Name | Meaning |
|---|---|
| `F16`, `BF16` | 16-bit floats, no quantization |
| `Q8_0` | 8-bit, simple blocks |
| `Q4_K_M` | 4-bit "K-quant", medium mix: common default |
| `Q4_0` | 4-bit, simple blocks |
| `IQ2_XS` and similar | About 2-bit; noticeable quality loss |

The number is roughly bits per weight; `K` spends more bits on sensitive
tensors; `_S`, `_M`, `_L` are small, medium, and large mixes ([Lesson 12](12_llama_cpp.md)).

## KV-cache precision

The KV cache can use its own type, independent of the weights. llama.cpp sets it
with `-ctk` and `-ctv`; an ONNX GenAI model fixes it in its graph. An 8-bit cache
halves cache memory compared with FP16 but can change outputs ([Lesson 9](09_prefill_decode_kv_cache.md),
[Lesson 12](12_llama_cpp.md)).

## Before comparing two quantized artifacts

Same family and the same "4-bit" label do not make two artifacts equivalent.
Compare the exact quantization method, tokenizer and chat template, and context
length, and check correctness next to speed ([Lesson 3](03_model_formats.md), [Lesson 13](13_local_vs_cloud.md)).
