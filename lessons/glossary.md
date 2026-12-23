# Glossary

Terms in alphabetical order, with the lesson that first explains each one.

| Term | Meaning | First in |
|---|---|---|
| **Alias** (Foundry Local) | A model family name in the catalog, such as `qwen2.5-0.5b`; resolves to a variant | [8](08_foundry_local.md) |
| **API** | The callable contract your code uses | [2](02_api_vs_runtime_vs_engine.md) |
| **Backend** | The part of an engine that targets one kind of hardware; ONNX Runtime calls it an EP | [2](02_api_vs_runtime_vs_engine.md) |
| **Batch size** | How many inputs one model call processes together | [4](04_cpu_gpu_npu.md) |
| **CGC** (DirectX Compute Graph Compiler) | Windows ML's experimental MLIR-based compiler and engine for GPUs | [Dec 2026 note](updates/2026-12_windows-ml-cgc.md) |
| **Chat template** | Markers that wrap messages so an instruction-tuned model answers instead of continuing text | [13](13_local_vs_cloud.md) |
| **Configured / observed / unknown** | The course's evidence labels: what you asked for, what was reported or measured, what is not shown | [1](01_what_is_inference.md) |
| **Context window** | The most tokens a model can attend to at once | [9](09_prefill_decode_kv_cache.md) |
| **CPU fallback** | ONNX Runtime running nodes no other EP claimed on the CPU, silently by default | [6](06_execution_providers.md) |
| **Decode** | Running the model once per new output token | [9](09_prefill_decode_kv_cache.md) |
| **EP context** | A precompiled, device-specific form of a model saved by an EP to load faster | [6](06_execution_providers.md) |
| **Evidence ladder** | The ordered checks from "device exists" to "nodes executed" | [6](06_execution_providers.md) |
| **Execution provider (EP)** | ONNX Runtime plugin that claims graph nodes and runs them on a device | [6](06_execution_providers.md) |
| **Execution target** | Windows ML Runtime API object naming the CPU, GPU, or NPU for a stage | [Dec 2026 note](updates/2026-12_windows-ml-cgc.md) |
| **GGUF** | llama.cpp's single-file model format: weights, tokenizer, metadata | [3](03_model_formats.md) |
| **Graph** | The connected operators and tensors that describe a model's computation | [3](03_model_formats.md) |
| **Graph optimization** | ORT rewriting a graph, such as folding constants or fusing nodes, before running it | [11](11_onnx_runtime.md) |
| **HTP** | Hexagon Tensor Processor: the Qualcomm NPU backend of the QNN EP | [6](06_execution_providers.md) |
| **Inference** | Using a trained model to produce an output from an input | [1](01_what_is_inference.md) |
| **Inference engine** | Software that executes and optimizes a model's computations | [2](02_api_vs_runtime_vs_engine.md) |
| **KV cache** | Stored attention keys and values so decode does not recompute earlier tokens | [9](09_prefill_decode_kv_cache.md) |
| **Latency / throughput** | Time for one unit of work / work completed per unit of time | [4](04_cpu_gpu_npu.md) |
| **Layer offload** (`-ngl`) | llama.cpp placing a number of model layers on the GPU | [12](12_llama_cpp.md) |
| **Logits** | The model's score for every possible next token | [9](09_prefill_decode_kv_cache.md) |
| **Model artifact** | One exact set of model files | [3](03_model_formats.md) |
| **Model format** | How an artifact is packaged: ONNX, GGUF, SafeTensors, provider-managed | [3](03_model_formats.md) |
| **NPU** | Neural processing unit: an accelerator for supported neural operations | [4](04_cpu_gpu_npu.md) |
| **ONNX** | A portable graph format for models | [3](03_model_formats.md) |
| **ONNX GenAI model directory** | ONNX graphs plus tokenizer and generation settings, run by ORT GenAI | [3](03_model_formats.md) |
| **Operator** | One operation in a graph, such as `MatMul` | [3](03_model_formats.md) |
| **Partition** | A group of graph nodes assigned to one EP; boundaries add copies | [5](05_memory_and_data_movement.md) |
| **Prefill** | Running the model once over the whole prompt | [9](09_prefill_decode_kv_cache.md) |
| **Prompt caching** (`cache_n`) | A server reusing work for a repeated prompt prefix | [12](12_llama_cpp.md) |
| **QDQ** | QuantizeLinear/DequantizeLinear pairs that mark static quantization in ONNX | [6](06_execution_providers.md) |
| **Quantization** | Storing numbers with fewer bits; see the [quantization reference](reference_quantization.md) | [3](03_model_formats.md) |
| **Readiness** (`GetReadyState`, `ensure_ready`) | Check-then-prepare pattern for Windows AI features and Windows ML EPs | [7](07_windows_ai_apis.md) |
| **Runtime** | Software that loads a model and coordinates its execution | [2](02_api_vs_runtime_vs_engine.md) |
| **Safetensors** | A safe weights-only tensor format | [3](03_model_formats.md) |
| **Sampling** | Choosing the next token from logits: greedy, temperature, top-k, top-p | [9](09_prefill_decode_kv_cache.md) |
| **Same-model vs same-task** | Comparing identical artifacts vs different artifacts doing the same job | [3](03_model_formats.md) |
| **Session** | ORT's loaded, optimized, ready-to-run model instance | [6](06_execution_providers.md) |
| **Static shape** | Tensor dimensions fixed before compilation; required by NPU paths such as HTP | [4](04_cpu_gpu_npu.md) |
| **Tensor** | A typed multi-dimensional array | [1](01_what_is_inference.md) |
| **Token / tokenizer** | A piece of text as an integer ID / the converter between text and token IDs | [1](01_what_is_inference.md) |
| **TOPS** | Peak trillions of operations per second; not application speed | [4](04_cpu_gpu_npu.md) |
| **TTFT** | Time to first token: mostly prefill, plus everything before it | [9](09_prefill_decode_kv_cache.md) |
| **Variant** (Foundry Local) | One build of a model for one EP and device | [8](08_foundry_local.md) |
| **VRAM** | Memory physically on a discrete GPU | [5](05_memory_and_data_movement.md) |
| **Warm-up** | Discarded first runs that absorb one-time setup costs | [9](09_prefill_decode_kv_cache.md) |
