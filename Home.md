# GPTQModel Documentation

GPTQModel is an extensible platform for LLM quantization, calibration, validation, and deployment across diverse hardware accelerators. This wiki is the full documentation site: it covers the concepts behind quantization, every supported quantization method, the complete `QuantizeConfig` surface, the quantize→save→load→inference lifecycle, every inference kernel backend, and the internals needed to extend the project.

New here? Read **[What is Quantization?](What-Is-Quantization)** for the concepts (W4A16, group size, symmetric vs asymmetric), then **[Installation and Quickstart](Installation-and-Quickstart)** for a runnable end-to-end workflow.

```python
from gptqmodel import GPTQModel, QuantizeConfig

# 1. Load a dense model and quantize it
model = GPTQModel.load("meta-llama/Llama-3.2-1B-Instruct",
                       QuantizeConfig(bits=4, group_size=128))
model.quantize(calibration_dataset)          # list of {"input_ids": ...}
model.save("./Llama-3.2-1B-Instruct-gptq-4bit")

# 2. Load the quantized checkpoint and generate
model = GPTQModel.load("./Llama-3.2-1B-Instruct-gptq-4bit")
out = model.generate("The capital of France is")
```

## Getting started

- [What is Quantization?](What-Is-Quantization) — core concepts: PTQ vs QAT, weight-only vs weight+activation, W4A16/W8A8 notation, group size, sym/asym, packing and dequant math.
- [Installation and Quickstart](Installation-and-Quickstart) — install paths, extras, hardware requirements, and a complete quantize→save→load→generate walkthrough.
- [QuantizeConfig Reference](QuantizeConfig-Reference) — every field of `BaseQuantizeConfig`/`QuantizeConfig` and every sub-config dataclass, with declared types, defaults, and normalization rules.
- [Checkpoint Formats and Compatibility](Checkpoint-Formats-and-Compatibility) — every `FORMAT` value, `quantize_config.json` fields, and HF/optimum interoperability.

## Quantization methods

- [GPTQ, GPTQv2, GPTAQ, and RTN](GPTQ) — the core Hessian/OBQ family.
- [AWQ](AWQ) — activation-aware weight quantization with scale/clip search.
- [QQQ](QQQ) — rotation-based quantization with quadratic quality.
- [VPTQ](VPTQ) — vector-quantized weights with learned codebooks.
- [ParoQuant](ParoQuant) — pairwise rotation quantization with optimized Givens rotations.
- [EXL3 (ExLlamaV3)](EXL3) — fractional bit-width quantization for the exllamav3 ecosystem.
- [FP8 and NVFP4](FP8-and-NVFP4) — FP8 weight formats, W4A-FP8 and NVFP4 activation paths.
- [GGUF](GGUF) — llama.cpp-compatible ggml block types and GGUF checkpoints.
- [BitsAndBytes](BitsAndBytes) — NF4/FP4/INT8 bitsandbytes quantization.
- [EoRA (Eigenspace Low-Rank Adapter)](EoRA) — post-quantization accuracy recovery adapters.
- [Rotations, Smoothing, and Norm Tuning](Rotation-Smoothing-and-Norm-Tuning) — Hadamard/random rotations, SmoothQuant-style smoothing, FOEM, GAR, and post-quant norm refinement.

## Using a quantized model

- [Loading and Inference](Loading-and-Inference) — `GPTQModel.load` reference, quantized-model detection, `generate()`, adapters, device maps.
- [Inference Backends](Inference-Backends) — the complete `BACKEND` enum: AUTO selection, per-backend device/arch requirements, format compatibility.
- [Kernel Backends Reference](Kernel-Backends-Reference) — per-family `qlinear` kernels (Marlin, Machete, Swordfish, ExLlama, Triton, Torch, BitBLAS, GGUF, AWQ, W4A, MLX) and their packing layouts.
- [Serving (OpenAI Server, vLLM, SGLang)](Serving) — serving quantized checkpoints through the built-in OpenAI-compatible server, vLLM, and SGLang.
- [Evaluation](Evaluation) — perplexity, MMLU-Pro, lm-eval, and accuracy-validation tooling.
- [Troubleshooting and FAQ](Troubleshooting-and-FAQ) — environment variables, common errors, and compatibility pitfalls.

## Platform support

- [Memory, Offload, and Multi-GPU](Memory-Offload-and-Multi-GPU) — VRAM strategies, DeviceThreadPool, LazyTurtle, disk offload, multi-GPU quantization.
- [MLX (Apple Silicon)](MLX-Apple-Silicon) — the complete MLX backend and `GPTQModel.quantize_mlx`.
- [Hugging Face Integration](HuggingFace-Integration) — transformers/optimum compatibility, hub uploads, PEFT, hf_kernels.
- [Multimodal and MoE Models](Multimodal-and-MoE-Models) — vision/audio towers and mixture-of-experts quantization.

## Internals

- [Quantization Lifecycle](Quantization-Lifecycle) — the `quantize()` pipeline: input capture, layer/subset stages, checkpoints, and resume.
- [Looper Processors](Looper-Processors) — reference for every `LoopProcessor` implementation.
- [Model Definitions and Module Tree](Model-Definitions-and-Module-Tree) — `BaseQModel`, `MODEL_MAP`, loader/writer, and adding a new architecture.
- [Developer Guide](Developer-Guide) — repo layout, tests, CI, and how to add a method, backend, or model.

---

*Documentation verified against GPTQModel 7.7.0 (`dc9421a`). [GitHub repository](https://github.com/ModelCloud/GPTQModel) · [PyPI](https://pypi.org/project/gptqmodel/)*
