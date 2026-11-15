# GPT-QModel Documentation

<!-- navigation:start -->
<details>
<summary>On this page</summary>

- [Workflow at a glance](#workflow-at-a-glance)
- [Find your starting point](#find-your-starting-point)
- [Getting started](#getting-started)
- [Quantization methods](#quantization-methods)
- [Complementary configs](#complementary-configs)
- [Using a quantized model](#using-a-quantized-model)
- [Platform support](#platform-support)
- [Internals](#internals)
- [Documentation scope](#documentation-scope)

</details>
<!-- navigation:end -->

GPT-QModel is an extensible platform for LLM quantization, calibration, validation, and deployment across diverse hardware accelerators. This wiki is the full documentation site: it covers the concepts behind quantization, every supported quantization method, the complete `QuantizeConfig` surface, the quantize→save→load→inference lifecycle, every inference kernel backend, and the internals needed to extend the project.

New here? Read **[What is Quantization?](What-Is-Quantization)** for the concepts (W4A16, group size, symmetric vs asymmetric), then **[Installation and Quickstart](Installation-and-Quickstart)** for a runnable end-to-end workflow.

<!-- workflow:start -->
## Workflow at a glance

![From source model to deployment. Choose a preparation path, then save, reload, evaluate, and deploy.](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/home.svg)

**Reading the diagram:** The first two lanes are alternatives; both continue into the final lane. Existing quantized models start at Reload. Resume checkpoints are separate from inference exports.

<details>
<summary>Text version of the workflow</summary>

- **Prepare a quantized model — calibration-based methods:** Load source + config → Prepare calibration → Quantize.
- **Prepare a quantized model — calibration-free methods:** Load source + config → Read source weights → Convert and pack.
- **After either preparation path:** Save → Reload → Evaluate → Generate or serve.

</details>

[Open full-size SVG](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/home.svg)
<!-- workflow:end -->

## Find your starting point

| I want to… | Start here | Continue with |
| --- | --- | --- |
| Understand W4A16, W8A8, groups, and scales | [What is Quantization?](What-Is-Quantization) | [Methods](#quantization-methods) · [Configuration](QuantizeConfig-Reference) |
| Quantize my first model | [Installation and Quickstart](Installation-and-Quickstart) | [Quantization Lifecycle](Quantization-Lifecycle) · [Evaluation](Evaluation) |
| Load an existing quantized model | [Loading and Inference](Loading-and-Inference) | [Inference Backends](Inference-Backends) · [Serving](Serving) |
| Choose hardware or solve a compatibility error | [Packing Formats](Packing-Formats-and-Compatibility) | [Kernel Reference](Kernel-Backends-Reference) · [Troubleshooting](Troubleshooting-and-FAQ) |
| Reduce memory use or resume interrupted work | [Memory, Offload, and Multi-GPU](Memory-Offload-and-Multi-GPU) | [Checkpoint and resume lifecycle](Quantization-Lifecycle#9-checkpoints-and-continuationresume) |
| Add a model, method, or kernel | [Developer Guide](Developer-Guide) | [Model Definitions](Model-Definitions-and-Module-Tree) · [Looper Processors](Looper-Processors) |

**Keep three choices separate:** the **method** computes a quantized representation, the **format** defines its saved tensors, and the **backend** executes it. Changing a backend is not a new quantization method. Calibration is required by some methods, not all.

## Getting started

- [What is Quantization?](What-Is-Quantization) — core concepts: PTQ vs QAT, weight-only vs weight+activation, W4A16/W8A8 notation, group size, sym/asym, packing and dequant math.
- [Installation and Quickstart](Installation-and-Quickstart) — install paths, extras, hardware requirements, and a complete quantize→save→load→generate walkthrough.
- [QuantizeConfig Reference](QuantizeConfig-Reference) — every field of `BaseQuantizeConfig`/`QuantizeConfig` and every sub-config dataclass, with declared types, defaults, and normalization rules.
- [Packing Formats and Compatibility](Packing-Formats-and-Compatibility) — every `FORMAT` value, `quantize_config.json` fields, and HF/optimum interoperability.

## Quantization methods

- [MACaQ](MACaQ) — calibrated MXFP4 weights and activations (W4A4), with Torch, CUDA/ROCm Triton, and Apple Silicon MLX inference.
- [GPTQ, GPTAQ, and RTN](GPTQ) — calibrated Hessian-based solvers, GPTQ serialization variants, and calibration-free round-to-nearest.
- [AWQ](AWQ) — activation-aware weight quantization with scale/clip search.
- [QQQ](QQQ) — Hessian-compensated 4-bit weights and dynamic INT8 activations; no automatic model rotation.
- [VPTQ](VPTQ) — vector-quantized weights with learned codebooks.
- [ParoQuant](ParoQuant) — pairwise rotation quantization with optimized Givens rotations.
- [EXL3 (ExLlamaV3)](EXL3) — integer trellis-width quantization with per-module mixed-width allocation for the exllamav3 ecosystem.
- [FP8 and NVFP4](FP8-and-NVFP4) — FP8 weight formats, W4A-FP8 and NVFP4 activation paths.
- [NF12](NF12) — calibration-free, lossless BF16 weight compression with CUDA, RDNA4 HIP, and Torch codec paths.
- [Tenstorrent and Block-Float Checkpoints](Tenstorrent) — packed GPTQ on XLA/TTNN, native `bf4_b`/`bf8_b` conversion, and CUDA/ROCm/standalone CPU execution.
- [Native TT Llama execution](Tenstorrent#device-resident-llama-prefill-and-decode) — explicit out-axis checkpoints, sequential GPTQ conversion, paged KV, chunked prefill, and traced greedy decode; separate from the GPTQ backends and HTTP server.
- [GGUF](GGUF) — GGML block types, GPT-QModel checkpoint directories, and eligible `.gguf` import paths; not a standalone `.gguf` exporter.
- [BitsAndBytes](BitsAndBytes) — NF4/FP4/INT8 bitsandbytes quantization.
- [GSQ](GSQ) — opt-in scalar refinement, staged dense-Llama/Qwen3 training, staged GPTQ per-block/per-projection RCO, and separate [reconstruction allocation for AWQ/EXL3/GGUF](GSQ#format-aware-allocation-for-awq-exl3-and-gguf) under packed-weight budgets.

## Complementary configs

Config modifiers that attach to several quantization lifecycles rather than standalone methods.

- [Rotations, Smoothing, and Norm Tuning](Rotation-Smoothing-and-Norm-Tuning) — Hadamard/random rotations, weight-block smoothing, FOEM, GAR, and post-quant norm refinement.
- [EoRA (Eigenspace Low-Rank Adapter)](EoRA) — post-quantization accuracy recovery adapters.
- [MSEConfig (`mse=`)](QuantizeConfig-Reference#mseconfig) — calibration-workspace budgets and MSE objective controls shared across methods.
- [Automatic source storage (`auto_dtype_cast=`)](NF12#automatic-nf12-source-storage-during-quantization) — default lossless NF12 storage for eligible calibration sources; original source bits are restored before quantization, independently of the requested output format. Use `"off"` to keep dense sources.
- [SmootherConfig / Smooth* descriptors](QuantizeConfig-Reference#every-smooth-method) — clip/smoothing methods (SmoothPercentile, SmoothPercentileAsymmetric, SmoothMAD, SmoothMSE, SmoothOutlier, SmoothSoftNorm, SmoothLog, SmoothRowCol) usable with any lifecycle that accepts preprocessors.

## Using a quantized model

- [Loading and Inference](Loading-and-Inference) — `GPTQModel.load` reference, quantized-model detection, `generate()`, adapters, device maps.
- [Post-quantization Projection Fusion](Projection-Fusion) — opt-in QKV/gate-up execution, plan inspection, model qualification, native backend limits, and packed-weight storage.
- [Inference Backends](Inference-Backends) — the complete `BACKEND` enum: AUTO selection, per-backend device/arch requirements, format compatibility.
- [Kernel Backends Reference](Kernel-Backends-Reference) — per-family `qlinear` kernels (Marlin, Machete, Swordfish, ExLlama, Triton, Torch, BitBLAS, GGUF, AWQ, W4A, MLX) and their packing layouts.
- [Serving (OpenAI Server, vLLM, SGLang)](Serving) — serving quantized checkpoints through the built-in OpenAI-compatible server, vLLM, and SGLang.
- [Evaluation](Evaluation) — perplexity, MMLU-Pro, lm-eval, and accuracy-validation tooling.
- [Troubleshooting and FAQ](Troubleshooting-and-FAQ) — environment variables, common errors, and compatibility pitfalls.

## Platform support

- [Memory, Offload, and Multi-GPU](Memory-Offload-and-Multi-GPU) — VRAM strategies, DeviceThreadPool, LazyTurtle, disk offload, multi-GPU quantization, and [byte-preserving checkpoint resharding](Memory-Offload-and-Multi-GPU#resharding-existing-checkpoints).
- [MLX (Apple Silicon)](MLX-Apple-Silicon) — the complete MLX backend and `GPTQModel.quantize_mlx`.
- [Hugging Face Integration](HuggingFace-Integration) — transformers/optimum compatibility, hub uploads, PEFT, hf_kernels.
- [Supported Models](Supported-Models) — the complete model registry: every supported `model_type`, its creator, Hugging Face base weights, and definition class.
- [Multimodal and MoE Models](Multimodal-and-MoE-Models) — vision/audio towers and mixture-of-experts quantization.

## Internals

- [Quantization Lifecycle](Quantization-Lifecycle) — the `quantize()` pipeline: input capture, layer/subset stages, checkpoints, and resume.
- [Looper Processors](Looper-Processors) — reference for every `LoopProcessor` implementation.
- [Model Definitions and Module Tree](Model-Definitions-and-Module-Tree) — `BaseQModel`, `MODEL_MAP`, loader/writer, and adding a new architecture.
- [Module Plans: API, Tags, and New Models](Module-Plan-Guide) — `model.module_plan()`, TUI/JSON inspection, checkpoint ownership, and required model-plan tests.
- [DeepSeek V4.1 Flash Inventory](DeepSeek-V4.1-Flash-Module-Inventory) — pinned checkpoint paths, optional branches, and remaining integration requirements.
- [Developer Guide](Developer-Guide) — repo layout, tests, CI, and how to add a method, backend, or model.

---

## Documentation scope

These pages describe [GPT-QModel 7.11.0 at source revision `1acb30fe9`](https://github.com/ModelCloud/GPTQModel/tree/1acb30fe920ce097a0a04686f1ba2dee84416287). Examples and support tables are version-scoped; an accepted configuration or declared device is not a guarantee that an optional native kernel works in every environment. Each reference includes source paths and compatibility caveats.

Release highlights are in the [repository README](https://github.com/ModelCloud/GPTQModel/blob/1acb30fe920ce097a0a04686f1ba2dee84416287/README.md); notes for 7.5.0 and earlier are in the [changelog archive](https://github.com/ModelCloud/GPTQModel/blob/1acb30fe920ce097a0a04686f1ba2dee84416287/docs/changelog/archive.md).

The workflow diagrams are SVGs with text alternatives. Each lane follows its arrows from left to right; the caption identifies alternatives, independent concerns, or nested loops. They complement the API references rather than replacing their validation rules.
