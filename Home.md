# 🏠 GPT-QModel Documentation

<!-- navigation:start -->
<details>
<summary>On this page</summary>

- [Find your starting point](#find-your-starting-point)
- [🧭 Read at your depth](#-read-at-your-depth)
- [Workflow at a glance](#workflow-at-a-glance)
- [Getting started](#getting-started)
- [Quantization methods](#quantization-methods)
- [Complementary configs](#complementary-configs)
- [Using a quantized model](#using-a-quantized-model)
- [Platform support](#platform-support)
- [Internals](#internals)
- [Documentation scope](#documentation-scope)

</details>
<!-- navigation:end -->

<a id="gpt-qmodel-documentation"></a>

**Make a model smaller, check what changed, and run it on a compatible runtime.** GPT-QModel brings quantization, calibration, evaluation, conversion, and inference into one workflow.

This wiki is for builders compressing their first model, operators loading existing checkpoints, and contributors extending model or kernel support. Start with your task; the implementation details are here when you need them.

## Find your starting point

| I want to… | Start here | Then |
| --- | --- | --- |
| Understand quantization without getting lost in jargon | [What is Quantization?](What-Is-Quantization) | [Choose a method and dtype](Choosing-a-Method-and-Dtype) |
| Pick a recipe for my hardware and data | [Choosing a Method and Dtype](Choosing-a-Method-and-Dtype) | [Dtypes and Formats](Dtypes-and-Formats) · [Backends](Inference-Backends) |
| Quantize my first model | [Installation and Quickstart](Installation-and-Quickstart) | [Lifecycle](Quantization-Lifecycle) · [Evaluation](Evaluation) |
| Run a checkpoint I already have | [Loading and Inference](Loading-and-Inference) | [Packing compatibility](Packing-Formats-and-Compatibility) · [Serving](Serving) |
| Fit a larger model or resume work | [Memory, Offload, and Multi-GPU](Memory-Offload-and-Multi-GPU) | [Lifecycle and recovery](Quantization-Lifecycle) |
| Fix unexpected output or a loading error | [Troubleshooting and FAQ](Troubleshooting-and-FAQ) | [Evaluation](Evaluation) · [Supported Models](Supported-Models) |
| Add a model, method, or backend | [Developer Guide](Developer-Guide) | [Module plans](Module-Plan-Guide) · [Processors](Looper-Processors) |

## 🧭 Read at your depth

1. **Choose and understand:** plain-English value, audience, decision tables, prerequisites, and honest limits.
2. **Use it:** practical load → quantize/convert → save → reload examples, with hardware and calibration requirements.
3. **Go deeper:** intuition, defined math/number representations, advanced configuration, internals, and source/research citations.

Method pages follow this progression while retaining their detailed references. Short calibration strings are **API demos**, never accuracy recipes. For real decisions, use representative calibration and disjoint evaluation data.

> **Keep the layers separate:** an algorithm chooses weights; a number representation defines their values; a checkpoint layout/container stores them; a backend executes them. GSQ refinement, EoRA adapters, and fusion are additional choices—not replacement dtypes.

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

## Getting started

- [What is Quantization?](What-Is-Quantization) — storage/quality tradeoffs, W4A16 notation, groups, and scalar reconstruction.
- [Choosing a Method and Dtype](Choosing-a-Method-and-Dtype) — hardware-aware and calibration-aware shortlists, without universal rankings.
- [Dtypes and Formats](Dtypes-and-Formats) — source versus stored versus activation dtype; nominal payload versus actual memory.
- [Installation and Quickstart](Installation-and-Quickstart) — prerequisites and first end-to-end workflow.
- [QuantizeConfig Reference](QuantizeConfig-Reference) — exported configs, fields, defaults, and normalization.
- [Packing Formats and Compatibility](Packing-Formats-and-Compatibility) — saved tensor contracts and interoperability.

## Quantization methods

| Your direction | Full guides: practical examples → intuition/math → advanced controls |
| --- | --- |
| Scalar integer quantization | [GPTQ / GPTAQ / G2PTQ / RTN](GPTQ) · [JointQ](JointQ) · [ADMM-Q](GPTQ#enable-admm-q) · [OSTQuant](Rotation-Smoothing-and-Norm-Tuning#ostquant-before-gptq) · [AWQ](AWQ) |
| Existing FP8 weights | [FP8 loading](FP8-and-NVFP4#load-and-select-a-backend) (load-only) |
| Four-bit floating-point weights | [NVFP4 with Schur Replay](FP8-and-NVFP4#nvfp4-weight-only-quantization) · [MACaQ / MXFP4](MACaQ) |
| Low-precision activations | [QQQ: INT4 + INT8](QQQ) · [MACaQ: MXFP4](MACaQ) · [TWLA: ternary weights + 2/4/6/8-bit activations](TWLA#configuration) · [FP8 and NVFP4 streams](FP8-and-NVFP4) |
| Alternative low-bit representations | [EXL3](EXL3) · [FITQ](FITQ) · [VPTQ](VPTQ) · [LLVQ](LLVQ) · [Tetra](Tetra) · [TWLA](TWLA) · [Paro](ParoQuant) |
| Calibration-free weight packing | [SINQ](SINQ) · [BitsAndBytes NF4 / FP4 / INT8](BitsAndBytes) · [FTQ](FTQ) · [CPTC direct packing](CPTC) · [GGUF block families](GGUF) · [RTN](GPTQ) |
| Exact BF16 weight compression | [NF12](NF12) — variable escape overhead; not guaranteed fixed-size lossy 12-bit quantization |
| Exact FP32 or FP64 weight compression | [NF28 and NF57](NF28-and-NF57) — standalone codecs and packed projections |
| Shared-exponent block floats / card execution | [Tenstorrent](Tenstorrent) — distinguish model checkpoints, native card routes, and standalone CPU `bf8_b` / `bf4_b` / `bf2_b` kernels |
| Runtime attention-cache compression | [TurboQuant and SealKV for softmax attention](TurboQuant) · [LeapQuant for recurrent state](LeapQuant) |

GGUF is not one dtype. FP4, NF4, MXFP4 and NVFP4 are not interchangeable. See [Dtypes and Formats](Dtypes-and-Formats) before comparing bit-width labels.

## Complementary configs

- [CalibrationConfig](Quantization-Lifecycle#calibrationconfig-data-and-policy) — data, packing, batching, ordering, attention-sink policy, [disk-backed layer inputs](Memory-Offload-and-Multi-GPU#spill-calibration-layer-inputs-to-disk), and migration from removed calibration keywords.
- [GSQ](GSQ) — eligible scalar refinement, staged training and format-aware reconstruction allocation.
- [EoRA](EoRA) — low-rank error recovery on supported calibrated paths.
- [Rotations, Smoothing, and Norm Tuning](Rotation-Smoothing-and-Norm-Tuning) — optional preprocessing/recovery and lifecycle limits.
- [Projection Fusion](Projection-Fusion) — opt-in packed-layout execution, not a new checkpoint format.
- [MSEConfig](QuantizeConfig-Reference#mseconfig) and [smoothing descriptors](QuantizeConfig-Reference#every-smooth-method) — detailed controls.
- [Automatic NF12 source storage](NF12#automatic-nf12-source-storage-during-quantization) — independent of final output format.

## Using a quantized model

- [Loading and Inference](Loading-and-Inference) — detection, placement, generation, and adapter loading.
- [LeapQuant](LeapQuant) — opt-in recurrent-state compression for supported linear-attention models.
- [Inference Backends](Inference-Backends) — AUTO selection and per-backend requirements.
- [Kernel Backends Reference](Kernel-Backends-Reference) — packed operators, native constraints, and portable paths.
- [Serving](Serving) — built-in OpenAI-compatible server and external engines.
- [Evaluation](Evaluation) — dense baselines, held-out metrics, and reproducible comparisons.
- [Troubleshooting and FAQ](Troubleshooting-and-FAQ) — compatibility, memory, calibration, and runtime controls.

## Platform support

**NVIDIA CUDA and AMD ROCm are distinct support families.** A Triton implementation or Torch `cuda` device name is not proof of every vendor/architecture's support. Check the selected backend's actual declarations and architecture/dtype/shape gates. A support claim is not benchmark or numerical qualification.

- [Memory, Offload, and Multi-GPU](Memory-Offload-and-Multi-GPU) — placement, calibration memory, offload, and resharding.
- [MLX / Apple Silicon](MLX-Apple-Silicon) — native packed inference and MLX quantization.
- [Tenstorrent](Tenstorrent) — vendor runtime prerequisites and separate execution routes.
- [Hugging Face Integration](HuggingFace-Integration) — Transformers, Hub, PEFT, and interoperability.
- [Supported Models](Supported-Models) — registry and model-definition lookup; not every model × method × backend combination.
- [Multimodal and MoE Models](Multimodal-and-MoE-Models) — modality inputs, expert coverage, and replay caveats.

## Internals

For contributors and readers debugging the pipeline; you do not need these pages to run your first model.

- [Quantization Lifecycle](Quantization-Lifecycle) — capture, solve, replay, packing, and recovery.
- [Looper Processors](Looper-Processors) — processor ownership, inputs/outputs, and extension boundaries.
- [Model Definitions and Module Tree](Model-Definitions-and-Module-Tree) — wrappers, explicit declarations, loading and writing.
- [Module Plans: API, Tags, and New Models](Module-Plan-Guide) — inspect a plan, declare weight ownership, and validate a new model.
- [DeepSeek V4.1 Flash](DeepSeek-V4.1-Flash-Module-Inventory) — load published checkpoints, quantize selected projections, and inspect weight ownership.
- [Developer Guide](Developer-Guide) — source map, tests, and contributor workflows.

## Documentation scope

The main branch declares [GPT-QModel 8.0.0 (development)](https://github.com/ModelCloud/GPTQModel/blob/f9b3ee001afecce9c5309f953dbdc7a04d8fba40/gptqmodel/version.py) at [source revision `f9b3ee001`](https://github.com/ModelCloud/GPTQModel/tree/f9b3ee001afecce9c5309f953dbdc7a04d8fba40). Individual pages and historical measurements have their own source pins. Check the source matching your installed version for exact behavior.

[GPT-QModel 7.15.0](https://pypi.org/project/gptqmodel/7.15.0/) includes [NF28 and NF57 lossless packing](NF28-and-NF57), [per-token calibration policies](GPTQ#exclude-bos-attention-sinks-during-calibration), [LLVQ 2-bit quantization with CUDA and ROCm acceleration](LLVQ), [standalone checkpoint conversion and inference](Loading-and-Inference#standalone-4-bit-inference), [SealKV cache compression](TurboQuant#sealkv), [continuous generation across native model families](Serving#continuous-generation), and [Qwen4 MoE Engram table quantization](Multimodal-and-MoE-Models#compress-qwen4-moe-engram-tables).

See the [7.15.0 release notes](https://github.com/ModelCloud/GPTQModel/blob/f9b3ee001afecce9c5309f953dbdc7a04d8fba40/docs/changelog/recent.md#7150) for the full list. The [7.14.0 highlights](https://github.com/ModelCloud/GPTQModel/blob/f9b3ee001afecce9c5309f953dbdc7a04d8fba40/README.md#L51-L62) cover [SINQ and A-SINQ](SINQ), [TWLA](TWLA), [Tetra](Tetra), [TurboQuant KV-cache compression](TurboQuant), the [`package()` API](GGUF#export-a-standalone-gguf-file-for-llamacpp), and [native weight loading and placement](Loading-and-Inference).

Set [`CalibrationConfig(spill_path=...)`](Memory-Offload-and-Multi-GPU#spill-calibration-layer-inputs-to-disk) to store eligible calibration activations on disk. [Per-layer checkpoint saves](Packing-Formats-and-Compatibility#writer-behavior-and-container-files) are available again with `model.save(..., split_by="layer")`. Keep the default `split_by=None` for SGLang.

For release history, see [GitHub Releases](https://github.com/ModelCloud/GPTQModel/releases) and [earlier release notes](https://github.com/ModelCloud/GPTQModel/blob/f9b3ee001afecce9c5309f953dbdc7a04d8fba40/docs/changelog/recent.md).

Workflow SVGs have text alternatives. Their lanes describe alternatives, independent concerns, or nested loops; they complement rather than replace API validation rules.
