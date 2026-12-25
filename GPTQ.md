# GPTQ, GPTAQ, G2PTQ, ADMM-Q, and RTN ⚖️

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [Overview](#overview)
- [Usage](#usage)
- [Workflow at a glance](#workflow-at-a-glance)
- [Concepts](#concepts)
- [Configuration reference](#configuration-reference)
- [Implementation internals](#implementation-internals)
- [Looper integration](#looper-integration)
- [Quantization protocol: algorithm versus representation](#quantization-protocol-algorithm-versus-representation)
- [Accuracy and low-precision activations](#accuracy-and-low-precision-activations)
- [GSQ refinement](#gsq-refinement)
- [Pitfalls and edge cases](#pitfalls-and-edge-cases)
- [Source files](#source-files)
- [See also](#see-also)

</details>
<!-- navigation:end -->

Compress model weights with a recipe that matches your calibration budget. **For model authors choosing a first low-bit checkpoint:** start with GPTQ, compare RTN as a simple baseline, and explore GPTAQ when native-versus-quantized input drift deserves extra work and memory.

<a id="gptq-gptaq-and-rtn"></a>
<a id="gptq-gptaq-g2ptq-and-rtn"></a>

## Overview

### 🧭 Which route fits your job?

| Choose | Choose this when… | Consider another path when… |
| --- | --- | --- |
| **GPTQ** | You can provide representative calibration and want second-order weight-error compensation | You have no calibration data → RTN; your deployment expects AWQ layouts → [AWQ](AWQ) |
| **GPTAQ** | You want to test a native-input correction for drift introduced by quantized replay, and can afford its extra state | Memory is tight, or you need ordinary GPTQ's chunked/shared Hessian or low-sample/NaN recovery policies → GPTQ |
| **[G2PTQ](#enable-g2ptq)** | You want to test block-level gradient compensation with a GPTQ checkpoint | You need to avoid differentiable block replay during calibration → GPTQ |
| **[JointQ](JointQ)** | You want to refine group scales and integer codes together using the calibration Hessian | You need a lower-cost solve → GPTQ |
| **[ADMM-Q](#enable-admm-q)** | You want to compare an iterative whole-layer Hessian solve using the same GPTQ packing | You need a single-pass weight solve → GPTQ |
| **RTN** | You need a calibration-free rounding baseline or a quick compatible export | Low-bit quality matters enough to collect calibration → compare GPTQ/AWQ on held-out data |

**Your route:** 🧭 [Compare the algorithms](#overview) · 🚀 [Quantize a model](#usage) · 🔬 [Math and intuition](#concepts), [controls](#configuration-reference), and [internals](#implementation-internals).


GPT-QModel provides these related weight-quantization paths:

| Path | Configuration | Calibration | What it optimizes |
| --- | --- | --- | --- |
| GPTQ | `GPTQConfig(...)` | Required | Layer-output reconstruction using input second-order statistics and compensation of rounding errors in the remaining weights |
| GPTAQ | `GPTQConfig(gptaq=GPTAQConfig(...))` | Required, including a native-input reference pass | GPTQ-style reconstruction plus a correction for the difference between native and replayed inputs |
| G2PTQ | `GPTQConfig(g2ptq=G2PTQConfig(...))` | Required, including differentiable block replay | GPTQ's second-order update plus a first-order correction bounded by a per-row trust region |
| JointQ | `GPTQConfig(jointq=JointQConfig(...))` | Required | Hessian-weighted reconstruction through coupled scale and integer refinement |
| ADMM-Q | `ADMMQConfig(...)` | Required | Hessian-weighted layer reconstruction with alternating continuous updates and discrete grid projections, followed by optional PairSwap refinement |
| RTN | `RTNConfig(...)` | Not required | Direct round-to-nearest weight quantization, optionally with weight-range smoothing/search; no Hessian |

These are **quantization algorithms**, not inference kernels. Quantization produces rounded weights and scale/zero/group metadata; packing then encodes them for a checkpoint and runtime backend. RTN can produce a GPTQ-format checkpoint without running the GPTQ algorithm. Similarly, GPTAQ still belongs to the `METHOD.GPTQ` family. `RTNConfig` also uses `METHOD.GPTQ`; there is no `METHOD.RTN`. Its `uses_weight_only_lifecycle()` selects the calibration-free path, while the export format determines the checkpoint's method family.

The name **GPTAQ** needs particular care:

- The activation-aware algorithm is implemented by `GPTAQ` in `gptqmodel/quantization/gptaq.py`. Select it with `gptaq=GPTAQConfig(...)`.
- `FORMAT.GPTQ_V2`, whose string value is `"gptq_v2"`, is a **checkpoint zero-point convention**. It is not a switch for the GPTAQ algorithm.
- There is **no `v2` field** in the current `GPTQConfig`. Do not copy `v2=True` from a different API or an older example into a current configuration.

This page describes public source revision [`0df23ef0a`](https://github.com/ModelCloud/GPTQModel/tree/0df23ef0a7cea28d2ed2682f92708077970a28e4). The method-specific configuration API, protocol compiler, and W4A policies below should be read in that source context. See [Installation and Quickstart](Installation-and-Quickstart) for installation and [QuantizeConfig Reference](QuantizeConfig-Reference) for the complete shared configuration surface.

## Usage

### ✅ Before you start

Install a matching GPT-QModel environment and choose an accessible [supported model](Supported-Models). The examples use a local `./source-model` directory. For GPTQ/GPTAQ, create `calibration.txt` with one representative text sample per line; do not use evaluation examples as calibration. Samples of 10 tokens or fewer are dropped by the default length filter.

Plan space for source weights, the dense input-width-squared Hessian and factorization workspace, and (for GPTAQ) native-reference state. Offload and Hessian chunking help particular allocations; they do not cap total memory. Check [NVIDIA CUDA and AMD ROCm backend contracts](Kernel-Backends-Reference) separately; an available Triton installation is not a hardware-support matrix.

The examples use exported config classes from [`gptqmodel.quantization`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/__init__.py). Start with a compatible saved layout, then select an inference backend; neither `gptq_v2` nor a backend name chooses GPTAQ for you.


### Quantize a model with GPTQ

Use representative calibration text from the deployment domain. The example reads your finite calibration file. Use real task-relevant text; a few synthetic strings would only demonstrate the API, not establish accuracy.

```python
from pathlib import Path
from gptqmodel import CalibrationConfig, GPTQModel
from gptqmodel.quantization import GPTQConfig

calibration_texts = [
    text for text in Path("calibration.txt").read_text(encoding="utf-8").splitlines()
    if text.strip()
]
qcfg = GPTQConfig(
    bits=4,
    group_size=128,
    sym=True,
    true_sequential=True,
)

model = GPTQModel.load("./source-model", quantize_config=qcfg)
model.quantize(CalibrationConfig(dataset=calibration_texts, batch_size=1))
model.save("./model-gptq")
```

This keeps the current default group-aware ordering. For classic global act-order, specify:

```python
qcfg = GPTQConfig(
    bits=4,
    group_size=128,
    desc_act=True,
    act_group_aware=False,
    static_groups=True,
    true_sequential=True,
    damp_percent=0.05,
    damp_auto_increment=0.01,
)
```

For an explicitly natural-order experiment, set both `desc_act=False` and `act_group_aware=False`. Change one factor at a time when comparing accuracy.

### Enable GPTAQ

An effective `GPTAQConfig(alpha=0)` uses the plain GPTQ recurrence and skips native-input capture and the activation-difference matrix. A nonzero per-module `dynamic` GPTAQ override can still require the model-wide capture pass. GPTAQ and FOEM accumulate native calibration products in FP32 under autocast. [Capture policy](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/config.py) · [GPTAQ calibration statistics](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/gptaq.py) · [FOEM calibration statistics](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/foem.py)

Reuse the calibration-file preparation from the GPTQ example; the top-level `gptaq` setting enables the required native-reference capture.

```python
from gptqmodel import CalibrationConfig, GPTQModel
from gptqmodel.quantization import GPTAQConfig, GPTQConfig

qcfg = GPTQConfig(
    bits=4,
    group_size=128,
    act_group_aware=False,
    gptaq=GPTAQConfig(alpha=0.25, device="cpu"),
)
model = GPTQModel.load("./source-model", quantize_config=qcfg)
model.quantize(CalibrationConfig(dataset=calibration_texts))
model.save("./model-gptaq")
```

The model lifecycle inserts native input capture; do not bypass it by constructing an unprepared `GPTAQ` task and assuming its reference inputs will exist. Ordinary GPTQ and GPTAQ both reject a missing calibration dataset at the model API level. GPTAQ and FOEM support classic `desc_act`, group-aware `act_group_aware`, or natural order. An explicit `act_group_aware=False` in an example selects natural order when `desc_act=False`; it is not a GPTAQ requirement.

### Enable G2PTQ

Grouped G2PTQ recovers finite Fisher statistics if the FP32 sum overflows while averaging a matrix with its transpose or computing the mean of its live diagonal. It rescales affected groups by powers of two on the Hessian's device before factorization, then restores the factor's scale for the solve. [Grouped G2PTQ solver](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/g2ptq.py)

G2PTQ uses the smallest positive normal value of the working dtype to guard the inverse Hessian diagonal. This preserves valid FP64 diagonals below the FP32 normal range. G2PTQ retries the trust-region ratio in host FP64 if the FP32 quadratic bounds become nonfinite. The solve still uses the configured working representation. [G2PTQ trust-region feedback](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/g2ptq.md)

G2PTQ refreshes a grouped Fisher Hessian and a weight gradient before quantizing each decoder block or sequential subset. Intermediate blocks use block-output mean squared error (MSE). With `kl_last_block=True` (the default), the final Transformer block uses a KL objective on logits from the model's final norm, when declared, and a supported output head. This applies even if the output head stays dense. A head being quantized separately can use KL directly on its logits. Set `kl_last_block=False` to use MSE throughout.

The final-block path supports a linear, `Conv1D`, or tied-embedding head. If the path is unavailable, for example because the model definition preprocesses head inputs through a custom hook, G2PTQ warns once and uses block-wise MSE for that block. The differentiable replay runs during quantization. The result uses the selected GPTQ checkpoint layout, records the solver settings under `meta.g2ptq`, and loads with compatible GPTQ backends.

Reuse the representative `calibration_texts` from the GPTQ example. `seed` controls the Fisher noise and KL label draws for block refresh. It defaults to `0`. The draws are derived from that seed and the layer index, independently of the global PyTorch RNG.

```python
from gptqmodel import CalibrationConfig, GPTQModel
from gptqmodel.quantization import G2PTQConfig, GPTQConfig

config = GPTQConfig(bits=4, group_size=128, g2ptq=G2PTQConfig(seed=0))
model = GPTQModel.load("Qwen/Qwen2.5-0.5B-Instruct", quantize_config=config)
model.quantize(CalibrationConfig(dataset=calibration_texts))
model.save("qwen2.5-0.5b-g2ptq")
```

A module missing either its grouped Hessians or its weight gradient uses GPTQ compensation. Look for the `G2PTQ: Module ... has no block statistics` warning after a direct `hf_quantize()` solve or a missed refresh. Standard GPTQ fallback cases, such as zero samples or calibration below the fallback threshold, keep their usual handling. A failed replay also logs a warning for the affected block. See the [configuration fields](QuantizeConfig-Reference#g2ptqconfig), [G²PTQ paper](https://arxiv.org/abs/2609.31009), and [repository benchmarks and replay details](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/g2ptq.md).

G2PTQ evaluates the per-row trust region from the grouped Cholesky factors, avoiding a separate dense inverse Hessian per group during the column pass. [G2PTQ solver](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/g2ptq.py)

If a memory allocation fails during the grouped column pass on CUDA or ROCm, G2PTQ restarts the pass once on CPU using the weights from before the pass began. Other block-pass errors propagate. A NaN loss with fallback configured restores the captured Hessian diagonal and retries through GPTQ's mock-quantization path. With fallback disabled, a NaN loss raises `ValueError`.

Grouped G2PTQ keeps the Fisher capture product and the solver's trust-region and feedback math in FP32 under model autocast. It writes each inverse factor into the grouped tensor as it is computed and skips the first-order feedback workspace when that correction is disabled. [Capture](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/looper/g2ptq_processor.py) · [Solver](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/g2ptq.py)

When requantizing endpoints, G2PTQ skips grouped replay for token-ID embedding tables and quantizes them with plain GPTQ. An eligible linear output head still runs the G2PTQ refresh with head preprocessing and uses the KL objective by default. This also applies when `requantize(embed_quant_mode=QuantizeEmbed.BOTH)` includes both endpoint types. [Endpoint replay details](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/g2ptq.md#embedding-endpoints).

### Enable ADMM-Q

ADMM-Q uses GPTQ's calibration activations to build a Hessian for each linear layer. It alternates between a continuous Hessian-weighted update and projection onto the per-group quantization grid. The iterative solver and its scoring stay in FP32 under autocast. PairSwap then tries paired changes to nearby integer codes. For each grid start, the solver falls back to its initial round-to-nearest (RTN) projection if the final reconstruction objective is non-finite or worse than that baseline.

Reuse the representative `calibration_texts` from the GPTQ example.

```python
from gptqmodel import ADMMQConfig, CalibrationConfig, GPTQModel

qcfg = ADMMQConfig(bits=4, group_size=128)
model = GPTQModel.load("./source-model", quantize_config=qcfg)
model.quantize(CalibrationConfig(dataset=calibration_texts, batch_size=1))
model.save("./model-admmq")
reloaded = GPTQModel.load("./model-admmq")
```

The default configuration permits up to 300 iterations and one guarded grid refresh on stagnation per start. It enables PairSwap. Use `pairswap_mode="off"` to skip the local search. For a quality comparison, keep the calibration and packing settings fixed across solvers and evaluate the reloaded checkpoints on held-out data.

On CUDA and ROCm, PairSwap transfers seeded candidate pairs from the CPU once per round. Each batch selects and applies its winning pair on the device, breaking ties in draw order. The CPU checks for accepted moves once per round and reads the final flip count when refinement ends. The solver checks convergence only in its configured early-stop window.

ADMM-Q supports 3–8-bit weight-only quantization. GPT-QModel rejects 2 bits in ADMM-Q run configs and `dynamic` rules. Loading a legacy 2-bit ADMM-Q checkpoint also raises an error. The paper's 2-bit results use SpinQuant W2A4KV4, with rotation and quantization of both activations and the KV cache. See the [ADMM-Q paper and implementation notes](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/admmq.md).

Omitting `mse` starts with the shrink grid (`MSEConfig(norm=2.0)`) at 3 bits and the amax grid (`mse=0`) at 4–8 bits. Set `mse` explicitly to choose the primary grid. By default, `grid_search="fallback"` tries the other standard grid when the primary start falls back to RTN or fails numerically. Set `grid_search="off"` to run only the primary grid, or `grid_search="always"` to compare both standard starts on each layer and keep the lower final reconstruction objective. The configured start wins ties. An `mse` exponent other than `0.0` or `2.0` uses a single start. The perplexity benchmark accepts `--mse-norm` and `--admmq-grid-search {off,fallback,always}`. [Grid selection details](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/admmq.md#grid-start-selection) · [Benchmark](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/scripts/benchmark_admmq_ppl.py)

`adaptive_penalty=True` selects the penalty schedule per layer using the preconditioned Hessian's condition number. The solver uses the configured `rho` and `rho_update` at or below `5e4`. Above `5e4`, it uses `rho=0.05`, and above `3e5` it uses `rho=0.01`. Both overrides use `rho_update=1.05` at the configured `update_iter` interval. Set `adaptive_penalty=False` to use the configured schedule for all layers. The benchmark has the equivalent `--admmq-adaptive-penalty {on,off}` flag and defaults to `on`. Completed solves report the selected schedule in `admmq_diagnostics["rho_initial"]` and `admmq_diagnostics["rho_update"]`.

Layers that lack sufficient calibration samples use the GPTQ family's configured fallback. If the ADMM-Q solve hits a supported accelerator allocation failure, it retries on CPU with the original inputs. Eigendecomposition failure, non-finite eigenvalues, non-finite iterates, or non-finite reconstruction loss can disqualify a start. If every attempted start fails numerically, the layer uses the GPTQ RTN fallback. The per-module record gives the fallback cause in `fallback_reason`. If the fallback also returns non-finite weights, quantization raises an error. [Solver implementation](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/admmq.py)

ADMM-Q factorizes the preconditioned Hessian in FP64. Eligible small matrices use the [native CUDA or HIP eigensolver](Kernel-Backends-Reference#cuda-and-hip-linear-algebra) and other matrices use `torch.linalg.eigh`. The adaptive penalty and `pairswap_mode="auto"` use the condition number computed from those eigenvalues before the cast to the solver's working dtype. Layers on CPU, CUDA, and ROCm solve on their source device. Layers on other device families, including MPS, XPU, and NPU, run the solve on CPU and return the reconstructed weights to the source module's device for replay.

The saved checkpoint uses the selected GPTQ layout and its compatible inference backends. It publishes `quant_method="gptq"`, records `method="admmq"`, and stores the solver settings under `meta`. See the [ADMMQConfig reference](QuantizeConfig-Reference#admmqconfig) and [algorithm, paper, and benchmark results](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/admmq.md).

Both ADMM-Q grid starts use the same Hessian damping. If the FP32 mean of the Hessian diagonal overflows, the solver uses the damping calculated from an FP64 mean before eigendecomposition. [ADMM-Q solver](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/admmq.py)

#### Inspect ADMM-Q diagnostics

After `quantize()`, read `model.admmq_diagnostics` on the same model instance. `summary` reports the module names under `early_stop_layers`, `max_iter_layers`, and `rtn_fallback_layers`. Reaching `max_iter` means the solver used its full budget. The summary also reports grid refresh and PairSwap activity, finite min/median/max for iteration counts and condition numbers, and a separate `condition_number_nonfinite` count.

Each layer's `eigh_seconds` sums elapsed time across float64 factorization attempts, including failed attempts and CPU retries. CUDA and ROCm measure time with events on the current stream. CPU attempts use wall time. `eigh_seconds` is `None` when no factorization ran. The summary reports the finite min/median/max in `eigh_seconds` and the sum across layers in `eigh_seconds_total`. When timings are available, GPT-QModel logs the total, median, and maximum at info level.

```python
diagnostics = model.admmq_diagnostics
if diagnostics is not None:
    print(diagnostics["summary"]["rtn_fallback_layers"])
    for name, entry in diagnostics["layers"].items():
        print(name, entry["stop_reason"], entry["fallback_reason"])
```

`layers` uses full module names as keys. Each record includes the stop reason (`early_stop`, `max_iter`, `skipped`, or `fallback`), iteration counts, condition number, and refinement and fallback details. Grid diagnostics include `grid_candidates` for the attempted exponents, `grid_final_objectives` for completed starts, `grid_failed_starts` when a start fails numerically, and `grid_selected` when a candidate is selected. GPT-QModel logs one aggregate diagnostics warning when any module was skipped, used RTN fallback, or had a non-finite condition number.

Diagnostics are runtime-only, so a reloaded checkpoint starts with `model.admmq_diagnostics = None`. On resume, the report covers modules processed in that invocation. A fully restored run produces no new report. [Complete diagnostics schema](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/admmq.md#diagnostics).

### Quantize without calibration using RTN

This example needs the supported local source model but no calibration file. Optional refinement or preprocessing may introduce its own data requirements.

```python
from gptqmodel import GPTQModel
from gptqmodel.quantization import FORMAT, RTNConfig

qcfg = RTNConfig(bits=4, group_size=128, sym=True, format=FORMAT.GPTQ)
model = GPTQModel.load("./source-model", quantize_config=qcfg)
model.quantize()
model.save("./model-rtn")
```

This is a native weight-only lifecycle. It does not manufacture an identity Hessian or feed dummy calibration through GPTQ. It is useful as a direct rounding baseline, but its error statistic is not GPTQ's Hessian reconstruction loss. RTN raises `ValueError` before fitting a projection whose source weights contain NaN or infinity. [RTN source](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/rtn.py)

NVIDIA CUDA RTN batches independent fits for up to eight full-width groups when smoothing, GSQ, and MSE shrink search are off and at least two full groups fit the 16 MiB budget for gathered FP32 weights. A partial last group is fitted at its actual width. [RTN group fitting](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/rtn.py)

<a name="calibrate-a-local-llama-checkpoint"></a>

### Calibrate a local checkpoint

Use `gptqmodel_torch.checkpoint.quantize_checkpoint()` for standalone calibrated INT4 GPTQ on a supported floating-point safetensors checkpoint or [supported block-FP8 source](FP8-and-NVFP4#convert-released-block-fp8-checkpoints-to-int4). Calibration runs on CPU and takes an iterable of representative, unpadded token ID sequences or rectangular batches. Use one-dimensional sequences for examples of different lengths. The converter materializes one decoder layer at a time, keeps the calibration hidden states in host memory, and replays each quantized projection group before calibrating the next.

The calibration plans cover `apertus`, `apertus1p5_text`, `arcee`, `baichuan`, `bloom`, `codegen`, `cohere`, `cohere_compass_text`, `cohere2`, `ctrl`, `cwm`, `deci`, `diffllama`, `doge`, `Emu3`, `emu3_text_model`, `ernie4_5`, `exaone`, `exaone4`, `exaone4_5_text`, `falcon`, `gemma`, `gemma2`, `gemma3_text`, `glm`, `glm4`, `gpt_bigcode`, `gpt_neo`, `gpt_neox`, `gpt_neox_japanese`, `gpt_pangu`, `gpt-sw3`, `gpt2`, `gptj`, `granite`, `granite_swa`, `helium`, `hunyuan_v1_dense`, `hyperclovax`, `instella`, `internlm`, `internlm2`, `internlm3`, `iquestcoder`, `iquestloopcoder`, `jais2`, `lfm2`, `lfm3`, `llama`, `mimo`, `minicpm`, `ministral`, `ministral3`, `mistral`, `mobilellm`, `modernbert-decoder`, `mpt`, `nanochat`, `nemotron`, `nemotron-nas`, `olmo`, `olmo2`, `olmo3`, `openai-gpt`, `opt`, `persimmon`, `phi`, `phi3`, `qwen2`, `qwen2_5_vl_text`, `qwen2_vl_text`, `qwen3`, `refinedWeb`, `refinedWebModel`, `seed_oss`, `smollm3`, `stablelm`, `stablelm_epoch`, `starcoder2`, `telechat`, `vaultgemma`, `xverse`, `yi`, and `youtu`. Conversion checks that the plan covers the checkpoint's full set of packed projections. The MiniCPM plan covers dense MLP checkpoints. Use weight-only conversion for MiniCPM expert checkpoints. The Qwen2-VL and Qwen2.5-VL plans take plain token IDs for the [headless text backbones](Loading-and-Inference#qwen2-vl-text-features). Use the dense XVERSE route for calibrated GPTQ. The Doge plan covers the dense Doge-20M layout, and PanGu Alpha requires a safetensors source. [Calibration plans](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/calibration.py)

IQuest Loop Coder calibration visits each shared layer on every pass. With `loop_num=1`, it uses sequential calibration. [IQuest replay plan](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/iquestloopcoder_calibration.py)

MobileLLM calibration observes both visits to each shared layer and writes one set of packed projections for it. PanGu Alpha measures the final block’s top-query projection separately from its key and value projections. [MobileLLM replay](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/mobilellm.py) · [PanGu calibration plan](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/calibration.py)

Mixtral (`mixtral`), OLMoE (`olmoe`), PhiMoE (`phimoe`), Qwen2-MoE (`qwen2_moe`), Qwen3-MoE (`qwen3_moe`), Mellum (`mellum`), Cohere2-MoE (`cohere2_moe`), and Granite MoE (`granitemoe`, `granitemoeshared`, `granitemoe_swa`) accept `calibration_data`. It is also supported by GLM-4 MoE (`glm4_moe`), Sarvam-30B (`sarvam_moe`), Solar Open 100B (`solar_open`), dots.llm1 (`dots1`), and MiniCPM5 MoE (`minicpm5_moe`). The floating-point router selects expert token rows. Each expert's gate and up projections share a Gram matrix, and its down projection is calibrated after packing and replaying gate and up. An expert projection with no routed rows uses round-to-nearest. Shared experts calibrate on the rows that reach the shared branch. Qwen3-MoE and Mellum use dense replay in layers with dense MLPs. [Routed calibration plans](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/calibration.py)

DeepSeek V2 (`deepseek_v2`), DeepSeek V3 (`deepseek_v3`), Kimi K2 (`kimi_k2`), Sarvam-105B (`sarvam_mla`), and MiniCPM3 (`minicpm3`) support calibration of the latent attention projections followed by their dense or expert feed-forward projections. The query and first key/value projection collect from the same hidden rows. The query and key/value expansions collect separately when they receive different normalized inputs. Use `group_size=64` for the released DeepSeek V2-Lite dense down projection. [MLA calibration](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/standalone-transformers-coverage.md#routed-calibration)

GLM-5, GLM-5.1, and GLM-5.2 (`glm_moe_dsa`) use MLA calibration for their BF16 and block-FP8 layouts. In full indexer layers, the index key shares a Gram matrix with the initial MLA projections, and the index query shares one with the normalized query expansion. GLM-5.2 shared layers reuse each sample's token selections from the packed replay of the latest full indexer layer. [Calibration plans](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/calibration.py) · [GLM sparse attention](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/glm_moe_dsa.py)

Flint (`flint`) and MiMo-V2-Flash (`mimo_v2_flash`) also accept routed calibration. JetMoE (`jetmoe`) collects the shared KV projection from all calibration tokens, then fits the attention and feed-forward experts on the rows routed to each one. For each expert, GPTQ fits the output projection after replaying its packed input projection. Projections with no routed rows use round-to-nearest. [Calibration plans](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/calibration.py)

OLMo Hybrid (`olmo_hybrid`) and RecurrentGemma (`recurrent_gemma`) calibrate with each block's native attention or recurrent operator. K2-Horizon (`k2_horizon`) also calibrates MoVA's routed attention-value projections on the tokens each expert receives. An expert with no routed calibration tokens uses round-to-nearest. [Calibration plans](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/calibration.py)

Klear (`klear`), A.X-K2 (`axk2`), LongCat Flash (`longcat_flash`), and MiMo-V2.5 (`mimo_v2`) accept token ID sequences as `calibration_data`. A.X-K2 calibrates the fused query and output-gate projection together and keeps the sparse indexer dense. LongCat Flash calibrates both attention and dense MLP pairs in each block and the learned routed experts. For MiMo-V2.5 media checkpoints, feed text tokens during calibration. [Calibration plans](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/calibration.py)

Hy3 (`hy_v3`), Ricursive Ripple (`ricursive`), and Dots3 Note (`dots3_note` or `dots3_note_text`) support standalone sequential GPTQ with unpadded text token-ID rows. Hy3 calibrates grouped-query attention and routed feed-forward layers from BF16 or supported scalar-FP8 weights. Ripple calibrates the value projection on its blended input separately from query and key. Dots3 Note uses text calibration rows for both layouts and keeps its media towers and index weight projections dense. [Calibration plans](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/calibration.py)

Xing4.0 (`xing4_0`), Kolibri 1 and 1.1 (`kolibri1`, `kolibri1_1`), and Lara Mini (`lara_mini`) also accept unpadded token-ID rows in `calibration_data`. Xing4.0 replays its multistream residual mixing and expert routing. Kolibri 1.1 calibrates shared-KV consumers using the producer's packed keys and values. Lara Mini replays the recurrent, sliding, and global layers and calibrates both routed and shared expert projections. [Calibration plans](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/calibration.py)

MiniMax-Text-01 (`minimax`) accepts unpadded text token IDs. It calibrates Lightning Attention's `self_attn.fused_qkv` and `self_attn.output_gate` together before `self_attn.out`. [Calibration plan](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/calibration.py)

Brumby (`brumby`), Param2MoE (`param2moe`), and Reformer (`reformer`) accept unpadded token-ID rows. Reformer holds the LSH hash seed fixed during replay and uses `0` when the checkpoint leaves it unset. Dream (`dream`) accepts unpadded token IDs that can include the checkpoint's mask token to calibrate denoising activations. [Calibration plans](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/calibration.py) · [Dream conversion and generation](Loading-and-Inference#dream-v0-diffusion-generation)

LLaDA2 MoE (`llada2_moe`) accepts unpadded token IDs, including sequences with the checkpoint's mask token. For LLaDA2.2, provide complete routing blocks so the calibrated activations include the released blockwise expert selection. [LLaDA2 conversion and generation](Loading-and-Inference#llada2-moe-block-diffusion) · [Routing code](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/llada.py)

Qwen3-Next and Qwen3.5 text (`qwen3_next`, `qwen3_5_text`, `qwen3_5_moe_text`) accept unpadded token-ID rows. Replay covers both full-attention and gated-delta layers, including routed and shared experts where present. The converter keeps the recurrent coefficients and router weights dense. [Qwen hybrid calibration plans](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/calibration.py)

Qwen3.5 conditional generation (`qwen3_5`, `qwen3_5_moe`) accepts text token IDs or prepared media mappings in `calibration_data`. Each media row includes `input_ids`, matching `mm_token_type_ids`, and `pixel_values` with `image_grid_thw` or `pixel_values_videos` with `video_grid_thw`. Supply both pairs for a mixed row. An optional `attention_mask` must match the IDs and contain all ones. The prompt's multimodal rotary positions are used during language-layer replay, and the export preserves the vision weights in their source dtype. [Qwen3.5 media capture](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/qwen3_vl.py)

MiniCPM-V 4.6 (`minicpmv4_6`) and legacy MiniCPM-V (`minicpmv`) also accept either unpadded text token IDs or mappings with `input_ids` and the family's prepared media fields. Legacy rows use `pixel_values` and `image_bound` with `tgt_sizes` for versions 2.5 through 4.5. MiniCPM-V 4.6 uses `pixel_values` and `target_sizes` for images or `pixel_values_videos` and `target_sizes_videos` for video. The converter captures the media-conditioned embeddings before replaying the language layers. [Legacy MiniCPM-V inputs](Loading-and-Inference#legacy-minicpm-v-prepared-media) · [MiniCPM-V 4.6 inputs](Loading-and-Inference#minicpm-v-46-prepared-images-and-video) · [Calibration plans](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/calibration.py)

DeepSeek-VL2 (`deepseek_vl_v2`) accepts unpadded text token IDs or prepared image rows. For an image row, pass a mapping with `input_ids`, `images`, `images_spatial_crop`, and `images_seq_mask` in `calibration_data`. If supplied, `attention_mask` must match the IDs and contain all ones. The converter releases the vision weights after capturing the image-conditioned embeddings and replays GPTQ on the language layers. Use `group_size=64` for the published checkpoints. [Prepared image inputs](Loading-and-Inference#deepseek-vl2-prepared-image-tiles) · [Calibration plan and capture](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/calibration.py)

LLaVA-OneVision-1.5 (`llava_onevision1_5`) also accepts prepared image or video rows in `calibration_data`. Each sample can be a token-ID sequence or a mapping with `input_ids` and the [prepared media fields](Loading-and-Inference#llava-onevision-15-prepared-images-and-video). If supplied, `attention_mask` must match the IDs and contain all ones. The converter embeds the media before releasing the vision encoder and running layerwise GPTQ on the text projections. [Prepared calibration rows](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/calibration.py) · [Converter](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/checkpoint.py)

Apertus 1.5 multimodal (`apertus1p5`) accepts unpadded text token IDs and mappings with `input_ids` plus [prepared image or audio fields](Loading-and-Inference#apertus-15-prepared-images-and-audio). The multimodal tokenizers resolve the prompt's placeholder IDs to codebook tokens before language layer replay. [Calibration plan](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/calibration.py) · [Apertus media decoder](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/apertus_media.py)

Original Inkling (`inkling_text`, `inkling_mm_model`) accepts unpadded text token-ID rows. Intern-S1 and Intern-S1 Mini (`interns1`) and Ovis2.5 and Ovis2.6 (`ovis2_5`, `ovis2_6_moe`, `ovis2_6_next`) also accept mappings with `input_ids` and their prepared media tensors. Use the [Intern-S1 tile fields](Loading-and-Inference#intern-s1-and-intern-s1-mini-prepared-images-and-video) or the [Ovis patch and grid fields](Loading-and-Inference#ovis25-and-ovis26-prepared-images-and-video). If supplied, `attention_mask` must match the IDs and contain all ones. [Calibration plans](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/calibration.py)

The Moshi temporal decoder (`moshi`) also accepts unpadded token IDs or mappings with `input_ids` and matching fused `inputs_embeds`. Prepared rows use the embeddings as the calibration activations. For a composite checkpoint, pass `calibration_data` and a GPTQ checkpoint format to `quantize_moshi_temporal_checkpoint()`. For an extracted temporal decoder, use `quantize_checkpoint()`. [Converter entry points](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/checkpoint.py) · [Moshi decoder](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/moshi.py)

For MusicGen and MusicGen Melody, pass `calibration_data` and `checkpoint_format="gptq_v2"` to `quantize_musicgen_decoder_checkpoint()` for a composite checkpoint or `quantize_checkpoint()` for an extracted decoder. Each sample uses decoder-ready integer `input_ids` shaped `[num_codebooks, length]` or `[batch, num_codebooks, length]`. A mapping can include unpadded `encoder_hidden_states` shaped `[batch, source_length, hidden_size]`. MusicGen requires conditioning in at least one sample to observe cross-attention. MusicGen Melody feeds any supplied conditioning into the self-attention prefix. [Converter entry points](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/checkpoint.py) · [Codebook calibration plan](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/calibration.py)

Inkling 2 Mini and Small accept unpadded token-ID rows. Their multimodal routes (`inkling2_loop` and `inkling2`) also take mappings with `input_ids` and the [prepared image fields](Loading-and-Inference#inkling-and-inkling-2-prepared-media). Mini collects activations across repeated visits to each shared physical projection, packs those projections once, and replays the packed core before calibrating the suffix. Small advances through its packed layers in order. [Inkling 2 calibration plan](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/inkling2_calibration.py)

DiffusionGemma (`diffusion_gemma`) and Molmo3 (`molmo3`) accept unpadded text token IDs for sequential GPTQ. DiffusionGemma replays its causal encoder with the checkpoint's attention windows and expert routes. The denoiser shares the packed projections and keeps its self-conditioning MLP in floating point. For the released DiffusionGemma checkpoint use `group_size=64`. [DiffusionGemma runtime](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/diffusion_gemma.py) · [Calibration plans](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/calibration.py)

MiniMax M3 BF16, ZDTaichu-5.0, Intern-S2 Preview, Mage-VL, Agnes Flash, floating-point Kimi K2.5, Qwen-Drive, and Qwen3-Omni Thinker also accept media-conditioned calibration. Supply unpadded text token IDs or mappings with `input_ids` and the same prepared fields used for [image and video inference](Loading-and-Inference#more-prepared-image-and-video-routes) or [Qwen3-Omni Thinker](Loading-and-Inference#qwen3-omni-thinker-from-prepared-media). If supplied, `attention_mask` must match the IDs and contain all ones. [Multimodal calibration plans](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/calibration.py)

Kimi K3 calibrates the released MXFP4 source with unpadded token IDs or prepared `pixel_values` and `grid_thws`. Layerwise replay carries the attention residual blocks through each sample and excludes padding introduced by unequal media expansions from the statistics. [Kimi K3 calibration](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/kimi_k3_calibration.py)

Qwen2-VL and Qwen2.5-VL accept unpadded token IDs or prepared rows with `input_ids`, matching `mm_token_type_ids`, and image or video patches and their grids. Include `second_per_grid_ts` for Qwen2.5-VL video when supplied by the processor. Any `attention_mask` must match the IDs and contain all ones. [Image preparation](Loading-and-Inference#prepare-qwen-vl-still-images-locally) · [Calibration plans](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/calibration.py)

Nemotron-Labs Diffusion accepts unpadded text token IDs for GPTQ v2, including the model's mask token for diffusion prompts. For the VLM, pass `input_ids`, `pixel_values`, and `image_sizes`. The decoder calibrates against the projected vision embeddings. [VLM input preparation](Loading-and-Inference#nemotron-labs-diffusion-vlm) · [Calibration plans](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/calibration.py)

Prepared calibration rows also work for [MiniCPM-o](Loading-and-Inference#minicpm-o-26-and-45-prepared-media-and-pcm), [Muse Glimmer and SenseNova Loop](Loading-and-Inference#glm-53-flash-muse-glimmer-and-sensenova-loop), and [JEV and D3](Loading-and-Inference#jev-and-d3-option-scoring). [Decision Transformer](Loading-and-Inference#decision-transformer-trajectory-prediction) takes named trajectory tensors in place of token IDs.

```python
from gptqmodel_torch import load_checkpoint
from gptqmodel_torch.checkpoint import quantize_checkpoint

def convert_llama(token_id_sequences):
    output = quantize_checkpoint(
        "./dense-llama",
        "./llama-gptq",
        checkpoint_format="gptq_v2",
        calibration_data=token_id_sequences,
        group_size=128,
        damp_percent=0.01,
        desc_act=False,
    )
    return load_checkpoint(output, device="cpu")
```

The target directory must be new. Choose `checkpoint_format="gptq"` for the v1 layout or `"gptq_v2"` for v2. Damping defaults to `0.01` and accepts values in `(0, 1]`. Set `desc_act=True` to enable activation ordering. Omitting `calibration_data` uses weight-only round-to-nearest. See the [standalone checkpoint workflow](Loading-and-Inference#standalone-4-bit-inference) for loading and decoding. [Converter](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/checkpoint.py) · [Calibration loop](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/calibration.py)

For NVIDIA CUDA inference with matching FP16 or BF16 operands and autocast disabled, the standalone GPTQ linear layer keeps the reduction and bias epilogue in FP32 before casting to the activation dtype. The shared fallback uses a promoted compute dtype when the checkpoint bias is wider. [Standalone GPTQ linear](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_torch/gptq.py)

### Asymmetric weights and v2 checkpoint zeros

```python
from gptqmodel.quantization import FORMAT, GPTQConfig

qcfg = GPTQConfig(
    bits=4,
    group_size=128,
    sym=False,
    format=FORMAT.GPTQ_V2,
)
```

This selects affine asymmetric weight quantization and v2 checkpoint zero semantics. It does **not** enable GPTAQ. Conversely, `gptaq=GPTAQConfig(...)` does not require `sym=False`.

Legacy `gptq` (v1) serialization shifts packed zeros by one; loading for a v2-requiring kernel applies the corresponding correction. This matters particularly for asymmetric zero points. `MIN_VERSION_WITH_V2` is `"0.9.0"`: the loader guards asymmetric `format="gptq"` checkpoints using quantizer producer/version metadata. Its helper methods have historical names such as `is_quantized_by_gptaq()`, but the actual check is for a `gptqmodel` producer version at or above that minimum; the name is not proof that GPTAQ ran.

Do not fix compatibility by editing `checkpoint_format`, `sym`, or packed `qzeros` manually. Format conversion is bit-layout-aware; for example, INT3 zero fields can span packed words. Choose a compatible exporter/loader/backend and preserve the recorded producer metadata. See [Packing Formats and Compatibility](Packing-Formats-and-Compatibility).

When packing asymmetric GPTQ weights with FP16 replay, the packer checks the code range whose reconstruction on the supplied grid stays within FP16's finite limit (`65504`). It stores the next lower FP16 scale if rounding the supplied scale would make a code in that range decode to infinity. If the fitted range excludes a nominal endpoint and all codes in range still decode to finite values, the packer keeps the normally rounded scale. It computes the packed integer codes from the supplied scale and zero point. For wider replay dtypes, the correction applies when the full supplied grid fits FP16. [GPTQ packer](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/nn_modules/qlinear/__init__.py)

### Bound Hessian staging and enable MSE shrink search

```python
import torch
from gptqmodel.quantization import GPTQConfig, HessianConfig, MSEConfig

qcfg = GPTQConfig(
    bits=4,
    group_size=128,
    hessian=HessianConfig(
        chunk_size=1024,
        staging_dtype=torch.float32,
        dedup_shared_inputs=True,
    ),
    mse=MSEConfig(norm=2.4, grid_budget="128M"),
)
```

The example values `1024`, `2.4`, and `"128M"` are explicit choices, not project defaults. Hessian chunking bounds input-materialization work; it does **not** remove the dense `[in_features, in_features]` Gram matrix or its factorization. MSE workspace budgets are separate from Hessian memory.

| `HessianConfig` field | Default | Meaning |
| --- | --- | --- |
| `chunk_size` | `None` | Optional row-count limit for Hessian accumulation chunks |
| `chunk_bytes` | `None` | Optional chunk byte budget |
| `staging_dtype` | `torch.float32` | Staging dtype; allowed choices are `float32`, `float16`, and `bfloat16` |
| `dedup_shared_inputs` | `True` | Enable compatible shared-input Hessian reuse |

The Gram products and accumulated Hessian are float32. A lower staging dtype changes staging/storage behavior; it does not make Cholesky a low-bit operation. `chunk_size` takes precedence over `chunk_bytes` when both are set. A byte budget smaller than one row still stages at least one row. Lower-precision staging is used only for FP16/BF16 inputs, and BF16 additionally requires device support; otherwise staging falls back to FP32. These controls apply to ordinary GPTQ's accumulation, not GPTAQ's overridden recurrence.

Idle staging storage is bounded per device: the pool keeps the most recently released shape and evicts older idle shapes until their combined storage with that shape is at most twice the retained shape's idle storage. In-use buffers, the Hessian itself, and allocator reservations are outside this bound. See [staging pool source](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/gptq.py).

For embeddings, GPTQ uses a dedicated diagonal-statistics path: it counts calibration token IDs instead of constructing a dense one-hot input matrix. Internally, the embedding weight is transposed so these statistics index vocabulary/token columns. Token IDs outside `[0, num_embeddings)` are rejected. The embedding solve quantizes weight groups with the applicable ordering, restores the weight/group layout, and reports a diagonal-weighted reconstruction loss. With activation ordering, GPTQ computes the per-column error in the working order and restores the error vector to token order. This releases the original unpermuted table earlier and reduces peak memory. `static_groups=True` bypasses embedding ordering; this path does not run the dense inverse-factor/error-update loop or the ordinary early low-sample fallback. Do not interpret embedding token-frequency statistics as the dense Linear Hessian described above.

During eager CPU inference with packed GPTQ embeddings, queries of at least 1,024 token IDs can decode repeated rows once per chunk. This path applies when unique IDs account for at most 75% of the chunk and returns embeddings in the original token order. [Packed embedding row decode](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/quantized-embedding-row-decode.md#repeated-cpu-prefill-tokens)

| `MSEConfig` field | Default | Meaning |
| --- | --- | --- |
| `norm` | `0.0` | Exponent of the reconstruction-error objective; search runs when positive |
| `grid_budget` | `None` | GPTQ/quantizer vectorized shrink-grid scratch target |

At the low-level `Quantizer.configure(trits=True)` API, MSE searches three-level candidates by shrinking the positive and negative endpoints around zero. It includes the original endpoints as the starting candidate.

The implicit budget is 16 MiB on CPU and 256 MiB on non-CPU devices. Byte budgets accept nonnegative integers or strings with binary `K`, `M`, or `G` suffixes and an optional `B`. For example, `"128M"` means `128 * 2**20` bytes. `0` selects single-candidate chunks. The budget sizes individual calibration workspaces. `mse=2.4` is equivalent to `MSEConfig(norm=2.4)`. Reserve `clip_grid_budget` for AWQ configs.

<!-- workflow:start -->
## Workflow at a glance

![Three routes to rounded weights. Calibration and algorithm choice are separate from checkpoint layout.](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/gptq.svg)

**Reading the diagram:** Alternative paths, not consecutive stages. GPTQ/GPTAQ repeat per layer and subset; GPTQ_V2 selects zero-point storage, not GPTAQ.

<details>
<summary>Text version of the workflow</summary>

- **GPTQ:** Capture calibration → Build inverse factor → Round and compensate → Pack weights.
- **GPTAQ:** Capture native inputs → Compare replayed inputs → Apply GPTAQ correction → Pack weights.
- **RTN: no calibration:** Read module weights → Fit group ranges → Round directly → Pack compatible layout.

</details>

[Open full-size SVG](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/gptq.svg)
<!-- workflow:end -->

## Concepts

### 🔬 What changes from one route to another?

RTN asks which representable value is nearest to each weight. GPTQ also asks how that rounding changes outputs for the observed inputs, then adjusts weights still to be rounded. GPTAQ adds a native-input reference to address drift from quantized replay. These are local objectives: choose between them by evaluating the finished model, not by comparing unlike log-loss fields.


### From round-to-nearest to second-order reconstruction

For a linear layer, let the weight matrix have shape `[out_features, in_features]`, and let calibration inputs be rows of a matrix `X` with shape `[tokens, in_features]`. The reconstruction objective compares the original and rounded layer outputs:

$$
\min_{\widehat W}\;\lVert XW^T-X\widehat W^T\rVert_F^2.
$$

For an individual output row, the quadratic error is controlled by the input Gram matrix. GPT-QModel accumulates unnormalized `X.T @ X` contributions and materializes

$$
H=\frac{2}{N}\sum_b X_b^T X_b,
$$

where `N` is the accumulated activation-row/token count after the module-specific input reshape. This is the Hessian of the layerwise quadratic reconstruction objective, not a full-model loss Hessian obtained by backpropagation.

The optimal-brain-quantization (OBQ) idea is to round one weight coordinate and adjust the remaining coordinates using inverse-Hessian information. GPTQ applies that idea across output rows together, in a shared column order, and batches the expensive updates into blocks. RTN instead rounds each group without compensating the other columns for the introduced error.

Practical consequences:

- Calibration inputs affect GPTQ's result even though only weights are stored at low precision.
- An unobserved input direction has no calibration evidence; the implementation must explicitly handle zero diagonal entries.
- A small layer reconstruction loss is not a downstream benchmark score.
- GPTQ alone is not activation quantization. Low-precision activation policies are separate, explicit options.

### Cholesky inverse and the meaning of `Hinv`

`GPTQ.hessian_inverse(H)` first regularizes the diagonal and attempts Cholesky factorization. On the normal CPU/CUDA path, it computes a Cholesky factor of the regularized Hessian, applies `torch.cholesky_inverse`, and takes an upper Cholesky factor of that inverse. Damping probes can use [native CUDA or HIP Cholesky](Kernel-Backends-Reference#cuda-and-hip-linear-algebra) for eligible Hessians.

On macOS, the shared solver obtains that final upper factor by transposing the lower factor for FP64 CPU matrices with side length at least 1024. [macOS CPU Hessian factorization](MLX-Apple-Silicon#macos-cpu-hessian-factorization)

Consequently, the variable named `Hinv` in the quantization loop is an upper-triangular **inverse factor**, not simply a dense inverse matrix. If the regularized Hessian is `Hλ`, the factor `U` satisfies:

$$
U^T U=H_\lambda^{-1}.
$$

For a working column `w`, rounded column `q`, and factor diagonal `d = U[i, i]`, the eager loop computes:

$$
e=(w-q)/d,
\qquad
W_{:,i:}\leftarrow W_{:,i:}-e\,U_{i,i:}.
$$

The within-block loss contribution is `(w - q).square() / d.square()`, divided by two after the block. The accumulated error matrix updates later blocks through a matrix multiplication. This is why replacing the inverse factor with an ordinary inverse would not be equivalent.

### Damping: `damp`, `damp_percent`, and `damp_auto_increment`

Damping adds a diagonal term before factorization:

$$
H_\lambda=H+\lambda\,\operatorname{mean}(\operatorname{diag}(H))I.
$$

| Name | Current meaning | GPTQ default / behavior |
| --- | --- | --- |
| `damp_percent` | Dimensionless fraction `λ` multiplying the mean Hessian diagonal | Dataclass field starts as `None`; normalized GPTQ default is `0.05` |
| `damp_auto_increment` | Additive step for the compatible retry grid | Field starts as `None`; normalized GPTQ default is `0.01` |
| `damp` in returned results/logging | The damping fraction actually selected by the inverse routine | May differ from the requested starting fraction |
| `percdamp` | Argument name in the low-level Hugging Face compatibility wrapper | Wrapper default is `0.01`, not the `GPTQConfig` default |

`0.05` means five percent of the mean live Hessian diagonal. When unobserved input columns have a zero diagonal, the solver replaces those entries with the live mean and zeroes their weight columns.

Configuration validates `0 < damp_percent < 1`. Negative `damp_auto_increment` is rejected; zero is accepted and leaves only the starting damping candidate. With a positive increment, candidates reproduce repeated floating-point addition from the configured start while the next candidate remains below `1.0`. The inverse routine restores the diagonal between probes and can retry with up to six diagonal-floor attempts. Normal CPU/CUDA probes use `torch.linalg.cholesky_ex(..., check_errors=False)`; NPU uses `npu_inverse_cholesky_factor`.

GPTQ, GPTAQ, and FOEM try the first additive retry before building the full grid. If that probe fails and the grid would exceed 65,536 candidates, they log the suggested minimum increment, skip the remaining grid, and continue with diagonal-floor recovery. If you hit that diagnostic, increase `damp_auto_increment` or start with a higher `damp_percent`. See the [shared inverse routine](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/gptq.py).

On Apple Silicon, the shared solver can accelerate the inverse factor with MLX Metal for eligible FP32 Hessians on CPU or Torch MPS. The solver stages eligible CPU Hessians to MPS and returns the factor to CPU. The configured damping and recovery policy still applies. See [Metal Hessian factorization](MLX-Apple-Silicon#metal-hessian-factorization-in-torch-quantization) for shape requirements and the Torch override.

An unrecoverable factorization returns `(None, 1.0)`. The ordinary quantization loop can then proceed without Hessian error updates. This is distinct from the separate insufficient-calibration fallback policy, which may select RTN before an inverse is attempted. Inspect the selected damping, fallback warnings, samples, and loss together rather than assuming that a completed run used the original settings for every module.

### Activation ordering: `desc_act` and `act_group_aware`

Classic activation ordering (`desc_act=True`, also called act-order) sorts input columns by descending Hessian diagonal. GPTQ permutes both weights and the Hessian, quantizes in that order, and restores the original column order before returning the weight tensor. It also restores the group-index mapping needed by packing/inference.

The current API additionally provides group-aware ordering:

| Setting | Effective GPTQ default | Behavior |
| --- | --- | --- |
| `desc_act` | `False` | Global descending Hessian-diagonal order when enabled |
| `act_group_aware` | `True` after normalization | Uses local group permutations and a global group permutation, composes them, and extends the permutation over a partial tail |
| Both `False` | Explicit opt-out | Natural input-column order |
| Both explicitly `True` | Invalid | Raises a configuration error |

Classic activation ordering preserves the original column order when Hessian diagonal entries tie. Group-aware ordering preserves the original column order within a group and the original group order when group scores tie. For identical ordering inputs, both rules produce the same permutation on CPU and GPU. See [Group Aware Reordering](Rotation-Smoothing-and-Norm-Tuning#group-aware-reordering-gar).

Both fields are declared as optional and initially default to `None`; the table lists the **resolved GPTQ behavior**. Setting `desc_act=True` without specifying `act_group_aware` automatically disables group-aware ordering with a warning. Set `act_group_aware=False` explicitly to make classic act-order intent unambiguous. A `group_size <= 0` likewise disables `act_group_aware` with a warning even when it was set explicitly: the flag only permutes channels inside a quantization group, and a single full-row group leaves nothing to reorder.

Do not assume that `desc_act=False` alone means no ordering: the current GPTQ default still enables `act_group_aware`. Ordering and group-index support must also be compatible with the chosen inference kernel; see [Kernel Backends Reference](Kernel-Backends-Reference).

Classic act-order now bounds extreme calibration-row contributions to the Hessian by default. With `desc_act=True` and `act_group_aware=False`, `HessianConfig.sink_row_cap_median_multiple=4.0` caps each row's L2 norm at `min(p99.9 of row norms, 4 × median)` before `XᵀX`, preserving direction while reducing attention-sink dominance. The threshold uses the whole batch, independent of Hessian chunking; non-finite norms or a nonpositive threshold skip the cap. The default group-aware path is unchanged. Set the multiplier to `0` or `None` to disable this behavior; the setting survives configuration save/reload. This is separate from dropping sink tokens with `SinkTokenPolicy(exclude=True)`. Validate checkpoint quality, especially for Llama-3 classic act-order, rather than treating either mitigation as a quality guarantee. See [Hessian configuration](QuantizeConfig-Reference#hessianconfig) and the [accumulator implementation](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/gptq.py).

The cap stays on the activation device, avoiding a per-batch GPU-to-host synchronization to read the threshold. Unchunked Hessian accumulation still uses a single matrix multiplication. See the [sink-row cap implementation notes](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/gptq-hessian-accumulation.md#desc_act-sink-row-cap).

GPTAQ and FOEM compute the same cap from the current activation rows and apply the same factors to the paired native rows before forming the cross moment. [GPTAQ accumulation](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/gptaq.py) · [FOEM accumulation](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/foem.py)

### Groups and `static_groups`

`group_size` is the number of input columns sharing a scale/zero point for an output row. It is not the block-update width. The default group size is `128`; `-1` selects a full-row group. `GPTQ.quantize(blocksize=128)` controls the computational block width independently. The native CUDA block update validates its inputs and skips the kernel launch when the work matrix has zero rows. [Block update](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_ext/gptq_block/gptq_block.cu)

For full-row quantization, keep one quantizer per **output row**, spanning its input columns. This is per-output-channel granularity, not one scale for the entire tensor:

```python
from gptqmodel.quantization import GPTQConfig

full_row = GPTQConfig(
    bits=4, group_size=-1, act_group_aware=False, static_groups=False,
)
```

**Full-row GPTQ normalizes the ordering flag away:** `GPTQConfig(group_size=-1)` warns that `act_group_aware` has no effect and disables it, where earlier revisions rejected the combination at task construction. Set `act_group_aware=False` explicitly to silence the warning; `static_groups` still expects a positive group step, so keep `static_groups=False` for full-row use. `RTNConfig(group_size=-1)` has no group-aware ordering field and does not have this restriction.

| `static_groups` | Parameter discovery | Interaction with classic act-order |
| --- | --- | --- |
| `False` (default) | Refresh quantizer parameters at group boundaries using the current working weight matrix | Groups follow the processing order and require the corresponding `g_idx` mapping |
| `True` | Deep-copy and fit one quantizer per original group before the column loop | The column's original index selects the precomputed group after either the `desc_act` or group-aware permutation |

With `static_groups=False` and a positive `group_size`, GPTQ, GPTAQ, and FOEM end each processing block at or before the next group boundary. This lets each new group fit its scales and zero points after earlier groups have propagated their quantization error, even when `blocksize` exceeds `group_size`. The same ordering applies to the eligible MLX GPTQ and GPTAQ block paths. [Group scheduling](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/gptq.py) · [GPTAQ](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/gptaq.py) · [FOEM](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/foem.py)

The static-group implementation iterates with `range(0, columns, group_size)`. Use a **positive group size** when requesting static groups; `group_size=-1` is the full-row mode, not a positive iteration step for that precomputation. Static groups do not disable the Hessian or the sequential error correction.

Static scales/zeros stay in original-group order after group-aware quantization; only dynamically fitted parameters need the inverse group permutation. Both eager and eligible native block-update paths use each reordered column's original group, including blocks spanning multiple static groups. `mock_quantization=True` also selects the correct per-column static quantizer. For non-static positive groups, its work blocks follow `group_size` so each group is fitted and quantized with its own parameters even when that size differs from `blocksize`; it is not ordinary Hessian error compensation. Full-row symmetric mock quantization uses the fitted grid, including code 0 (the signed level −8 at 4 bits). GPTQ, GPTAQ, and FOEM resolve the static group mapping once per module when ordering permutes the columns.

The ordering and static-group descriptions above refer to ordinary GPTQ's dense-Hessian solve. GPTAQ and embeddings have separate loops; their differences are described below.

### `true_sequential` is a model-replay setting

`true_sequential=True` is the default. Model definitions organize a layer into subsets of modules. The looper quantizes a subset, replays its quantized activations, then uses those updated activations to calibrate later subsets in the layer.

With `true_sequential=False`, `ModuleLooper` combines the subsets into a single subset. Later modules therefore do not receive the same within-layer sequential replay. This is separate from GPTQ's per-column loop and its `blocksize`.

The source explicitly warns that disabling sequential replay can produce lower but misleading reconstruction losses and worse post-quantization behavior. Leave it enabled unless an experiment deliberately studies that change, and evaluate the resulting model rather than comparing only logged layer losses.

## Configuration reference

### Shared fields used by GPTQ and RTN

`GPTQConfig` and `RTNConfig` inherit `PreProcessorConfig`, which inherits `BaseQuantizeConfig`. These are the central fields for this page; device scheduling, adapters, telemetry, and other shared controls are documented in [QuantizeConfig Reference](QuantizeConfig-Reference).

| Field | Declared default | Meaning / constraints |
| --- | --- | --- |
| `bits` | `4` | Integer bit widths listed by the base config are `2, 3, 4, 5, 6, 7, 8`; available layouts and kernels impose additional restrictions |
| `group_size` | `128` | Positive input-column group size, or `-1` for a full-row group |
| `sym` | `True` | Symmetric range selection; `False` enables affine asymmetric scale/zero selection |
| `desc_act` | `None` | Resolves to `False` for both concrete configs |
| `true_sequential` | `True` | Within-layer sequential calibration replay; meaningful for the calibration-driven lifecycle |
| `method` | `METHOD.GPTQ` | Family identifier, including RTN's GPTQ-compatible weight-only configuration |
| `format` | `FORMAT.GPTQ` | Exported checkpoint representation, not algorithm selection |
| `mse` | `MSEConfig()` | Shrink-grid exponent and scratch budgets; a numeric value remains accepted as the legacy exponent form |
| `dynamic` | `None` | Per-module overrides and negative skip rules |
| `fallback` | `Fallback()` | Insufficient-calibration policy, defaulting to RTN below a `"0.5%"` threshold |
| `lm_head` | `False` | Whether the output head is selected for quantization |
| `activation` | `None` | Explicit opt-in input-activation policy; omitted for ordinary weight-only GPTQ |
| `pack_dtype` | `torch.int32` | Integer storage word type; not the model activation dtype |
| `pack_impl` | `"auto"` | Packing hint; also accepts `"original"`, `"gpu"`, and `"cpu"`. AUTO honors a resolved CPU target even when a GPU is visible. See [packer selection](Packing-Formats-and-Compatibility#usage-probe-pack-initialize-repack). |
| `offload_to_disk` | `True` | Offload completed module storage during quantization |
| `offload_to_disk_path` | `None` | Optional offload directory |
| `device` | `None` | Device selection, normalized by loading |
| `rotation` | `None` | Optional rotation; choices are `"hadamard"` and `"random"` |
| `preprocessors` | `[]` | Preprocessor configurations |
| `smoother`, `smooth` | `None` | Inherited fields; the calibrated solve rejects active smoothers. Use `fallback=Fallback(smooth=...)` for fallback-only smoothing, or an `RTNConfig` for whole-model RTN. |

### GPTQ-specific fields

| Field | Declared default | Resolved default / meaning |
| --- | --- | --- |
| `damp_percent` | `None` | `0.05` for GPTQ |
| `damp_auto_increment` | `None` | `0.01` for GPTQ |
| `act_group_aware` | `None` | `True` for GPTQ, unless classic act-order disables it |
| `static_groups` | `False` | Precompute group parameters before the column loop |
| `gptaq` | `None` | A `GPTAQConfig` enables GPTAQ |
| `foem` | `None` | Separate FOEM configuration; not GPTAQ and not enabled by default |
| `g2ptq` | `None` | Opt-in [G2PTQ block-gradient solver](#enable-g2ptq) |
| `jointq` | `None` | Opt-in [JointQ scale-and-integer refinement](JointQ) |
| `moequant` | `None` | Opt-in [MoEQuant calibration](Multimodal-and-MoE-Models#calibrate-with-moequant) for routed-expert affinity weighting, self-sampled calibration, or both |
| `mock_quantization` | `False` | Simplified computation for loading/lifecycle validation; not a quality configuration |
| `hessian` | `HessianConfig()` | Gram accumulation, staging, chunking, and shared-input deduplication controls |

`GPTQConfig.allowed_quant_methods(self)` returns `(METHOD.GPTQ,)`. `QuantizeConfig(...)` is a backward-compatible factory that dispatches to concrete config classes; explicit `GPTQConfig` and `RTNConfig` make the desired lifecycle clearer.

<a id="exclude-leading-attention-sinks-during-calibration"></a>
### Exclude BOS attention sinks during calibration

GPTQ and [QQQ](QQQ#quantize-and-save-a-model) calibration on Llama 3 default to excluding BOS attention sinks from their statistics. The Llama definition identifies these checkpoints by their `"llama3"` RoPE type. The default reduces the influence of the large BOS activation on the first decoder block's down-projection Hessian. See the [calibration measurements](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/calibration-attention-sinks.md).

For plain GPTQ, you can keep BOS and double its contribution to the Hessian while excluding a different token. Replace `128009` with a distinct token ID from your tokenizer.

```python
from gptqmodel import CalibrationConfig, SinkTokenPolicy

model.quantize(CalibrationConfig(
    dataset=calibration,
    attention_sink=[
        SinkTokenPolicy(weight=2.0),
        SinkTokenPolicy(token_id=128009, exclude=True),
    ],
))
```

The default `attention_sink=(SinkTokenPolicy(),)` follows the model definition. To exclude BOS explicitly, pass `attention_sink=[SinkTokenPolicy(exclude=True)]`. Use `SinkTokenPolicy(exclude=False)` to keep BOS or `attention_sink=()` to disable all sink handling. A supplied list replaces the default.

`token_id=None` selects every attended BOS, including document boundaries in concatenated windows. If the tokenizer lacks a BOS ID, calibration warns and skips an active BOS policy. An explicit ID must be a non-negative integer with an explicit `exclude` or `weight`. Each resolved ID must be unique.

A finite positive `weight` scales a retained row’s contribution to the Hessian. Other retained rows have weight 1. Combining `exclude=True` and `weight` for the same token raises an error. Weighting requires calibrated plain GPTQ and is incompatible with staged GSQ, GPTAQ, FOEM, JointQ and MoEQuant AGQ. Natively routed expert rows without token alignment keep weight 1.

Exclusion covers GPTQ, GPTAQ/FOEM Hessians and cross moments, QQQ, MACaQ, EXL3 capture, and AWQ activation features/search loss. Forward replay still runs all tokens so later tokens can attend to BOS; padding-only masks remain in use for MoE routing evidence and NVFP4 activation ranges. Natively routed expert rows without sequence alignment retain their sink rows; aligned all-expert bypass rows can be filtered. VLM batches whose expanded layer sequence cannot be aligned with `input_ids` retain the default mask. Compare held-out quality: exclusion can help or hurt depending on the model and method.

Replace the removed `CalibrationConfig(exclude_attention_sinks=True)` with `CalibrationConfig(attention_sink=[SinkTokenPolicy(exclude=True)])`. VPTQ, Paro and staged GPTQ GSQ reject exclusion. Weight-only runs warn that exclusion has no effect. Calibrated checkpoints record `meta.calibration_exclude_attention_sinks=True` when any policy excludes rows. `meta.calibration_attention_sink_policies` records entries with explicit IDs or weights. See the [shared calibration contract](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/calibration-attention-sinks.md).

### Insufficient-calibration fallback

Ordinary GPTQ checks coverage before materializing/inverting the Hessian. This is a per-module policy, not whole-model RTN selection and not the same as recovery from a failed Cholesky factorization.

| `Fallback` field | Dataclass default | Meaning |
| --- | --- | --- |
| `strategy` | `FallbackStrategy.RTN` | Weight-only rounding strategy when coverage is insufficient |
| `threshold` | `"0.5%"` | Trigger when observed activation rows/tokens are strictly below this fraction of the processor's total calibration-token count |
| `smooth` | `None` | Optional smoothing/range search for the fallback solve |

| Threshold configuration | Behavior |
| --- | --- |
| `fallback=None` | Disable the configured low-sample fallback and its NaN-to-mock retry policy; zero-sample modules still force RTN |
| `Fallback(threshold=True)` | Trigger only for zero observed samples; resolves to `1e-9` and uses strict `<` |
| `Fallback(threshold=100)` | Trigger for fewer than 100 observed samples |
| `Fallback(threshold="0.5%")` | Compare against `0.005 * expected_total_samples`; if the expected total is unavailable or zero, the resolver uses `1.0` as its base |
| `Fallback(threshold=0)` or `Fallback(threshold=False)` | Disable the threshold, not the zero-sample RTN safety guard |
| `fallback={"strategy": "rtn"}` | Dictionary normalization uses the same `"0.5%"` threshold as `Fallback()` at this source pin; set another threshold explicitly when needed |

Thresholds must be finite and nonnegative. Malformed strings, negative values, NaN, and infinity raise at config construction, including in per-module `fallback` rules.

`FallbackStrategy` defines the string values `"rtn"`, `"midpoint"`, `"mean"`, `"median"`, and `"stdclip"`. The non-RTN strategies select weight ranges, including a three-standard-deviation interval for `stdclip`. With `sym=True`, GPTQ centers the selected interval around zero using the larger absolute endpoint as its radius. This preserves the selected clipping radius while keeping the symmetric zero point fixed. A `SmoothMSE` fallback takes the MSE-search branch before strategy-specific range selection when the effective group size meets its [threshold](Rotation-Smoothing-and-Norm-Tuning#fallback_smoothpy-numerical-contract).

```python
from gptqmodel.quantization import GPTQConfig
from gptqmodel.quantization.config import Fallback, FallbackStrategy

qcfg = GPTQConfig(
    fallback=Fallback(strategy=FallbackStrategy.RTN, threshold="0.5%"),
)
```

The early fallback returns a loss string of the form `fallback(rtn): ...` for RTN, not a GPTQ reconstruction loss. Ordinary GPTQ forces RTN when `nsamples == 0`, even with `fallback=None`, a disabled threshold, or another configured strategy: a zero Hessian must not classify every weight column as dead and produce an all-zero module. The warning names the affected module.

GPTAQ and FOEM also apply the configured absolute or percentage threshold before the Hessian solve. Percentage thresholds use the total calibration token count as the denominator, including when only a small fraction reaches a routed expert. A module with positive coverage strictly below the threshold uses the configured fallback strategy. Zero samples or a missing Hessian still trigger their separate guard, even if the threshold is disabled.

When every damping/diagonal-floor attempt fails, ordinary GPTQ continues through its no-Hessian rounding loop; GPTAQ and FOEM call `_rtn_fallback_after_hessian_failure()`, which delegates to `_fallback_quantize(RTN)`. They do not run ordinary GPTQ's NaN-to-mock retry. Completion through any fallback is not evidence of downstream accuracy. See the [GPTAQ solver](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/gptaq.py) and [FOEM solver](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/foem.py).

Ordinary GPTQ's NaN-to-mock retry captures the Hessian diagonal before activation ordering, then rebuilds it in natural column order for the retry. Reapplying `desc_act` or `act_group_aware` therefore preserves the primary solve's column/group ordering instead of silently losing it.

### `GPTAQConfig`

`GPTAQConfig` is a nested algorithm configuration, not a replacement for `GPTQConfig`:

```python
@dataclass
class GPTAQConfig:
    alpha: float = field(default=0.25)
    device: Union[str, torch.device] = field(default="auto")
```

| Field | Default | Meaning |
| --- | --- | --- |
| `alpha` | `0.25` | Multiplier on the activation-difference correction; validated as numeric |
| `device` | `"auto"` | Storage placement for captured native inputs; a non-empty string or `torch.device` |

`NativeProcessor` resolves `"auto"` to the project's `DEVICE_1`, and `"cpu"` to CPU. This is native-reference storage placement, not a new checkpoint format. Extra native inputs and cross-term state increase memory requirements compared with ordinary GPTQ.

### `RTNConfig`

`RTNConfig` adds no Hessian, GPTAQ, or damping fields. It inherits the shared and preprocessor fields, declares `method=METHOD.GPTQ` and `format=FORMAT.GPTQ`, resolves `desc_act` to `False`, and returns `True` from `uses_weight_only_lifecycle()`.

Do not select RTN with a nonexistent `METHOD.RTN` enum member. Use `RTNConfig(...)`. Its GPTQ family identifier permits GPTQ-style export; its concrete class selects the weight-only path.

### Relevant export enums

| Enum | String value | Interpretation |
| --- | --- | --- |
| `METHOD.GPTQ` | `"gptq"` | GPTQ family identifier |
| `FORMAT.GPTQ` | `"gptq"` | Legacy/continuous GPTQ checkpoint layout |
| `FORMAT.GPTQ_V2` | `"gptq_v2"` | Continuous layout with corrected zero semantics |
| `FORMAT.GPTQ_P` | `"gptq_p"` | Planar GPTQ layout, using v2 zero semantics on disk |
| `FORMAT.MARLIN` | `"marlin"` | Legacy format enum; not the recommended format for new quantization |
| `FORMAT.BITBLAS` | `"bitblas"` | BitBLAS export representation |
| `FORMAT.GEMM` | `"gemm"` | AWQ GEMM representation, also listed for RTN export |
| `FORMAT.GEMV` | `"gemv"` | AWQ GEMV representation, also listed for RTN export |
| `FORMAT.GEMV_FAST` | `"gemv_fast"` | AWQ GEMV-fast representation, also listed for RTN export |
| `FORMAT.LLM_AWQ` | `"llm-awq"` | LLM-AWQ representation, also listed for RTN export |

`GPTQ_EXPORT_FORMATS` lists `GPTQ`, `GPTQ_V2`, `GPTQ_P`, `MARLIN`, and `BITBLAS`. `RTN_EXPORT_FORMATS` lists `GPTQ`, `GPTQ_V2`, `GPTQ_P`, `GEMM`, `GEMV`, `GEMV_FAST`, and `LLM_AWQ`. A listed format does not guarantee that every bit width, group size, device, or backend supports it. In particular, `BaseQModel.quantize()` explicitly rejects new quantization into `FORMAT.MARLIN` and recommends `FORMAT.GPTQ`, which can use a Marlin inference kernel.

For the GPTQ family, 5-, 6-, and 7-bit layers require the planar layout. Configuration automatically changes a requested `FORMAT.GPTQ` or `FORMAT.GPTQ_V2` to `FORMAT.GPTQ_P` if the base bit width or a non-negative dynamic override uses one of those widths. Do not infer that the continuous layouts support every integer listed in the base `bits` field.

## Implementation internals

### Entry points and compatibility signatures

The model-level method is declared in `gptqmodel/models/base.py` as follows (comments and body omitted):

```python
def quantize(
    self,
    calibration: Optional[CalibrationConfig] = None,
    *,
    tokenizer: Optional[PreTrainedTokenizerBase] = None,
    backend: Optional[Backend] = BACKEND.AUTO,
    adapter: Adapter = None,
    embed_quant_config: Optional[Union[QuantizeEmbedConfig, QuantizeEmbed]] = None,
    embed_quant_mode: Optional[QuantizeEmbed] = None,
    checkpoint: Optional["CheckpointConfig"] = None,
    fuse: Optional[bool] = None,
) -> Dict[str, List[Dict[str, str]]]:
    ...
```

Pass samples (raw-text collections or tokenized inputs) in `CalibrationConfig.dataset`. `CalibrationConfig.sort` supports `"asc"`, `"desc"`, `"shuffle"`, and `None`; its default is `"desc"`. Bare datasets and removed calibration keywords raise `TypeError`; see [the calibration policy and migration table](Quantization-Lifecycle#calibrationconfig-data-and-policy). A model definition that disables batch quantization can override the requested batch size. `calibration=None` is allowed by the signature so native weight-only configurations such as `RTNConfig` can use the same method; GPTQ and GPTAQ still require calibration at runtime.

The low-level task class in `gptqmodel/quantization/gptq.py` has these signatures (method declarations shown without bodies):

```python
def __init__(self, module: nn.Module, qcfg: Optional[QuantizeConfig] = None, region_timer=None):
    ...

def quantize(
        self,
        blocksize=128,
):
    ...

def hf_quantize(
        self,
        blocksize=128,
        percdamp=0.01,
        damp_auto_increment=0.0015,
        group_size=-1,
        actorder=False,
        static_groups=False,
        act_group_aware: Optional[bool] = None,
):
    ...
```

`hf_quantize()` copies its arguments onto the task configuration, resolves ordering, calls `quantize()`, assigns `Q` to the module weights, and returns `(scale, zero, g_idx, duration, avg_loss, damp_percent)`. `fasterquant()` delegates to this compatibility path, without exposing its final `act_group_aware` parameter. Do not confuse the wrapper's `0.01`/`0.0015` damping defaults with the normalized `GPTQConfig` defaults `0.05`/`0.01`. Its default `group_size=-1` passes through the same `_resolve_activation_ordering` rule, so an existing group-aware ordering is disabled with a warning for full-row use.

The direct task `quantize()` result is:

```python
(Q, scale, zero, g_idx, duration, avg_loss, damp, nsamples)
```

`Q` is a dequantized representation of the rounded weights for module assignment and packing; it is not already the packed checkpoint `qweight`. GPTAQ and RTN return the corresponding eight-part payload so downstream packing can share the same interface.

### 1. Module shapes and activation capture

`GPTQ` handles `nn.Linear`, Transformers `Conv1D`, `nn.Conv1d`, `nn.Conv2d`, and a dedicated `nn.Embedding` path. Linear-like inputs become two-dimensional rows. Convolution inputs are unfolded into receptive-field rows; Transformers `Conv1D` weights use the corresponding transposed weight convention. Tensor-parallel padding is handled before quantization where required.

`GPTQ.add_batch(inp, out, batch_index=None)` updates per-device Hessian partials and sample accounting. GPTQ, GPTAQ, and FOEM capture module inputs without copying the forward output. For eligible GPTQ batches, the FP32 Gram product accumulates directly into the running device partial with `addmm_`, avoiding a temporary Hessian-sized product. The chunked path can also accumulate directly into one FP32 square matrix. `materialize_global_hessian()` merges device partials in stable device order and applies the `2 / total_samples` normalization. [Hessian capture implementation](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/gptq.py)

The first CUDA Gram product also writes directly to an FP32 destination, so ambient BF16 or FP16 autocast preserves FP32 capture from the first batch. [GPTQ capture](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/gptq.py)

Materialization is cumulative: adding batches after a previous materialization retains that finalized Hessian, reweights it by the previous/new total sample counts, and adds the new partials at `2 / total_samples`. Repeated finalization with no new batches does not count the same samples again. The copied-Hessian path retains the accumulated sample count too. This matters for incremental capture and shared Hessian consumers; finalizing once is not a reset operation.

`snapshot_hessian()` merges finalized and pending samples into an owned tensor without consuming/resetting live statistics or aliasing the task's Hessian. Reusing a Hessian after changing the target device moves the returned/consumed matrix to that target rather than leaving an inverse or solve on the old device. Convolution capture reproduces the module's actual padding, including supported nonzero modes and `same`/`valid` semantics. GPTQ and QQQ preserve Conv2d's height/width padding order when unfolding rows, including unequal per-axis padding, rectangular `same` kernels, and grouped convolutions.

If CUDA runs out of memory while staging a chunk or allocating BLAS workspace before the product starts, GPTQ can resume on CPU at the first unprocessed row. It keeps the running sum and original batch scales, so each row contributes once. If a failure leaves the sum uncertain, all projections sharing it reject the capture. [Capture recovery](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/multi_gpu_quantization.md#continuing-a-gptq-capture-after-allocation-failure)

When capture uses staged chunks, dtype conversion happens directly into the reusable staging and FP32 workspaces instead of allocating additional cast copies.

The processor's forward hook is responsible for supplying usable inputs. Masked inputs preserve per-sample boundaries where required, and embeddings have their own handling rather than being treated as ordinary Linear input activations.

For GPTAQ and positive-alpha FOEM, native capture splits `[B, S, H]` or flattened `[B*S, H]` inputs using the matching `[B, S]` keep mask into one native entry per kept sample, matching each later `add_batch` call. All-masked samples are skipped on both sides. This also covers flattened shared-expert inputs such as Qwen2-MoE and OPT feed-forward projections with calibration `batch_size > 1`. Sibling-sharing cache slots are released across all capture threads during processing and finalization, so source activations and masks are not retained after the layer or run. See [native calibration batch split](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/native-calibration-batch-split.md).

### 2. Finalization, dead columns, and ordering

Fallback grids respect the packing contract: symmetric fallback strategies retain the fixed midpoint zero point required by symmetric kernels, while asymmetric SmoothMSE/centered ranges include zero so every exported zero point remains in `[0, maxq]`. These fixes keep the scored/reconstructed grid consistent with packed inference; they do not change the selected fallback policy. For 3-bit GPTQ, both matrix dimensions must be divisible by 32 and are checked before calibration; see [packing compatibility](Packing-Formats-and-Compatibility).

Before the main loop, GPTQ:

1. Checks whether observed calibration is below the configured fallback threshold.
2. If a low-sample fallback is selected, releases Hessian partials before quantizing. With `Fallback(smooth=SmoothMSE())` and captured samples, GPTQ first reduces the partials to a per-input-channel diagonal for the shrink search and prefers that live diagonal over an earlier finalized Hessian.
3. Otherwise finalizes the Hessian and clones weights to its compute device.
4. Replaces zero Hessian diagonal entries with the mean of the live entries and zeroes the corresponding weight columns before fitting the initial per-channel grid. Damping therefore uses the live diagonal mean, and unobserved weight columns cannot set the scale for live columns.
5. Precomputes static-group quantizers when requested.
6. Applies classic or group-aware ordering.
7. Computes or reuses the inverse factor and initializes output/loss buffers.

When GPTQ enters the lightweight fallback with a finalized Hessian, it extracts the per-channel diagonal if the SmoothMSE search needs it and releases the full Hessian before cloning the weights and allocating the output buffer. See the [fallback implementation](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/gptq.py).

The implementation has targeted allocation-failure recovery around Hessian permutation, inversion, and the subsequent block-update pass that moves the affected work to CPU and logs a CPU fallback. CUDA-namespace checks also cover HIP-backed ROCm execution. This does not make CPU and GPU memory interchangeable: a dense Hessian still requires storage and factorization workspace on whichever device performs that stage.

GPTQ, GPTAQ, FOEM, QQQ, and VPTQ use a bounded row workspace when applying an ordering to both axes of a Hessian. They gather columns directly into the permuted result, avoiding a separate full-size row-gather matrix. [Hessian permutation](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/gptq-hessian-accumulation.md#bounded-hessian-permutation)

For both `desc_act` and `act_group_aware`, ordinary GPTQ gathers the permuted Hessian and allocates weight scratch before modifying the working weights. It permutes the FP32 working weights in place by row chunks, avoiding a second full-size weight buffer during Hessian inversion. If the Hessian gather or scratch allocation raises an out-of-memory `RuntimeError` on the CUDA namespace (including HIP-backed ROCm execution), CPU recovery starts from the unpermuted weights and Hessian. Recovery disables the shared Hessian cache and refits parameters on the CPU-ordered weights. Other errors propagate. [GPTQ solver](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/gptq.py) · [Memory measurements](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/quantization-memory.md)

### 3. Quantizer parameter selection and the shrink grid

The standard quantizer in `gptqmodel/quantization/quantizer.py` exposes:

```python
def __init__(self, qcfg: BaseQuantizeConfig, shape=1, name: str=None):
    ...

def configure(
        self,
        perchannel=False,
        grid=100,
        maxshrink=0.8,
        trits=False,
        bits: int | str | None = None,
        sym: bool | None = None,
):
    ...

def find_params(
    self,
    x,
    weight=False,
    *,
    scale_min: float | torch.Tensor = SCALE_STORAGE_FLOOR,
    value_limit: float | torch.Tensor | None = None,
):
    ...
```

The GPTQ processor calls `configure(perchannel=True)`. Thus weight ranges are fitted per output channel, with group boundaries selecting the input-column subset. This differs from constructing a raw `Quantizer` and leaving its `perchannel=False` default unchanged.

For the standard affine path, with `maxq = 2**bits - 1`, quantization is:

```python
q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
x_hat = scale * (q - zero)
```

The affine column loop reuses the fitted scale and zero point after applying the zero-scale safeguard once per grid. This reduces work for each column in the group while preserving the rounding result. The optimization applies automatically. [Quantizer grid cache and benchmarks](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/gptq-quantizer-grid-cache.md)

`find_params()` includes zero in the observed range. With `sym=True`, it always fits `[-amax, +amax]`, where `amax = max(abs(xmin), xmax)`, including groups containing only nonnegative values, and uses the fixed midpoint zero point. This repairs excessive positive saturation from fitting `[0, xmax]` against that midpoint; integer endpoint asymmetry remains part of the grid. Asymmetric quantization rounds `-xmin / scale`. All-zero ranges receive finite sentinel ranges. `_replace_zero_scale()` prevents division by zero and repairs undefined zero points in affected lanes. The corresponding symmetric fitting correction also applies to QQQ and the MLX RTN/GPTAQ/FOEM/QQQ implementations; no config default changes.

For FP16 and BF16 weights, Torch GPTQ, GPTAQ, and FOEM restrict the selected integer codes to values whose reconstructions fit the source weight dtype. For example, with symmetric INT4 and an FP16 group peak of 61440, code `0` would reconstruct to -65536. The solver selects code `1`, which reconstructs to -57344 in FP16. Eager GPTQ and its fused CUDA block update enforce the same bounds, keeping calibration replay and packing on the same grid. A smoothed refit accounts for the scale factor reapplied after quantization. [GPTQ finite reconstruction range](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/quantization-scale-storage.md#the-gptq-solvers)

When you restore a Torch `Quantizer` with `load_state_dict()`, it recomputes `code_lo` and `code_hi` from the loaded `scale`, `zero`, and `maxq`. It uses the destination quantizer’s last `find_params()` value for `value_limit` (default `None`). This prevents bounds from an earlier fit from allowing reconstructions that overflow the replay dtype. [Restoring the grid](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/quantizer.py)

When `mse.norm > 0`, the shrink grid evaluates smaller ranges. With the raw quantizer defaults, candidates are based on `p = 1 - i / grid` for `i` in `range(int(maxshrink * grid))`. The search recomputes the scale and zero point for each candidate and ranks them by the sum of powered reconstruction errors. The exponent can be fractional, such as `2.4`.

On MPS, `mse.norm > 0` automatically selects the Torch shrink search. The [Metal weight grid fits](MLX-Apple-Silicon#metal-weight-grid-fitting) apply when the shrink search is disabled.

The initial affine fit, affine MSE candidates, and GPTQ's affine weight-only fallback grids divide each endpoint by `maxq` before subtracting when the difference between two finite endpoints would overflow. For finite spans they use `(xmax - xmin) / maxq`. The packed FP16 scale limits still apply. [Shared affine scale fit](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/quantizer.py)

Before raising `abs(x_hat - x)` to `norm`, the scorer divides each residual by a common factor for that row, normally a power of two derived from the largest candidate step. Using the same factor for every candidate preserves the objective's ordering in exact arithmetic and reduces false zero-score ties from underflow on small-magnitude rows with a high exponent. Very large exponents can still produce underflow or overflow. See [MSE objective normalization](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/quantization-scale-storage.md#mse-objective-normalization).

Ordinary GPTQ fits a full-projection grid for the ungrouped solve (`group_size=-1`). Grouped solves fit their own scales and zeros: static groups fit before the block pass, while dynamic groups refit at their group boundaries. Neither grouped solve pays for a whole-projection shrink search that it won't use.

The vectorized implementation preserves sequential candidate order and first-minimum tie-breaking, treats NaN objectives as non-winning, and preserves reduction order for transposed views. Scratch budgeting chunks the candidate evaluation; it is not a different codebook or an additional inference step. The asymmetric 2-bit implementation additionally searches an adjacent affine zero-point orientation.

### 4. Block and column loop

The block solve needs the inverse factor, not the full FP32 calibration Hessian. After successful factoring, ordinary GPTQ releases the Hessian before entering this loop, including when `desc_act` or `act_group_aware` reordered it. GPTAQ and FOEM likewise release their full Hessian after factoring; the block pass keeps the factor and any feedback terms it still needs. This reduces overlapping live storage without changing the solve or removing the need to allocate the Hessian during capture. [Hessian lifetime](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/gptq-hessian-accumulation.md)

In the ordinary non-mock path, GPTQ iterates blocks, normally 128 input columns at a time:

1. Clone the current block into `W1` and take output/loss slices.
2. At each column, select a static-group quantizer or refresh parameters at a dynamic group boundary. Dynamic parameters are fitted from the current outer working matrix `W`, not refitted from the locally corrected `W1` after every column.
3. Quantize the column with `self.quantizer.quantize(w.unsqueeze(1)).flatten()`.
4. Save the rounded column and its factor-normalized error.
5. Correct the remaining columns inside `W1` using the inverse-factor row.
6. Divide block loss by two and subtract the propagated error `Err1 @ Hinv[i1:i2, i2:]` from the columns after the block.
7. Release block temporaries.

Finally, GPTQ restores ordering and module shape, builds `g_idx`, concatenates scales/zeros, and returns the payload. With a valid inverse and nonzero samples, average loss is the accumulated block-loss sum divided by `nsamples`. GPTQ, GPTAQ, and FOEM reduce each block’s loss into a scalar on the solve device, so the loss workspace is bounded by the block width. A no-inverse path omits Hessian corrections; its work chunks can align to positive group boundaries.

This separation between columnwise quantization and blockwise matrix updates is the core GPTQ acceleration structure. `group_size`, `blocksize`, calibration batch size, and Hessian accumulation chunk size control different parts of the algorithm.

The Torch GPTQ and QQQ solvers use `torch.addmm(..., alpha=-1, beta=1, out=trailing_weight)` to accumulate the block error directly into the trailing columns. This avoids a full-width product buffer, including when GPTQ quantizes the vocabulary head with `lm_head=True`. [Block error propagation](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/gptq.py)

If the block pass runs out of memory on a CUDA-namespace device (including ROCm), its CPU retry starts from the original pre-pass weight, reapplies dead-column masking and activation ordering, and resets partial output/quantizer state. It does not continue from weights already modified by error propagation in a failed GPU pass. Caller-supplied working weights retain a host pre-pass copy; ordinary module weights can be reconstructed from their source. Static-group scales/zeros move to CPU for permutation, inverse, and block-pass recovery as needed. This preserves group lookup and avoids mixed-device metadata; it still requires host workspace. See the [solver](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/gptq.py).

### 5. Optional native CUDA block update

`gptqmodel/quantization/gptq_cuda.py` wraps a JIT-loaded Torch operator. The callable interface is:

```python
def block_update_available() -> bool:
    ...

def gptq_block_update(
    work: torch.Tensor,
    hinv: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    column_group: torch.Tensor,
    code_lo: torch.Tensor | None,
    code_hi: torch.Tensor | None,
    quantized: torch.Tensor,
    errors: torch.Tensor,
    losses: torch.Tensor,
    maxq: int,
) -> None:
    ...
```

Pass `None` for both `code_lo` and `code_hi` to use the full `[0, maxq]` range. To limit reconstructions to the destination dtype’s finite range, supply both inclusive bounds as FP32 tensors on the work device with the same `[groups, rows]` shape as `scale`. The row dimension must be contiguous. The two tensors can have different strides between groups, so either can be a view into a wider buffer. [CUDA block update](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_ext/gptq_block/gptq_block.cu)

The wrapper uses `gptqmodel_ext/gptq_block/gptq_block.cpp` and `gptq_block.cu`. `block_update_available()` builds/loads on first use and returns `False` if CUDA compilation fails. The ordinary PyTorch loop remains the alternative.

| Dispatch condition | Requirement |
| --- | --- |
| Hessian factor | Must exist |
| Device | Working weights on a CUDA device |
| Block size | Requested `blocksize == 128`; only full 128-column blocks use the native update |
| Bit width | Integer 2–8, with the expected `(1 << bits) - 1` quantizer bound |
| Quantizer | Exactly the standard `Quantizer` type |
| Mock mode | Disabled |
| Kernel policy | `KernelConfig.gptq_fused_block_update` is `True` (default) |
| Extension | `block_update_available()` succeeds |

The operator checks float32 work/factor/scale/zero/output tensors on the same CUDA device, a 128-by-128 factor block, 128 contiguous work columns, and CUDA int32 column-group indices. Python prepares group parameters before launch, including blocks that cross groups. Short tail blocks stay in the eager loop. The update to later blocks remains outside the fused within-block operator.

GPTQ makes the working weight copy contiguous in FP32 before splitting it into blocks. This prevents the `work must have 128 contiguous columns` error for otherwise eligible blocks from transposed weights, such as Transformers-style `Conv1D` projections and `nn.Embedding` tables. [Weight preparation](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/gptq.py#L1717-L1745).

| Control | Purpose |
| --- | --- |
| `KernelConfig.gptq_fused_block_update=False` | Disable the optional native GPTQ update for diagnosis |
| `GPTQMODEL_GPTQ_BLOCK_BUILD_ROOT` | Override this extension's build directory |
| `GPTQMODEL_GPTQ_BLOCK_FORCE_REBUILD` | Request rebuilding through the JIT extension helper |
| `GPTQMODEL_EXT_VERBOSE` | Extension build verbosity |

This is a **quantization-time** accelerator, not Marlin, ExLlama, or another inference backend. It requires a working PyTorch extension toolchain and CUDA compilation support. The `.cu` implementation is not a blanket guarantee of support on every ROCm build: ROCm uses PyTorch's CUDA-facing device API too, but the extension must actually build/load. Failure to load leaves the eager path available.

For diagnosis, pass `kernel={"gptq_fused_block_update": False}` in the quantization config. This disables the optional block update, not accelerator placement or all CUDA execution. See [KernelConfig](QuantizeConfig-Reference#kernel-policy); the former environment disable switch is no longer read.

GPU Hessian accumulation, permutation, inverse, and block-update recovery classify solver allocation errors such as `CUSOLVER_STATUS_ALLOC_FAILED` and `HIPSOLVER_STATUS_ALLOC_FAILED` as memory failures, not only messages containing “out of memory.” Eligible CUDA/HIP-runtime paths can therefore take their CPU retry. A non-positive-definite `torch._C._LinAlgError` remains a numerical failure and is not disguised as an allocation retry. [Allocation-failure classifier](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/gptq.py).

Once `Hinv` exists, ordinary GPTQ releases `self.H` before allocating the weight-sized output/loss buffers. NaN/mock recovery retains only a natural-order diagonal snapshot when configured, then rebuilds the diagonal Hessian for a retry. If the block pass raises a classified allocation `RuntimeError` on a CUDA/HIP-runtime device, it retries the pass once on CPU, moving working weights and the inverse factor, refitting/resetting non-static group metadata or moving the precomputed static-group parameters. A second failure or an unrelated error propagates. Final reconstructed weights return to the original module device through `safe_move_to()`, even when its Hessian/compute device differed. This is automatic memory recovery, independent of the low-sample `Fallback` threshold; it is not an RTN substitution or a guarantee against all OOMs. See the [post-inverse recovery tests](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/tests/test_gptq_post_inverse_fallback_4400.py).

### Metal block update on MPS

On Apple Silicon, GPTQ and GPTAQ can run the within-block column loop in a row-parallel Metal kernel for eligible FP32 working weights on MPS. The kernel keeps each lane's working weight in a register and computes the per-weight loss term alongside the update. For GPTAQ, it also applies the activation correction inside the block. Torch propagates the correction to later blocks and sums the losses in the same order as the eager loop.

The block kernel can also fit per-channel weight grids for complete groups within the block. Set `kernel={"mlx_gptq_block": False}` to use the eager block loop. The [separate Metal weight grid fit](MLX-Apple-Silicon#metal-weight-grid-fitting) has its own dispatch conditions and disable switch. See [Metal GPTQ block update](MLX-Apple-Silicon#metal-gptq-block-update) for GPTQ and GPTAQ eligibility and benchmarks.

### GPTAQ: native inputs and the activation-difference term

At the pinned source, **routed experts do not pair native and replayed tokens by call order**: routing may change the token subset, so tasks structurally marked `is_routed_expert` omit the native delta and use GPTQ-style compensation. Modules with insufficient calibration coverage take the [data-independent fallback](#insufficient-calibration-fallback) instead. See the [implementation](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/gptaq.py).

`GPTAQ` subclasses `GPTQ`, but it keeps its own input-statistics recurrence and block loop. Its constructor takes `module: NamedModule`, a configuration, and the optional region timer. It consumes native inputs from module state under `NATIVE_INPUTS_STATE_KEY = "native_inp"`.

The calibration lifecycle supplies two input streams:

| Stream | Role |
| --- | --- |
| Native reference | Detached inputs captured by `NativeProcessor` before the downstream quantized replay |
| Current/replayed input | Inputs seen during quantization after upstream changes and any active activation replay |

GPTAQ flattens all leading dimensions of Linear and Transformers `Conv1D` inputs, including 4-D multi-head latent attention (MLA) captures. When native correction is active, it flattens the matching native inputs the same way. It converts the aligned matrices to FP32 and maintains both `H` and `dXXT`. In its channel-by-token representation, the updates include `inp @ inp.T` and `(native_inp - inp) @ inp.T`. Its recurrence is normalized by calibration requests, while `nsamples` tracks activation columns/tokens.

GPTQ, GPTAQ, and FOEM unfold `nn.Conv1d` and `nn.Conv2d` activations using the layer's stride, dilation, and effective padding, including nonzero padding modes and asymmetric `padding="same"` splits. For grouped convolutions, each group contributes separate patch rows, so the column count matches one weight row. GPTAQ and FOEM use the same patches for the native-input correction and use each column's pre-update weight when applying that correction to later blocks. For GPTAQ and FOEM, tensor-parallel channel padding extends both replayed and native inputs with zeros before accumulation. BF16 asymmetric solves keep exact FP32 reconstruction for packing when BF16 rounding would change the selected codes. [GPTAQ capture and solve](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/gptaq.py) · [FOEM capture and solve](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/foem.py)

For GPTAQ and FOEM, the finalized Hessian's device is the solve device. Multi-GPU task reassignment moves `dXXT` alongside `H` and any cloned weights; the solvers also align their companion matrix and pre-cloned weights to `H.device` before quantization. This prevents a device-mismatch failure when calibration ran on one device but the solve moved elsewhere, including the single-device-accumulation fast path. The native-reference `device` setting is not a separate destination for the solve's correction matrix.

For a module using aligned native inputs, after neutralization, ordering, and inverse-factor computation, it forms the correction:

```python
P = self.qcfg.gptaq.alpha * ((self.dXXT @ Hinv.T).triu(diagonal=1)) @ Hinv
```

The GPTAQ column loop uses both Hessian compensation and this native-versus-current activation correction. `_token_normalized_avg_loss()` converts its batch-normalized loss sum into GPTQ-compatible token-normalized reporting. A prepared task must have non-`None` `qcfg.gptaq`; the loop checks this after computing the inverse and raises `ValueError` if it is absent. Constructing a task without its required native cache can fail earlier.

GPTAQ does not automatically inherit every optimization or recovery policy from `GPTQ.quantize()`:

| Feature | GPTAQ behavior at this revision |
| --- | --- |
| Ordering | Implements `desc_act`, `act_group_aware`, and natural order; group-aware ordering permutes weights/Hessian/native cross-term together and restores packed group metadata |
| Input statistics | Its own float32 recurrence; does not use `HessianConfig` chunked Gram accumulation |
| Shared-input reuse | Compatible explicit groups can share capture within the same quantizer kind; followers copy both `H` and `dXXT`. Plain-GPTQ inverse-factor caching remains separate |
| Fused CUDA block update | Not used by the GPTAQ loop |
| Low-sample and NaN recovery | Coverage strictly below the configured absolute or percentage threshold uses the selected fallback. Zero samples and a missing Hessian have a separate guard. A NaN average loss raises `ValueError`. |
| Inverse failure | A classified CUDA/ROCm allocation failure during the inverse or native-delta product retries once on CPU; a missing factor selects shared data-independent RTN before the block loop |
| Input reshape | Flattens Linear/Transformers `Conv1D` inputs and unfolds `nn.Conv1d`/`nn.Conv2d` patches, including grouped convolutions; this does not imply embedding support |

GPTAQ and FOEM truncate tensor-parallel padding before reshaping weights and exporting scale/zero/group metadata. FOEM counts calibration tokens rather than forward requests for Hessian normalization and loss reporting; its native MLX shortcut is not selected for group-aware ordering or padded projections. These corrections do not add chunked/shared Hessian processing to either solver.

Both fit the initial per-channel grid after zeroing calibration-dead columns. FOEM skips empty routed batches before updating device statistics, so padding-only batches contribute neither tokens nor a division by zero.

For GPTAQ/FOEM inverse-stage CPU recovery, working weights, Hessian, native-delta state, ordering permutations, and static-group quantizers move together. The solver refits quantizer parameters on CPU, then returns reconstructed weights to the original module device. This includes cuSOLVER/hipSOLVER allocation failures and allocation failure in the native-delta product, but not arbitrary solver errors or a general block-loop OOM retry. Host workspace is still required. See the [GPTAQ solver](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/gptaq.py) and [FOEM solver](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/foem.py).

The alpha-zero MLX FOEM shortcut applies `beta` to the first column of each subsequent group after its trailing Hessian update, matching Torch's block-boundary correction. With `beta=0` that additional correction is a no-op; this does not broaden MLX eligibility. See [MLX solver contracts](MLX-Apple-Silicon#rtn-gptaq-foem-and-qqq).

A positive GPTAQ or FOEM `alpha` requests the model-wide native capture pass, whether set at the top level or in a per-module `dynamic` rule. An `alpha` of zero skips the native capture and cross-term work for that stage. In a matching `dynamic` rule, `True` selects the default stage config and `False` disables the stage for that projection. [Native capture config](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/config.py) · [Per-module GPTQ config](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/looper/gptq_processor.py)

Dense replay still runs across the model. Only non-routed modules whose selected GPTAQ or FOEM task has positive `alpha` cache native inputs. A dynamic rule can place that cache on a different `device`. Omitting the device or using the typed config's default inherits the global placement. To explicitly select automatic placement over a global CPU setting, use `"device": "auto"` in the rule's `gptaq` or `foem` dictionary. [Native input placement](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/looper/native_processor.py)

GPTAQ uses `alpha` to scale the replay-drift correction. Activation precision and Hessian damping have separate settings. Include GPTAQ's extra native-input cache and cross-term matrix in memory planning. The GB10 W4A4 campaign dropped GPTAQ from accuracy qualification because of its memory requirements. The [guarded checkpoint-only experiment](Evaluation#related-tools-and-historical-notes) remains available.

### RTN: direct weight-only quantization

`gptqmodel/quantization/rtn.py` defines:

```python
def __init__(self, module: nn.Module, qcfg: RTNConfig):
    ...

def quantize(self):
    ...
```

`quantize()` runs under `torch.inference_mode()`. The task supports `nn.Linear`, `nn.Conv1d`, `nn.Conv2d`, and Transformers `Conv1D`. It clones/reshapes weights, applies tensor-parallel padding if required, determines the effective group size, fits parameters per group, and directly rounds/dequantizes the weights. It never enters GPTQ's activation/Hessian lifecycle. If the subtraction of finite affine range endpoints overflows, the grid fit divides the endpoints before subtracting to preserve a representable scale.

Optional smoothing can change range fitting. A supplied `SmoothMSE()` defaults to `steps=32` and `maxshrink=0.8`, so the smallest candidate retains 80% of the range. `mse_optimal_quant()` scores both `clamp(maxshrink, 1e-3, 1.0)` and the unshrunk multiplier `1.0`, then probes the interior with a logarithmic ternary search and refines three nearby candidates. RTN weights squared error by each element's absolute weight plus the row's mean absolute weight. A narrower range wins only when it improves this weighted error over the unshrunk grid. The reported loss still uses mean absolute error (`rtn: {mean_abs_err:.7f}`); damping is `0.0` and sample count is `0` because no calibration inputs were captured.

Torch RTN bounds the integer codes so the reconstructed weight fits the finite range of the source floating-point dtype. With symmetric INT4 and an FP16 group peak of 61440, the lowest code would reconstruct to -65536 and become negative infinity on narrowing. The bound selects the next code, which reconstructs to -57344 after narrowing. The ordinary MSE shrink grid and the SmoothMSE search also apply the bound when scoring candidates. Row/column smoothing accounts for the factor restored after quantization. [Finite reconstruction range](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/quantization-scale-storage.md#finite-reconstruction-range)

RTN skips unsupported placeholders in definitions that allow optional layers. For example, Nemotron-H can expose `mixer.fc1_latent_proj` as an `nn.Identity` when `moe_latent_size` is unset. RTN leaves that placeholder in place and continues quantizing the supported projections. A definition with `layer_modules_strict=True` still raises a missing-layer `ValueError`. See the [weight-only looper](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/looper/weight_only_looper.py) and [Nemotron-H definition](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/models/definitions/nemotron_h.py).

RTN has a separate MLX quantization fast path:

| Eligibility | Required value |
| --- | --- |
| OS / architecture | Darwin / arm64 |
| Dependency | `mlx.core` imports successfully |
| Weight device | CPU or MPS |
| Weight shape / size | Two-dimensional, at least `256 * 1024` elements |
| Smoothing | None |
| Bits | Integer 2–8 |
| Group size | `-1` or positive |

The MLX path copies quantized weights, scales, and zeros back into Torch-owned tensors. Otherwise RTN uses its Torch implementation. See [MLX Apple Silicon](MLX-Apple-Silicon) for quantization and inference support. [RTN Torch bridge](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/rtn.py)

### FP16 checkpoint scale range

For integer weight quantization, `Quantizer.find_params(..., weight=True)` bounds nonnegative scales at `2**-24`, the smallest positive FP16 subnormal, before computing integer codes and affine zero points. MSE shrink candidates use the same bound before scoring. Near-dead groups, including scales that underflow to zero during arithmetic, therefore get a representable weight grid. Activation ranges and ternary endpoints retain their own semantics; exact zero ranges still use the sentinel-range handling above.

GPTQ fallback strategies and standalone RTN follow this storage contract too. `SmoothMSE` uses the `2**-24` floor during candidate selection and reconstruction. With `SmoothRowCol(axis="row")`, Torch RTN and GPTQ's RTN fallback divide the scale floor and any reconstruction cap by each row's smoothing factor before fitting. Each adjusted limit applies only to its own row. The MIDPOINT, MEAN, MEDIAN, and STDCLIP fallbacks also apply both limits in the smoothed domain so restored weights stay within the source dtype's finite range. [Weight-grid fit limits](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/quantization-grid-bounds.md) · [Quantization scale storage](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/quantization-scale-storage.md)

The shared GPTQ `PackableQuantLinear` packers store `scales` as FP16, even when source weights or quantization arithmetic use BF16/FP32. `pack_block()`, `pack_gpu()`, and `pack_original()` call `_scales_for_storage()` before registering that buffer. Packing raises `ValueError` if a source scale is nonfinite, a finite scale becomes nonfinite in FP16, or a nonzero scale rounds to zero. The error names the tensor (for example, `layer.q_proj.scales`) and reports counts for `source nonfinite`, `cast overflow`, and `cast underflow`, plus the largest finite offending magnitude when available.

The guard checks the **actual cast result**, not a simple comparison against FP16's largest finite value:

| FP32 source scale | FP16 result | Packing behavior |
| --- | --- | --- |
| `65504` or `65505` | `65504` | Accepted; ordinary finite FP16 rounding is allowed |
| `65520` | Infinity | Rejected as cast overflow; the preceding FP32 value still rounds to `65504` |
| `2**-25` | Zero | Rejected as cast underflow; the next higher FP32 value rounds to the smallest FP16 subnormal, `2**-24` |
| Exact zero | Zero | Not rejected by this guard; the quantizer's `_replace_zero_scale()` separately handles zero scales before packing |

This is a checkpoint-representation limit, not a calibration-memory or inference-backend error. The packers do not clamp invalid stored scales: codes computed from the source scales would no longer match them. A wider source/model dtype does not widen these FP16 checkpoint buffers. Inspect the named module's weights and scale range before retrying, and do not patch the saved scales independently of their packed codes. This contract is specific to these shared GPTQ packers; [Torch AWQ](AWQ#portable-torch-and-fused-cpuxpu-paths) has its own source-precision storage behavior. See the [source scale-storage guide](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/gptq-scale-storage-range.md).

## Looper integration

The normal model API uses `GPTQProcessor`, not direct user-managed Hessians.

| Phase | Implementation behavior |
| --- | --- |
| Per-module configuration | `clone_gptq_config_for_module()` deep-copies the config and applies supported dynamic overrides, including bits, group size, Hessian settings, and [ADMM-Q solver settings](QuantizeConfig-Reference#admmqconfig) |
| Task selection | `preprocess()` selects `GPTAQ`, `G2PTQ`, `FOEM`, `ADMMQ`, or `JointQ` according to the effective config, with `GPTQ` as the default |
| Quantizer setup | Configures each task quantizer with `perchannel=True` |
| Capture | `pre_process_fwd_hook()` routes activations to `add_batch()`, with masking/per-sample and embedding handling |
| Shared-input reuse | Compatible explicit shared-input groups can elect a Hessian leader; followers adopt copied Hessian data and can reuse compatible inverse factors |
| Solve | `process()` calls `g.quantize()`, records timing/loss/sample/damping information, moves scale/zero/group payloads to CPU, and assigns rounded weights to the module |
| Pack | `submodule_finalize()` creates the runtime quantized module and calls `pack_module(...)` |
| Finish | Marks the model quantized and records `METHOD.GPTQ` or preserves `METHOD.ADMMQ` for ADMM-Q |

Shared-input deduplication through `HessianConfig.dedup_shared_inputs=True` requires an explicit model-plan group and matching capture signatures. GPTQ and ADMM-Q use the same signature, including Hessian settings. GPTAQ and FOEM each have their own signature, require matching native-delta modes, and copy `dXXT` alongside `H`. JointQ uses its own signature and shares only `H`. The attention-sink policy is shared by the calibration run. QQQ, VPTQ, MACaQ and eligible plain-GPTQ EXL3 captures use the same explicit model-plan leader election. QQQ GSQ and EXL3 `w3` aliases already sharing state are excluded. Set `dedup_shared_inputs=False` to collect independently where the method exposes `HessianConfig`. MACaQ and EXL3 always use eligible groups. See the [capture signature implementation](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/looper/gptq_processor.py).

Sharing requires matching effective sink-row caps, not just the same configured cap: activation-order options can change whether it applies to a projection. When a follower adopts a leader's Hessian, `adopt_hessian_from()` synchronizes and releases deferred reduction/copy-source references for both tasks immediately after adoption. It keeps the leader's live Hessian and the follower's private copy, but no longer retains obsolete reduction partials until each task enters `quantize()`. This reduces transient memory overlap for shared-input groups without changing `dedup_shared_inputs` or the quantization result. See the [GPTQ implementation](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/gptq.py).

If CUDA runs out of memory while allocating the final Hessian, staging partials or copying a shared Hessian, plain GPTQ without GSQ can finish on CPU. It keeps contributions already accumulated and retries placement on the target device at solve time. If that allocation also fails, GPTQ can solve on CPU. Allow host memory for the full FP32 Hessian and solver workspace. [Hessian finalization](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/gptq.py)

With activation-order permutation, GPTAQ and FOEM can release the original FP32 Hessian as soon as the solver switches to the permuted copy. This removes one input-width-squared tensor from the overlap at the solver's memory peak. If the per-module solve fails or is interrupted, the processor attempts to release Hessian state before re-raising. A shared capture stays live until its last owner releases it. See [quantization memory](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/quantization-memory.md#6-no-caller-pins-the-task-hessian-across-quantize).

For GPTAQ, `BaseQModel` inserts a `NativeProcessor` before quantization processing. It captures detached inputs on the configured native-reference device and transfers the cache into module state for the GPTAQ task. With the same prepared dataset and the standard model-capture hooks, GPTAQ and FOEM reuse the first-layer capture instead of repeating the initial model forward; each processor owns its own replay state. GPTAQ and FOEM pair native inputs to replay inputs by calibration batch index, so out-of-order device completion cannot silently mix batches. Their Hessian/native-delta partials accumulate per device and reduce in stable device order before solving, weighted by batch requests for GPTAQ and tokens for FOEM. See [native passes](Quantization-Lifecycle#11-native-and-dequantization-passes). RTN instead selects the model's weight-only lifecycle through `RTNConfig.uses_weight_only_lifecycle()`; it does not invoke the GPTQ calibration processor with an empty dataset.

See [Looper Processors](Looper-Processors), [Quantization Lifecycle](Quantization-Lifecycle), and [Model Definitions and Module Tree](Model-Definitions-and-Module-Tree).

## Quantization protocol: algorithm versus representation

GPTQ's sink-row norm calculation recovers finite norms when squaring large finite inputs would overflow FP32. The GPTAQ and FOEM solves keep their working precision with ambient autocast enabled. FOEM with `beta=0` skips the raw-weight snapshot used by beta feedback. [Calibration numerics](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/gptq-hessian-accumulation.md)

`docs/quantization_protocol.md` describes a version-2 protocol organized as `version` and ordered `stages`, with rules matching model objects and configuring `weight`, `input`, `output`, or `kv_cache` targets. Its key distinction for GPTQ is:

| Section | Question answered | Example intent |
| --- | --- | --- |
| `prepare` | What transforms happen before quantization? | Weight smoothing |
| `quantize` | How are quantized values produced? | GPTQ versus RTN |
| `quantize.fallback` | What if calibration evidence is insufficient? | RTN fallback for sparse expert traffic |
| `export` | How is the result represented? | GPTQ-packed weights versus AWQ GEMM layout |

The design document contains forward-looking DSL examples, multi-rule patch semantics, and activation-aware `activation_mode="ignore"`, `"fake"`, and a reserved `"real"` mode. Those examples are **not all implemented constructor arguments**. In particular, they are not a `v2` flag and should not be passed indiscriminately to `GPTQConfig`.

The [implemented compiler](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/protocol.py) parses protocol version `2` and requires exactly one rule carrying a weight target for config compilation; action-only rules/stages may accompany it. Aliases, `stop`, and non-default target replacement modes are rejected. This is not a general input/output/KV-cache compiler. Method compilation supports `"gguf"`, `"gptq"`, and `"awq"`; use `RTNConfig` directly for RTN.

Config compilation validates registered rule `actions` but does not execute them. `apply_plan_actions()` executes them against a live model; `compile_and_apply_plan()` combines those steps. Actions needing activation statistics, such as SmoothQuant, also need a calibration callback. See the [public action guide](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/protocol-actions.md) before using multi-stage plans.

This single-rule GPTQ example uses the implemented mapping API:

```python
from gptqmodel.quantization.protocol import compile_protocol_to_quantize_config

qcfg = compile_protocol_to_quantize_config({
    "version": 2,
    "stages": [{
        "name": "ptq",
        "rules": [{
            "match": "*",
            "weight": {
                "quantize": {
                    "method": "gptq",
                    "bits": 4,
                    "group_size": 128,
                    "sym": True,
                    "desc_act": False,
                    "act_group_aware": True,
                },
                "export": {"format": "gptq"},
            },
        }],
    }],
})
```

The compiler rejects any rule requesting `input`, `output`, or `kv_cache` with `NotImplementedError`, even if that rule also contains `weight`. It rejects unknown `weight.quantize` arguments with `ValueError` rather than silently dropping them:

| Method | Accepted arguments beyond `method` |
| --- | --- |
| GPTQ | `bits`, `group_size`, `sym`, `desc_act`, `act_group_aware` |
| AWQ | `bits`, `group_size`, `sym`, `desc_act` |
| GGUF | `bits` |

The parser also rejects unknown keys at the root, stage, rule, target, and export levels with `ValueError`. The error lists accepted keys and suggests a close spelling when one exists (for example, `varient` → `variant`). Rule `stop` and supported weight booleans (`sym`, `desc_act`, `act_group_aware`) must be actual booleans; a quoted `"false"` or a numeric `0` raises `TypeError` instead of being coerced.

The compiler rejects nonempty `weight.export.options` or a non-null `weight.export.version` with `NotImplementedError`, including for GGUF. `weight.export.impl` remains accepted but does not change the encoded layout or select a backend during compilation.

For example, `act_order`, `damp_percent`, `fallback`, `symmetric`, and `group-size` are not accepted weight-target keys. GPTQ/AWQ also reject `weight.prepare`; use the concrete config API for options outside this compiler subset. YAML parsing uses `yaml.safe_load` and requires PyYAML. Parsing a plan does not prove it can compile. See the [compilation contract](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/quantization_protocol.md#compilation-validation).

## Accuracy and low-precision activations

### Ordinary GPTQ is not W4A4

With `activation=None`, ordinary GPTQ keeps its weight-only calibration/inference behavior. The opt-in W4A policies change selected GEMM operands while retaining ordinary INT32-packed GPTQ `qweight`, `qzeros`, `scales`, and `g_idx` in the checkpoint. They do not establish that GPTAQ is enabled or that all model operations run at four or eight bits.

The GB10 guide distinguishes:

| Policy | Activation operand | Weight arithmetic |
| --- | --- | --- |
| `w4afp8` | E4M3 with one dynamic scale per token | Exact centered INT4 codes represented in E4M3; original GPTQ group scales applied to partial products |
| `w4a_nvfp4` | E2M1 codes with per-16 E4M3 scales and a global scale | Two exact E2M1 integer planes reconstruct centered INT4 values; original GPTQ group scales remain authoritative |

Residual arithmetic, RMSNorm, attention internals, RoPE, SiLU, and the current KV cache are not thereby converted into fully low-precision arithmetic. The current transport keeps a wider reference for residual/norm operations; selected GEMMs consume encoded operands and scales. Q/K/V share an encoded normalized input, as do gate/up. The checkpoint weight codebook remains GPTQ's codebook.

For fresh quantization, activation replay rounds selected Linear inputs before Hessian capture and propagates their effects downstream. The replay keeps decoded GEMM operands in FP32 until the projection and returns outputs to the model dtype, matching the intended inference arithmetic. Merely attaching a policy to already packed weights does not redo the GPTQ solve.

### Requirements and scope

| Component | Verified requirements / scope |
| --- | --- |
| Package at this source baseline | Python `>=3.11`; requirements include Torch `>=2.15.0`; consult the installation page for the complete environment |
| Ordinary GPTQ / GPTAQ | PyTorch computation plus a compatible selected model/device/backend; the optional CUDA block extension is not required for the eager algorithm |
| Native GPTQ block update | Working Torch JIT-extension/CUDA build toolchain; full 128-column blocks and the dispatch conditions above |
| RTN MLX fast path | Optional `mlx.core`, Darwin arm64, and the eligibility conditions above |
| W4A FP8 runtime | Linux CUDA, Triton FP8 support, FP16/BF16 model dtype; backend minimum compute capability `(8, 9)` |
| W4A NVFP4 runtime | Linux CUDA, FP16/BF16, group size 128, symmetric 4-bit weights, `desc_act=False`, int32 packing; backend minimum compute capability `(12, 1)` |
| GB10 recorded accuracy | Llama 3.2 1B Instruct and explicitly selected decoder coverage; not a guarantee for other models, hardware, or recipes |

The W4A backends have zero AUTO-selection priority. An ordinary GPTQ run does not opt into them by merely importing their module definitions. See [FP8 and NVFP4](FP8-and-NVFP4) for full activation-policy and kernel requirements.

Both current W4A backends require 4-bit symmetric group-128 `gptq`/`gptq_v2` checkpoints, `desc_act=False`, int32 packing, and `lm_head=False`. They declare input features divisible by 128 and output features divisible by 32, without automatic padding, training, or adapter support. The activation config rejects dynamic weight-layout overrides containing `bits`, `sym`, `group_size`, or `desc_act`. NVFP4 additionally checks for Triton activation packing, `torch.float4_e2m1fn_x2`, and `torch.nn.functional.scaled_mm`, `ScalingType`, and `SwizzleType` support. These restrictions also apply to the FP8 policy where applicable; the package dependency floor does not replace the native FP4 API checks. Do not assume that a CUDA device with FP8 support can execute NVFP4.

For an eligible model and device, the current explicit opt-in configuration can be written as:

```python
qcfg = GPTQConfig(
    bits=4,
    group_size=128,
    sym=True,
    desc_act=False,
    activation={
        "mode": "w4a_nvfp4",
        "recipe": "least_squares_grid",
        "attention": {"mode": "w4afp8"},
    },
)
```

This selects a mixed operand policy, not a general accuracy guarantee. Current `ActivationConfig` accepts `mode`, `recipe`, `attention`, `mlp`, and `global_scales`; it does not accept the historical `activation.version` field shown in older experiment excerpts. Those policy versions are unrelated to the `gptq_v2` checkpoint format. Use `activation="w4afp8"` for the separate per-token FP8 policy, or omit `activation` for ordinary GPTQ.

In training mode with gradient checkpointing enabled, the rebound W4A decoder forward calls Transformers' configured checkpoint function. The call changes a truthy `use_cache` to `False`. It also sets supplied `cache` and `layer_past` to `None`, even when `use_cache` is absent or already false. Layers that explicitly declare they can checkpoint with a cache keep those arguments. Enable checkpointing through `gradient_checkpointing_enable()` to install the function before the training forward. [W4A forward binding](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/nn_modules/qlinear/w4a_llama_stream.py)

### What the recorded results establish

`docs/gptq-w4a-gb10.md` is the usage/validation guide, while `docs/gptq-w4a-accuracy-notes.md` is an experimental log that includes failed and superseded runs. Its introductory description of an “accepted” balanced policy is not equivalent to a statistically passed noninferiority gate.

The appendix's latest full-model validation section, dated **2026-10-07**, reports saved-checkpoint inference at runtime commit `7b6814c2`. All 16 decoder layers and 112 projections were selected. Each policy was compared against its own same-weight W4A16 control over all 1,209 GSM8K Platinum rows:

| Policy | W4A16 correct / 1,209 | Activation-policy correct / 1,209 | Change | Paired 95% CI | Budget verdict |
| --- | --- | --- | --- | --- | --- |
| Balanced A4: FP8 attention, NVFP4 MLP, `least_squares_grid` | 502 (41.52%) | 474 (39.21%) | −2.316 percentage points | [−4.729, +0.097] pp | `inconclusive` |
| Per-token FP8, `w4afp8` | 432 (35.73%) | 438 (36.23%) | +0.496 percentage points | [−1.618, +2.611] pp | `within_budget` |

The two rows use **different GPTQ weight checkpoints**. Their absolute activation scores are not an A4-versus-A8 comparison. This particular validation covered saved-checkpoint inference, not fresh quantization.

Other useful lessons from the campaign:

- On one fixed A4-aware plain-GPTQ checkpoint, uniform dynamic NVFP4 scored 412/1,209 against 502/1,209 at W4A16: a −7.44 pp confirmed regression. Keeping attention at FP8, preserving the wider residual reference, and using `least_squares_grid` recovered the balanced policy's 474/1,209 without changing saved weight bytes.
- The same checkpoint with all 16 MLPs promoted to FP8 scored 506/1,209 (+0.33 pp, `within_budget`). Promoting only layers 10, 11, 12, and 15 scored 484/1,209 (−1.49 pp), but remained `inconclusive`; a favorable point estimate is not a passed confidence-interval gate.
- GPTAQ was dropped from A4 accuracy qualification because its extra state exceeded the GB10 memory budget with the required 2 GiB reserve. The GB10 wrapper supports a [checkpoint-only GPTAQ experiment](Evaluation#related-tools-and-historical-notes). The archived checkpoint received no A4 evaluation.
- Kernel-oracle, lifecycle, and encoded-boundary tests validate numerical/transport contracts. They do not establish downstream quality by themselves.

### Evaluation and calibration discipline

The guide's provisional acceptance test requires the paired 95% interval to rule out a loss greater than **2 percentage points** on the full GSM8K Platinum dataset. An `inconclusive` verdict is not a pass. ARC-Challenge is a sensitivity diagnostic, not the controlling acceptance task.

For meaningful comparisons:

1. Use identical weights for the W4A16 control and its activation-policy candidate; preserve the saved per-row baseline.
2. Match rendered prompts, tokenizer artifacts, targets, row order, and generation settings. Freeze date-dependent chat-template content.
3. Separate calibration/fit data, selection data, and benchmark evaluation data. The W4A calibration loader verifies artifacts and rejects normalized 13-word question overlaps against its evaluation exclusion registry.
4. Verify actual decoder coverage. Historical two-layer fast checkpoints cannot stand in for a full 16-layer run just because the evaluation used all rows.
5. Report point estimates, confidence intervals, and paired correctness flips. Recovered answers and changed answers are different statistics.
6. Keep fresh calibration and loaded-checkpoint inference claims separate; neither retroactively validates the other.

For the representative GB10 calibration, the guide specifies 512 calibration rows with concatenation length 2,048. Its 32-record runs are transport checks, not a production calibration recipe. GB10 tests must run sequentially through `tests/models/run_w4a_gb10_safe.sh`, which preserves 2 GiB physical/cgroup memory headroom, disables swap in its scope, and guards the shared-memory GPU workload. Quantize/save and reload/audit run in separate guarded processes to avoid retaining quantization objects during a second model load.

See [Evaluation](Evaluation) and [Troubleshooting and FAQ](Troubleshooting-and-FAQ). Treat campaign numbers as model-, checkpoint-, policy-, prompt-, and runtime-specific measurements rather than universal GPTQ accuracy guarantees.

## GSQ refinement

`GPTQConfig.gsq` opts calibrated `nn.Linear` modules into Gumbel-Softmax refinement after the ordinary GPTQ solve: hard code assignments are re-sampled against the calibration Hessian and kept only when an export-aware candidate improves the local objective. It requires `format` in GPTQ, GPTQ_V2, or GPTQ_P, plain GPTQ (no `gptaq`, `foem`, or `mock_quantization`), and calibration activations; tensor-parallel padded projections are rejected. `RTNConfig.gsq` offers the same refinement on scalar GPTQ or AWQ export formats, with AWQ-family formats requiring 4 bits. `GPTQConfig.gsq_training` instead selects the staged dense-Llama/Qwen3 block-training recipe (`initializer` `gptq` or `rtn`). See [GSQ](GSQ) for field tables, per-module `modules`/dynamic selection, and staged requirements.

## Pitfalls and edge cases

| Symptom or assumption | What to check |
| --- | --- |
| “`v2=True` enables the current algorithm” | No such `GPTQConfig` field exists; use nested `GPTAQConfig` for GPTAQ and `FORMAT.GPTQ_V2` for checkpoint zeros |
| “`desc_act=False` means natural order” | GPTQ currently resolves `act_group_aware` to `True`; explicitly disable both for natural order |
| Ordering configuration error | Do not explicitly enable both classic and group-aware ordering |
| Static groups with `group_size=-1` | Static precomputation expects a positive group step; use a positive group size or disable static groups |
| Full-row GPTQ warns about a no-op ordering flag | `group_size <= 0` leaves nothing for `act_group_aware` to permute, so the config disables it with a warning; set `act_group_aware=False` explicitly to silence it. Older revisions rejected the combination at task construction |
| GPTAQ does not honor a plain-GPTQ optimization/recovery setting | Its overridden recurrence and solve support group-aware ordering and failed-inverse RTN recovery, but not chunked Hessian accumulation, shared-factor reuse, fused block updates, or ordinary GPTQ's low-sample/NaN policies |
| Cholesky failure or unexpectedly large damping | Check calibration coverage, dead channels, selected retry damping, and fallback logs; a bigger damping value is not a proof of better accuracy |
| Some MoE experts have little traffic | GPTQ, GPTAQ, and FOEM apply the configured low-coverage threshold per module. Zero coverage also activates their separate safety guards. |
| Hessian staging is bounded but memory still grows | The dense square Hessian, inverse factor, weights, native-reference caches, and other workspace still consume memory |
| A run completes with NaN-related recovery warnings | GPTQ can retry with mock quantization when fallback is configured; inspect logs rather than accepting completion as a quality result |
| Packing reports `scale value(s) cannot be stored as fp16` | Check the named tensor and nonfinite/overflow/underflow counts; a BF16/FP32 source does not widen the shared GPTQ packers' FP16 scales. See [FP16 checkpoint scale range](#fp16-checkpoint-scale-range) |
| Comparing GPTQ and RTN `avg_loss` directly | RTN reports mean absolute weight error as a string; GPTQ reports a sample-normalized Hessian reconstruction metric |
| Assuming `mock_quantization=True` is a fast accuracy mode | It uses simplified computation for validation, not the ordinary second-order solve |
| CUDA extension unavailable | Check compiler/build diagnostics or use the eager path; do not confuse it with the inference backend |
| Loading an asymmetric legacy checkpoint fails | Check original producer/version metadata and zero-point convention; do not hand-edit packed zeros |
| Good kernel parity but poor benchmark quality | Check full decoder coverage, calibration/evaluation disjointness, prompts/tokenization, and paired downstream measurements |
| W4A4 label interpreted as four-bit attention/KV/residual math everywhere | Only selected GEMM operands use the encoded formats; wider internal operators and residual references remain |

## Source files

Research background: [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323). The GPTAQ correction and RTN behavior here are described by their GPT-QModel implementation links below.

Links below point to the documented revision so signatures and defaults can be audited independently of later changes.

| Source | Responsibilities |
| --- | --- |
| [`gptqmodel/nn_modules/qlinear/__init__.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/nn_modules/qlinear/__init__.py) and [`docs/gptq-scale-storage-range.md`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/gptq-scale-storage-range.md) | Shared GPTQ packers and FP16 scale-storage validation |
| [`gptqmodel/quantization/gptq.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/gptq.py) | GPTQ tasks, Hessian lifecycle, inverse recovery, ordering, block loop, fallbacks, compatibility wrappers |
| [`gptqmodel/quantization/quantizer.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/quantizer.py) | Ranges, affine rounding, dead-column helpers, vectorized MSE grid |
| [`gptqmodel/quantization/gptaq.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/gptaq.py) | Native-reference cross term and activation-aware solve |
| [`gptqmodel/quantization/rtn.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/rtn.py) | Weight-only rounding, smoothing, optional MLX dispatch |
| [`gptqmodel/quantization/fallback_smooth.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/fallback_smooth.py) | Shared smoothing and ternary MSE range search used by RTN/fallbacks |
| [`gptqmodel/utils/fallback.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/utils/fallback.py) | Absolute/percentage threshold resolution and strict low-sample fallback comparison |
| [`gptqmodel/quantization/gptq_cuda.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/gptq_cuda.py) | Optional native block-update loader |
| [`gptqmodel/utils/env.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/utils/env.py) | Boolean environment-flag parsing, including the CUDA block-update opt-out |
| [`gptqmodel_ext/gptq_block`](https://github.com/ModelCloud/GPTQModel/tree/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel_ext/gptq_block) | C++ registration and CUDA within-block kernel |
| [`gptqmodel/quantization/config.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/config.py) | Method-specific dataclasses, defaults, normalization, enums, serialization |
| [`gptqmodel/looper/gptq_processor.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/looper/gptq_processor.py) | Task selection, dynamic config, hooks, shared inputs, quantization, packing |
| [`gptqmodel/looper/native_processor.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/looper/native_processor.py) | GPTAQ/FOEM native input capture and placement |
| [`gptqmodel/looper/module_looper.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/looper/module_looper.py) | Sequential subset replay and execution coordination |
| [`gptqmodel/models/base.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/models/base.py) | Public quantization lifecycle, calibration requirements, processor construction |
| [`gptqmodel/models/loader.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/models/loader.py) and [`gptqmodel/utils/model.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/utils/model.py) | Checkpoint compatibility and packed-zero conversion |
| [`gptqmodel/quantization/protocol.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/protocol.py) | Implemented protocol parser and restricted config compiler |
| [`docs/quantization_protocol.md`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/quantization_protocol.md) | Broader protocol design, matching/override model, algorithm/export distinction |
| [`docs/gptq-w4a-gb10.md`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/gptq-w4a-gb10.md) | W4A usage, transport, requirements, quality gates, memory-safe validation |
| [`docs/gptq-w4a-accuracy-notes.md`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/gptq-w4a-accuracy-notes.md) | Recorded experiments, failed candidates, same-weight comparisons, dated full-model results |
| [`gptqmodel/nn_modules/qlinear/w4a_floatx.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/nn_modules/qlinear/w4a_floatx.py) and [`w4a_nvfp4.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/nn_modules/qlinear/w4a_nvfp4.py) | Actual FP8/NVFP4 backend support declarations and hardware validation |
| [`pyproject.toml`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/pyproject.toml) and [`requirements.txt`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/requirements.txt) | Python and dependency requirements at this revision |

## See also

**Next:** [choose a method and dtype](Choosing-a-Method-and-Dtype), [reload your checkpoint](Loading-and-Inference), then [evaluate it](Evaluation).

- [What Is Quantization](What-Is-Quantization)
- [Installation and Quickstart](Installation-and-Quickstart)
- [QuantizeConfig Reference](QuantizeConfig-Reference)
- [Quantization Lifecycle](Quantization-Lifecycle)
- [Looper Processors](Looper-Processors)
- [Packing Formats and Compatibility](Packing-Formats-and-Compatibility)
- [Kernel Backends Reference](Kernel-Backends-Reference)
- [Loading and Inference](Loading-and-Inference)
- [Memory Offload and Multi-GPU](Memory-Offload-and-Multi-GPU)
- [FP8 and NVFP4](FP8-and-NVFP4)
- [MLX Apple Silicon](MLX-Apple-Silicon)
- [AWQ](AWQ)
- [GSQ](GSQ)
- [Evaluation](Evaluation)
- [Troubleshooting and FAQ](Troubleshooting-and-FAQ)
- [Developer Guide](Developer-Guide)
