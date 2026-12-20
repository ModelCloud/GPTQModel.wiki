# 🛠️ Rotations, Smoothing, and Norm Tuning

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [Overview](#overview)
- [Workflow at a glance](#workflow-at-a-glance)
- [🚀 Use it: practical recipes](#-use-it-practical-recipes)
- [🧠 Go deeper: intuition and reference](#-go-deeper-intuition-and-reference)

</details>
<!-- navigation:end -->

<a id="rotations-smoothing-and-norm-tuning"></a>

These tools improve different parts of a quantization recipe: spread difficult values with a rotation, fit weight ranges with smoothing, or tune a small set of normalization parameters after quantization.

**For:** readers with a working baseline who want to make one controlled quality experiment at a time. This is a menu, not a checklist to enable everything.

## Overview

GPT-QModel provides several independent ways to change the numerical problem around quantization. They operate at different points in the lifecycle and are not interchangeable:

| Technique | When it runs | What changes | Main entry point |
| --- | --- | --- | --- |
| Orthogonal rotation | Before weight quantization | Floating-point weights, fused normalization gains, and the activation basis | `QuantizeConfig(rotation="hadamard")` or `rotation="random"` |
| Weight-block smoothing | Weight-only quantization or a supported fallback/packing path | Weight blocks used to fit quantization parameters; some methods also return a compensating scale | `SmootherConfig(smooth=SmoothMAD(...))`, or `Fallback(smooth=...)` |
| Activation-aware SmoothQuant action | Before weight quantization, via the protocol | Balances activation/weight channels with a verified norm-to-consumer fold | `smoothquant(alpha=0.5)` inside a protocol rule |
| Group Aware Reordering (GAR) | GPTQ Hessian-based weight solve | Internal processing order of input columns and groups | `GPTQConfig(act_group_aware=True)` |
| FOEM | GPTQ-style weight solve | Error-feedback update, optionally with GPTAQ native-input correction | `GPTQConfig(foem=FOEMConfig(...))` |
| Floating activation policies | Calibration/replay and supported inference | Activation encoding and scale policy; weights remain GPTQ INT4 | `activation="w4afp8"` or `activation={"mode": "w4a_nvfp4", ...}` |
| Producer activation calibration | After loading an NVFP4 stream | Persistent FP32 producer global scales, not weights | `model.calibrate_activations(samples)` |
| Norm-only distillation | After quantization and reload | Selected normalization gains and biases, not packed quantized tensors | `model.requantize(CalibrationConfig(dataset=calibration), norm=NormConfig(...))` |

**Terminology:** the `Smooth*` classes in this page implement weight-block clipping, normalization, or quantization-range fitting. They are not a calibration-driven SmoothQuant implementation that transfers per-channel activation magnitude into adjacent weights. There is no SmoothQuant `alpha` in `SmootherConfig`. A **separate protocol action** does implement activation-aware SmoothQuant; see [the practical distinction below](#-looking-for-activation-aware-smoothquant). FOEM's `alpha` has a different meaning: the strength of the GPTAQ correction.

API and device guidance was checked against public [source revision 97f8330cc](https://github.com/ModelCloud/GPTQModel/tree/97f8330cc17aae04bcd9ed25c4794eb81bb42436), including `gptqmodel/quantization/` and its callers. Backend and hardware restrictions apply independently of whether a configuration object can be constructed. In particular, portable mathematical helpers do not imply that the complete rotation or W4A inference lifecycle is portable to every accelerator.

### 🧭 Pick the smallest useful intervention

| Choose this when… | Consider another path when… |
| --- | --- |
| **Rotation:** you have a supported Llama/Qwen2 graph and a runtime that honors the online transform. | You need an unchanged activation basis or an external engine that ignores rotation metadata. |
| **Weight smoothing:** a supported weight-only/fallback path needs a different range fit. | You want activation-channel balancing: use the separate SmoothQuant action, not `SmoothMAD`. |
| **Norm tuning:** a saved/reloaded student has eligible norms, and you can run an unquantized teacher plus student autograd. | You cannot afford the teacher/logits or your loaded kernel cannot propagate gradients. |
| **GAR / FOEM / W4A:** you are investigating solve ordering, feedback, or activation representation specifically. | You only want a smaller checkpoint: these are not interchangeable dtypes or universally composable switches. |

**Before you start:** keep a baseline checkpoint, prepare representative calibration and a separate held-out set, check model/shape/backend gates, and change one knob at a time. Support declarations do not replace numerical qualification on your NVIDIA CUDA or AMD ROCm architecture.

**Read in three passes:** [practical recipes](#-use-it-practical-recipes) → [intuition and objectives](#-go-deeper-intuition-and-reference) → the linked configuration, implementation, and troubleshooting sections.


<!-- workflow:start -->
## Workflow at a glance

![Choose where to intervene in quantization. Basis changes, weight-range fitting and norm training are independent options.](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/rotation-smoothing-and-norm-tuning.svg)

**Reading the diagram:** These lanes are independent choices, not a mandatory stack. Shared model rotation is not supported for QQQ/EXL3 checkpoints. Smoothing is not activation-based SmoothQuant.

<details>
<summary>Text version of the workflow</summary>

- **Rotation before GPTQ:** Check rotation support → Fuse norms and rotate → Quantize and replay → Reload with rotation.
- **Optional weight smoothing:** Choose a supported path → Apply the weight policy → Quantize weight blocks.
- **Post-load norm tuning:** Reload the saved student → Select tagged norms → Distill teacher logits → Save norm replacements.

</details>

[Open full-size SVG](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/rotation-smoothing-and-norm-tuning.svg)
<!-- workflow:end -->

## 🚀 Use it: practical recipes

### Rotations

#### Configuration and supported runtime paths

The shared configuration field is:

```python
rotation: Optional[str] = field(default=None, metadata={"choices": ["hadamard", "random"]})
```

| Value | Meaning |
| --- | --- |
| `None` | Do not rotate the model. |
| `"hadamard"` | Build a randomized signed Hadamard orthogonal matrix. This is randomized, not simply a fixed unsigned Walsh matrix. |
| `"random"` | Draw an FP64 Gaussian matrix, use QR factorization, and adjust signs using the diagonal of `R`. |

`BaseQModel.quantize()` admits model-wide rotation only for the explicitly opted-in `model_type` values **`llama` and `qwen2`**. `rotation_supported()` reads `supports_rotation` from the exact definition class's own `__dict__`; the declaration must be a `frozenset` containing the source model's type. Neither a Llama-like layout nor inheriting `LlamaQModel` grants support. Other types, including `gemma`, `gemma2`, `gemma3`, `qwen3`, `mistral`, `cohere`, and `stablelm`, raise `ValueError` before any rotation/norm-fusion weight mutation. This is a model-wide rotation restriction, not a removal of ordinary quantization support or a restriction on Paro's internal rotations. See [rotation model support and opt-in](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/docs/rotation-model-support.md).

`get_orthogonal_matrix()` rejects an unknown mode. The loader also checks that a saved rotation value is `"hadamard"` or `"random"`.

Model-wide `rotation` requires a checkpoint layout resolving to `FORMAT.GPTQ` or `FORMAT.GPTQ_V2`. Other layouts, including AWQ, QQQ and EXL3, raise `ValueError` at config construction; `quantize()` rechecks the layout and backend before changing any weight, covering configs mutated after construction. Paro's learned local rotations and MACaQ's own pre-mode remain separate method controls.

For a calibrated rotation run, `quantize()` prepares and checks `CalibrationConfig.dataset` and any supplied `adapter_dataset` before untying embeddings, fusing norms, or rotating weights. Missing required data, an empty dataset, or no samples surviving `min_length` fails before rotation, so you can correct the data and retry without double-rotating. The run reuses the prepared batches; weight-only runs still require no calibration data.

| Constraint | Implemented behavior |
| --- | --- |
| Quantization backend | `GPTQ_TORCH`, `GPTQ_TRITON`, `GPTQ_W4AFP8`, or `GPTQ_W4A_NVFP4`; `AUTO` is resolved to `GPTQ_TORCH` in the rotation branch. Other backends raise `NotImplementedError`. |
| Saved checkpoint | Construction, quantization and loading require `FORMAT.GPTQ` or `FORMAT.GPTQ_V2`, with a supported rotation backend for execution. Leave model-wide `rotation` unset for other layouts. |
| Tied embeddings | If `model.config.tie_word_embeddings` is true, it is set to `False` and the LM-head weight is cloned before rotation. Already untied models do not take this cloning branch. |
| Disk offload | A truthy `rotation` disables `offload_to_disk` during config initialization, with a warning; rotation needs materialized weights. |
| FP64 work | Basis rotations use FP64 intermediates and cast back to the original weight dtype; several rotated tensors are placed on CPU. |
| CPU / MPS | Exact Hadamard fusion stays on each weight's device; non-CUDA tensors use the portable butterfly. The caller routes the MPS FP64 rotation stage through CPU. This helper-level behavior is not qualification of every end-to-end backend. |
| NVIDIA CUDA / AMD ROCm | Live CUDA-namespace tensors select the accelerator transform; AMD's namespace is HIP-backed. Check the actual transform extension, kernel, and architecture independently. Neither Triton availability nor config construction is universal vendor support. |

Example for a supported source model, with a representative `calibration` dataset prepared by the caller. Short strings are suitable only for an API demo, not an accuracy recipe:

```python
from gptqmodel import BACKEND, CalibrationConfig, GPTQConfig, GPTQModel

config = GPTQConfig(bits=4, group_size=128, rotation="hadamard")
model = GPTQModel.load("path/to/unquantized-llama", quantize_config=config)
model.quantize(CalibrationConfig(dataset=calibration), backend=BACKEND.GPTQ_TORCH)
model.save("llama-int4-rotated")

# Use a runtime that applies the saved rotation policy.
reloaded = GPTQModel.load("llama-int4-rotated", backend=BACKEND.GPTQ_TORCH)
```

Do not add the same Hadamard transform externally to a runtime that already applies it. Conversely, exporting rotated weights to a runtime that ignores rotation metadata can produce incorrect inference.

### OSTQuant before GPTQ

OSTQuant learns rotations and channel scalings from calibration data, folds them into the source model, and then runs the GPTQ weight solve. Keep `desc_act=False` so the solve uses the static grid OSTQuant trained against. The W4A16 recipe keeps the activation and KV cache unquantized. It saves ordinary GPTQ-packed tensors and records the OSTQuant run settings in `meta.ost`.

Use a plain Llama or Qwen2 decoder (`model_type="llama"` or `"qwen2"`). OSTQuant checks that the model is fully materialized on one device before transform training. If you loaded a lazy shell, reload with `offload_to_disk=False` in `OstQuantConfig` before calling `quantize()`. Supply representative text samples as you would for GPTQ. This example uses symmetric INT4 weights and the default per-channel grid (`group_size=-1`), the paper's W4A16 setting. [Preflight checks](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/quantization/ost/apply.py)

Before training, OSTQuant clones the LM-head weight if it shares storage at the same offset as the input embedding. This also covers distinct parameters that share data even when `tie_word_embeddings=False`. After successful fusion, GPTQ and checkpoint saving use the independent weights. If fusion rolls back, OSTQuant restores the original head weight and tying setting.

OSTQuant resolves the attention and MLP projections by role. It uses `self_attn.{q,k,v,out}` and `mlp.{gate,up,down}` on the bundled Llama decoder and also accepts legacy `*_proj` attributes. [OSTQuant layer setup](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/quantization/ost/state.py)

```python
import torch
from gptqmodel import CalibrationConfig, GPTQModel, OstQuantConfig

config = OstQuantConfig(
    bits=4,
    sym=True,
    device="cuda:0",
    offload_to_disk=False,
)
model = GPTQModel.load(
    "Qwen/Qwen2.5-0.5B-Instruct",
    quantize_config=config,
    dtype=torch.bfloat16,
)
model.quantize(CalibrationConfig(dataset=calibration_texts))
model.save("./qwen-ostquant")
reloaded = GPTQModel.load("./qwen-ostquant")
```

`calibration_texts` is your representative calibration corpus. See the [OstQuantConfig fields and restrictions](QuantizeConfig-Reference#ostquantconfig) and the [transformation and distillation stages](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/docs/ostquant.md).

OSTQuant regroups prepared calibration rows into optimizer batches of `ost_batch_size` rows (default `8`). It runs forward and backward on chunks of up to `ost_micro_batch_size` rows (default `1`). Each chunk contributes gradients in proportion to its share of valid tokens. OSTQuant accumulates the weighted loss in FP32 on the training device and reads it back once per optimizer step. With sizes `8` and `3`, OSTQuant runs chunks of 3, 3, and 2 rows before one optimizer step. Lower the micro-batch size to reduce peak activation memory. The trainer skips empty or fully masked rows, cycles a small usable corpus, and raises if it finds no usable tokens. [Gradient accumulation and micro-batches](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/docs/ostquant.md#gradient-accumulation-and-micro-batches)

For partially masked batches, the top-k KL loss selects student logits by position so backward need not retain a filtered copy of the full vocabulary. If the mask excludes every position, the loss returns a differentiable zero without reading the excluded values. [OSTQuant training](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/quantization/ost/train.py)

With `ost_teacher_cache="auto"` (the default), OSTQuant reuses the frozen teacher's top-k logits and indices for repeated calibration rows. Caching requires `ost_micro_batch_size=1` and fixed RoPE. Larger micro-batches, dynamic RoPE, and LongRoPE run the teacher on every draw. The student runs forward and backward for every draw.

`ost_teacher_cache_max_mb` defaults to `2048` MiB. In `"auto"` mode, the cache uses host memory and is disabled if either the initial size estimate or a new entry would exceed the budget. Set `ost_teacher_cache="cpu"` or `"device"` to select the placement explicitly. The budget triggers an estimate warning for these two modes. Use `"none"` to disable caching. After quantization, inspect `model.ostquant_stats` for the effective `teacher_cache` mode and counts such as `teacher_cache_hits` and `teacher_forwards`. [Teacher top-k cache implementation guide](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/docs/ostquant.md#teacher-top-k-cache)

To enable the MSE shrink search, add `mse=2.4` to `OstQuantConfig`. OSTQuant's training fake quantizer and the final GPTQ solve use the same search to select a grid for each weight group. The default `mse=0` uses the plain GPTQ grid in both stages. Use `mse={"norm": 2.4, "grid_budget": "64M"}` to tune the search workspace in both stages. [MSE shrink grid](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/docs/ostquant.md#mse-shrink-grid)

Training builds effective weights one decoder layer at a time and recomputes them during backward. Fusion stores rollback copies in CPU memory and releases them after a successful check. By default, the fused model stays on the compute device for the GPTQ pass. Input capture moves the base modules and first decoder layer to CPU, and the loop moves each completed layer to CPU as it advances. [Training and fusion memory](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/docs/ostquant.md#after-ostquant-before-gptq)

If the fused model leaves too little device memory for GPTQ, add `ost_stage_fused_checkpoint=True` to `OstQuantConfig`. After fusion and the logit check, OSTQuant writes a temporary safetensors copy and reopens it as a meta shell. GPTQ can then load decoder layers on demand. Budget disk space for the fused model and device memory for the whole source model during training and fusion. If staging fails, OSTQuant warns and continues with the fused model in memory. It removes the temporary checkpoint once the loop has materialized all parameters and buffers, and retains it for recovery if any are still on meta. [Staged checkpoint implementation](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/quantization/ost/stage.py)

Before the GPTQ solve, OSTQuant compares the unquantized logits before and after fusion using up to `ost_micro_batch_size` rows from the first prepared batch with usable rows. The default relative error limit is `0.01` for FP16 and FP32 weight storage. For BF16 storage, OSTQuant multiplies `ost_neutrality_tol` by eight, giving a default limit of `0.08`. Fusion computes in FP32 and casts the result back to the storage dtype. That final cast accounts for most of the measured BF16 logit difference. OSTQuant rolls back the fusion, restores the original placement, and raises if the logits are non-finite or the relative error exceeds the effective limit. [Post-fusion check](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/quantization/ost/apply.py#L210-L235)

In the repository's 4-bit per-channel WikiText-2 runs, GPTQ and OSTQuant used the same calibration rows with `desc_act=False`. These runs predate the micro-batch accumulation change. Test perplexity fell from 17.941 to 16.617 on Qwen2.5-0.5B-Instruct and from 18.963 to 15.907 on Llama-3.2-1B-Instruct. With `group_size=128`, perplexity improved slightly on Qwen and rose slightly on Llama. The repository also reports a ROCm run and nine-task zero-shot scores. [Measured results and setup](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/docs/ostquant.md#measured-results)

### Weight smoothing

#### Public configuration surface

Import smoother descriptors from `gptqmodel.quantization`:

```python
from gptqmodel import RTNConfig
from gptqmodel.quantization import SmoothMAD, SmootherConfig

config = RTNConfig(
    bits=4,
    group_size=128,
    smoother=SmootherConfig(smooth=SmoothMAD(k=2.75)),
)
```

With this `RTNConfig`, use the ordinary weight-only lifecycle:

```python
from gptqmodel import GPTQModel

model = GPTQModel.load("path/to/unquantized-model", quantize_config=config)
model.quantize()
model.save("model-rtn-smoothed")
```

This call uses weights rather than calibration activations. It does **not** make `SmoothMAD` active in every ordinary Hessian-based GPTQ solve. Compare against `RTNConfig(..., smoother=None)` and evaluate the saved checkpoint. For low-sample GPTQ/QQQ, see the separate [fallback smoother](#where-smoothing-actually-runs).


### 🧭 Looking for activation-aware SmoothQuant?

Use the **protocol action**, not `SmootherConfig`, when you want calibration-driven per-channel balancing. The public helper `smoothquant(alpha=0.5)` describes an action inside a rule; constructing it alone does not transform a model.

For row-vector activations `X`, weight `W`, and diagonal positive channel scale `D`, the intended identity is

```math
(XD^{-1})(WD)^T=XW^T.
```

The action estimates channel scales from activation/weight maxima, folds the inverse into the preceding norm, and scales **all** its linear consumers. Unlike weight clipping, this is a graph reparameterization intended to preserve the dense function up to finite-precision drift.

The action supports verified norm-to-linear folds and requires deterministic eval-mode calibration through the model root. Numerical verification rolls back folds whose output drift exceeds the limits below. [Protocol-action example and limitations](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/docs/protocol-actions.md#example)


SmoothQuant capture uses each calibration pass's own 2-D `attention_mask`, including a mask supplied as the model's second positional argument. A pass without a usable mask clears the prior mask instead of reusing another batch's padding. Channel maxima therefore reflect the valid tokens of each pass. See the [capture implementation](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/quantization/protocol.py).

Capture runs under `torch.no_grad()` and keeps a detached reference output for the fold check. Verification compares output rows in chunks, avoiding a full-size FP64 copy of the logits. The initial maximum absolute difference limit is `1e-3 + 8 * eps * max(abs(reference))`, where `eps` is the machine epsilon of the fold dtype. FP32 folds and the pre-fold replay determinism check use that limit.

Above the initial limit, an FP16 fold can pass when the maximum absolute difference is at most 8% of the reference's maximum absolute value, the RMS difference is at most 1.5% of the reference RMS, and at least 90% of rows keep the same argmax. BF16 uses 25% maximum difference, 5% RMS difference, and the same 90% argmax threshold. BF16 also checks for drift concentrated in a few logits. The sum of row-wise peak absolute differences divided by the sum of row-wise RMS differences must be at most 8, and the peak-to-RMS ratio in every row that changed must be at most 16. A failed fold check rolls back the fold. [Fold verification](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/quantization/protocol.py)

### Post-quantization norm tuning

#### Public workflow

Norm tuning performs norm-only knowledge distillation, related to [Norm Tweaking](https://arxiv.org/abs/2309.02784). It requires an already quantized student, calibration data, and an unquantized causal-language-model teacher. The teacher must have compatible token IDs and output-vocabulary semantics: the implementation directly compares logits from the same input IDs and has no vocabulary remapping stage.

```python
from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, NormConfig, NormType

# Save fresh quantize() results and reload before entering this workflow.
model = GPTQModel.load("path/to/saved-quantized-model", backend=BACKEND.TORCH)

selected = model.norm_module_names(
    types=(NormType.RMSNORM, NormType.LAYERNORM),
    skip=("q_norm", "k_norm"),
)

result = model.requantize(
    calibration=CalibrationConfig(dataset=calibration),
    norm=NormConfig(
        teacher="path/to/unquantized-teacher",
        types=(NormType.RMSNORM, NormType.LAYERNORM),
        steps=400,
        lr=1e-3,
        reg=1e-3,
        seed=0,
        skip=("q_norm", "k_norm"),
    ),
)
stats = result["norm"]
model.save("norm-tuned-model")
```

Pass `NormConfig` to the keyword-only `norm=` parameter of `requantize()`. A teacher path or model ID loads on CPU in the student's dtype through the bundled model loader when available, or through `AutoModelForCausalLM`. GPT-QModel moves the teacher to the student's input-embedding device for tuning and releases it afterwards. Pass a loaded `torch.nn.Module` to control the teacher's placement and ownership.

If the loaded model's pre-output-head norm is disk-offloaded, `requantize()` restores it from the offload bundle before tuning. [Requantization implementation](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/models/base.py)

### FOEM and GPTAQ correction

For structurally marked routed MoE experts, native and quantized passes need not route the same tokens, so call order cannot pair their activations. GPTAQ sets the expert delta to zero (`dXXT=0`, plain GPTQ behavior); FOEM similarly disables its alpha/GPTAQ delta while retaining beta feedback. Dense modules still require matching native inputs, shapes, and complete consumption. Both solvers use the configured data-independent fallback for zero samples, a missing Hessian, or a positive sample count below `Fallback.threshold`. See [GPTQ fallback behavior](GPTQ#insufficient-calibration-fallback) and the [MoE solver contract](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/docs/quantizer-moe.md).

#### Configuration

`FOEMConfig` lives in `config.py` and is exported from `gptqmodel`:

| Field | Default | Meaning/validation |
| --- | --- | --- |
| `alpha` | `0` | Numeric GPTAQ correction coefficient. `0` disables native-input correction inside FOEM. |
| `beta` | `0.2` | Numeric FOEM feedback coefficient. |
| `device` | `"auto"` | Device selection for native activation capture when that capture is needed; accepts a nonempty string or `torch.device`. It is not an independent inference-backend selector. |

The dataclass checks numeric types for `alpha`/`beta`; it does not enforce finiteness or a `[0, 1]` range. The optional MLX implementation applies stricter `beta` validation. Use nonnegative, finite coefficients; the lifecycle schedules native capture when `alpha > 0`, while `FOEM.__init__()` treats any nonzero `alpha` as needing native inputs. Negative `alpha` is therefore not a supported tuning recipe just because construction accepts it.

```python
from gptqmodel import CalibrationConfig, FOEMConfig, GPTQConfig, GPTQModel

config = GPTQConfig(
    bits=4,
    group_size=128,
    desc_act=False,
    act_group_aware=False,
    foem=FOEMConfig(alpha=0, beta=0.2, device="auto"),
)
model = GPTQModel.load("path/to/unquantized-model", quantize_config=config)
model.quantize(CalibrationConfig(dataset=calibration))
model.save("int4-foem")
```

| Coefficients | Intended relation stated in `FOEMConfig` |
| --- | --- |
| `alpha=0`, `beta=0` | GPTQ-equivalent feedback rule. |
| `alpha>0`, `beta=0` | GPTAQ correction; the config documentation recommends `alpha=0.25`. |
| `alpha=0`, `beta>0` | FOEM-only feedback; the config documentation suggests exploring `beta` in `[0.1, 0.25]`. |
| `alpha>0`, `beta>0` | Combined correction; the documented example is `alpha=0.25`, `beta=0.2`, without a guarantee of beating FOEM alone. |

These are algorithmic relationships, not a claim of bitwise identity between every separate solver implementation. In `GPTQProcessor`, an existing `gptaq` config takes precedence over `foem`. To combine FOEM with GPTAQ, set `FOEMConfig.alpha`; do not simultaneously set `gptaq` and expect both processor classes to run. Dynamic per-module `foem` values accept `FOEMConfig` or dictionaries.

`GPTQConfig` serializes GPTAQ and FOEM independently, including FOEM-only settings, and factory/reader reload restores these fields from `meta` unless explicitly supplied at top level. There is no need to enable GPTAQ merely to preserve FOEM coefficients; doing so would change processor selection. Config JSON is still not a complete experiment recipe: for example, GPTQ's serialized MSE metadata retains its norm, not its workspace budgets. The saved quantized weights do not need FOEM's solver to run inference.

The FOEM/native-capture path is rejected by the weight-only lifecycle and by EXL3 quantization. Positive `alpha` requires native reference activations and an additional `NativeProcessor`; plan for the extra activation storage rather than treating it as a free coefficient change.

### Floating activation policies and calibration

#### Configuration and requirements

`activation` defaults to `None`. With a W4A policy, GPTQ weights remain native INT4 in INT32-packed storage. The policy controls activation operands and encoded transport between selected operators.

| Mode | Encoding | Scale representation |
| --- | --- | --- |
| `"w4afp8"` | E4M3 activation codes | Dynamic FP32 scale per token/row. |
| `"w4a_nvfp4"` | E2M1 activation codes | E4M3 local scale per 16 values, plus an FP32 global scale. |

`ActivationConfig` defaults are `mode="w4afp8"`, `recipe=None`, `attention=None`, `mlp=None`, and `global_scales=None`. For NVFP4, a missing recipe resolves to `"least_squares"`. An omitted attention override inherits the stream policy; the distinct `ActivationAttentionConfig` class defaults its own `mode` to `"w4afp8"` when explicitly constructed. Do not confuse the two defaults.

```python
from gptqmodel import GPTQConfig

config = GPTQConfig(
    bits=4,
    group_size=128,
    sym=True,
    desc_act=False,
    activation={
        "mode": "w4a_nvfp4",
        "recipe": "least_squares",
        "attention": {"mode": "w4afp8"},
        "mlp": {"mode": "w4afp8", "layers": [0, 1]},
    },
)
```

The example keeps attention and the first two MLP layers on FP8 while other MLP layers use the stream's NVFP4 policy. MLP overrides only promote to `"w4afp8"`; indices must be a nonempty list/tuple of unique nonnegative integers and are sorted. Attention can use FP8 without a recipe, or NVFP4 with a resolved recipe. Attention/MLP refinements are restricted to an NVFP4 base stream.

Config validation requires `METHOD.GPTQ`, GPTQ/GPTQ_V2 format, `bits=4`, `group_size=128`, `sym=True`, `desc_act=False`, INT32 packing, and `lm_head=False`. Dynamic weight-layout overrides for `bits`, `sym`, `group_size`, or `desc_act` are rejected in this mode.

The concrete `W4ANVFP4Linear` backend supports Linux CUDA FP16/BF16, group size 128, input width divisible by 128 and output width divisible by 32, no automatic padding, adapters, or training. This release's implementation targets GB10/SM 12.1 (`MIN_COMPUTE_CAPABILITY=(12, 1)`) and requires Triton packing, Torch's `float4_e2m1fn_x2`, and `torch.nn.functional.scaled_mm`, `ScalingType`, and `SwizzleType`. Do not substitute the generic FP4 dtype capability map for these stricter kernel requirements. The loaded encoded producer stream is Llama-specific. See [FP8 and NVFP4](FP8-and-NVFP4) and [Kernel Backends Reference](Kernel-Backends-Reference) for the broader backend surface; these paths are not an MLX/ROCm activation-stream implementation.

## 🧠 Go deeper: intuition and reference

### 🔎 Intuition and objectives

#### Orthogonal rotation: change coordinates, not the dense function

For one input-basis change, let `X ∈ R[tokens, in]`, `W ∈ R[out, in]`, and `Q ∈ R[in, in]` satisfy `QᵀQ = QQᵀ = I`. Then

```math
X'=XQ,\qquad W'=WQ,\qquad X'(W')^T=XW^T.
```

Quantization is not invariant to this change of coordinates: spreading concentrated magnitudes can make a fixed low-bit grid less damaging. The full model must propagate matching transformations across projections and residual paths; the online MLP Hadamard below handles the intervening nonlinearity. This identity alone does not authorize rotating arbitrary modules. The implementation credits [QuaRot's rotation utilities](https://github.com/spcl/QuaRot/blob/main/fake_quant/rotation_utils.py).

#### Weight smoothing: deliberately trade range for resolution

For a clipped weight `w'`, a typical affine reconstruction with bit width `b`, positive scale `s`, and integer zero point `z` is

```math
\widehat w=s\left[
 \operatorname{clip}\left(\operatorname{round}(w'/s)+z,0,2^b-1\right)-z
\right].
```

A narrower fitted range gives finer steps but can damage outliers. `SmoothMAD` and percentile methods choose a clipping policy; `SmoothMSE` searches reconstruction error. They are not lossless transforms and not identical optimizers. `SmoothRowCol` additionally returns a compensating scale which the consuming quantizer must restore.

#### Norm tuning: keep packed weights fixed

Let `θ` denote only selected norm parameters, `p_T(t)` and `p_S(t;θ)` the teacher/student vocabulary distributions at position `t`, and `m_t` its attention mask. The objective is

```math
\mathcal L(\theta)=
\frac{\sum_t m_t\,D_{\mathrm{KL}}(p_T(t)\Vert p_S(t;\theta))}
     {\max(1,\sum_t m_t)}
+\lambda\sum_j
 \frac{\operatorname{mean}[(\theta_j-\theta_j^0)^2]}{a_j^2}.
```

Here `θ⁰` is the loaded checkpoint's norm state, `λ = NormConfig.reg`, and `a_j` is the initial effective-gain scale (shared with its bias), floored at `1e-6`. The teacher supplies distributions, not labels; the packed quantized tensors stay unchanged. This is a local recipe for distillation, not a guarantee that held-out accuracy improves. [The tuner](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/quantization/norm_tuning.py) defines the exact masking, gain detection, and update behavior.


### Concepts and lifecycle

#### Choose the right intervention

1. **Change the basis before quantization:** use rotation for a supported Llama/Qwen2 model and a rotation-aware runtime. Normalization gains are folded into weights; MLP down-projection inputs need an online Hadamard transform afterwards.
2. **Adjust weight ranges without activations:** use an explicit weight-only config such as `RTNConfig`, with an optional smoother. Smoothing is opt-in. For sparse calibration coverage, configure the separate GPTQ/QQQ fallback smoother.
3. **Improve the Hessian solve:** GAR changes the processing order while preserving group membership. FOEM changes error propagation. FOEM has its own solver; do not assume it inherits every ordinary GPTQ behavior merely because it subclasses `GPTQ`.
4. **Fit activation representation:** W4A policies and producer calibration control activation rounding and transport. They do not turn an INT4 checkpoint into an FP4-weight checkpoint.
5. **Refine a finished checkpoint:** norm tuning trains only explicitly eligible normalization parameters against an unquantized teacher. Save and reload freshly quantized models before tuning.

These options need evaluation on the intended model, calibration corpus, and serving backend. The source does not promise that enabling more techniques always improves accuracy. Keep calibration and held-out evaluation data separate; producer calibration explicitly places responsibility for that separation on the caller.

### 🔬 Rotation internals

Rotation preflight first calls `validate_rotation_model_support()`, then validates both `hidden_size` and `intermediate_size` against the exact Hadamard factors before untying/fusing/rotating any weights. An unsupported model type or width raises `ValueError` without leaving a partially rotated model; the model-support error names the definition class, actual `model_type`, and supported types. This applies to both public rotation choices; selecting random rotation bypasses neither the opt-in gate nor the later exact-Hadamard width requirement.

Hadamard backend selection follows the **current tensor's device on every call**, not whether a CUDA extension was importable at process startup. CPU/MPS/XPU tensors go directly to the portable butterfly without probing optional accelerator libraries; accelerator tensors use the accelerator path. Exact weight fusion keeps the weight on its existing device instead of unconditionally moving it to CUDA. This fixes CPU rotation on CUDA-equipped hosts and the MPS lifecycle's CPU rotation stage without qualifying new end-to-end device support. See [Hadamard device dispatch](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/docs/rotation-device-dispatch.md).

The mixed-width Hadamard transform also accepts noncontiguous activation batches, including a transposed batch. It preserves the input dtype through the transform. [Mixed-width Hadamard implementation](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/quantization/rotation/hadamard_utils.py)

#### Weight transformations

Both `rotation="random"` and `rotation="hadamard"` use a private Torch generator seeded with `0` for the model-wide basis. Random mode draws the input matrix for QR. Hadamard mode draws the signs for the fixed basis. On the same device, those draws are reproducible regardless of the process-wide Torch RNG state. [Basis generation](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/quantization/rotation/rotation.py)

The core signature is copied from `rotation/rotation.py`:

```python
@torch.inference_mode()
def rotate_model(model: PreTrainedModel, rotate_mode: str, device: torch.device, lm_head_name: str,
                 layers_node: str, Q=None, plan: ModulePlan = None, embedding_name: str = None,
                 seed: int = ROTATION_SEED):
                     ...
```

The internal helper returns `(model, Q)`. Pass `seed=` to change the draw when generating a basis, or pass `Q` to supply the basis directly. Public quantization uses the fixed default seed.

Before this call, `fuse_layer_norms()` multiplies norm gains into adjacent input projections and resets the norm weights to ones. Where a norm has bias, `fuse_ln_linear()` also folds the bias into the adjacent linear's bias. The wrapper passes `model.module_plan()` to both norm fusion and rotation, plus its declared input-embedding path to rotation. Role lookup replaces hard-coded projection names; this still does not support arbitrary normalization graphs.

The plan must identify exactly two decoder-root `:norm` entries in input/post-attention order, one direct attention parent carrying a `q` role, and one direct MLP parent carrying a `gate` role. Each required projection role must resolve to exactly one declared child under its parent. Missing or ambiguous roles raise `ValueError`. Definitions can use explicit `:q`, `:k`, `:v`, `:o`, `:gate`, `:up`, and `:down` tags. Low-level calls without a plan use a fallback tree with legacy Llama projection names such as `q_proj`. Pass the compiled plan for the bundled decoder's current module paths.

For a linear weight stored as `(out_features, in_features)`, the rotation sequence is shown below with Llama path examples. Other names must resolve to the corresponding declared roles:

| Module | Main transform |
| --- | --- |
| `model.token_embedding` | Right-multiply embedding weights by `Q`. |
| LM head | Right-multiply by `Q`. |
| `self_attn.q`, `k`, `v` | Right-multiply by `Q`. |
| `self_attn.out` | Left-multiply by `Q.T`. Transform output bias by `Q.T` if present. |
| `mlp.up`, `gate` | Right-multiply by `Q`. |
| `mlp.down` | Left-multiply by `Q.T`, then apply an exact input-side Hadamard. Transform output bias by `Q.T` if present. |
| `v` output and `out` input | Matching per-head Hadamard transforms use a positive `config.head_dim` when declared, otherwise an exact `hidden_size // num_attention_heads`. The resolved width must be a power of two. Incompatible widths are rejected before weights change. |

The per-head value/output transforms cancel through the attention path. The MLP has an elementwise `SiLU * up` activation between projections, so its down projection instead needs the matching transform on the live activation. `rotate_mlp_output()` sets `online_full_had=True`, `online_partial_had=False`, `had_dim=-1`, `had_K`, and `K` on that projection. Calibration/replay and packed inference must agree about this transform.

The wrapper passes its module plan and decoder prefixes to `_setup_rotation_online_had()` after quantization and on quantized reload. That helper finds `BaseQuantLinear` modules whose decoder-relative declared role includes `down`, reconstructs `had_K`/`K` from `in_features`, and enables the full online transform. It warns when no such quantized module is found. Only low-level calls without a plan retain the legacy `mlp.down_proj` suffix fallback. The rotation mode is persisted; those Hadamard matrices are recomputed, not separately required as checkpoint tensors.

#### Hadamard dimensions and implementation selection

Offline norm folding checks that all folded weights fit their storage dtypes before untying the output head or writing weights. Quantization releases the model-wide FP64 rotation matrix before calibration. On packed checkpoint load, the online Hadamard factor is installed at the packed layer's execution device and in the model's activation dtype. [Norm fold checks](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/docs/rotation-device-dispatch.md#checking-the-norm-folds-before-writing-weights) · [Rotation matrix lifetime](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/docs/rotation-device-dispatch.md#releasing-the-model-wide-rotation-matrix)

During calibration, the small Hadamard factor for a mixed-width projection moves with the projection as a nonpersistent buffer, including when the projection is restored after offload. [Replay factor placement](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/docs/rotation-device-dispatch.md#placement-of-the-replay-factor)

For mixed-width transforms, intermediate overflow can leave non-finite outputs even when the final coefficients would fit. CUDA and the Torch fallback recompute those coefficients from the original activations and the full transform in FP64, then round them to the activation dtype. [Mixed-width cancellation](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/docs/rotation-device-dispatch.md#mixed-width-cancellation)

`rotation/hadamard_utils.py` contains both mathematical helpers and fixed small Hadamard matrices. `get_hadK(n, transpose=False)` selects, in order, factors `172`, `156`, `140`, `108`, `60`, `52`, `36`, `28`, `40`, `20`, and `12` when divisible; it asserts that the quotient is a power of two. Otherwise, `n` itself must be a power of two and `K=1`. Because this is ordered branching with assertions, do not treat it as a search over every possible factorization of an arbitrary width.

| Helper | Contract |
| --- | --- |
| `matmul_hadU(X, transpose=False)` | Portable normalized Hadamard multiplication over the last dimension, including the selected small `K` matrix. |
| `matmul_hadUt(X)` | Calls the transposed version. |
| `random_hadamard_matrix(size, device)` | Applies a normalized Hadamard to a random diagonal of FP64 signs and transfers the result to `device`. |
| `matmul_hadU_cuda(X, hadK, K)` | Uses the selected fast/fallback Walsh transform plus the small matrix when `K > 1`; the name does not mean every selected implementation is CUDA-only. |
| `apply_online_hadamard(x, online_full_had, online_partial_had, had_K, K, had_dim=-1)` | Returns `x` when both flags are false, or when `had_K` is absent and `K != 1`; otherwise applies a full last-axis transform or reshaped partial transform. |
| `apply_exact_had_to_linear(module, had_dim=-1, output=False)` | Rotates an `nn.Linear` weight and transforms the bias only for output-side transforms. An input-side transform preserves the bias. Explicit `had_dim` must be a power of two; performs work in FP32 on the weight's existing device and restores dtype. |

Backend selection in `import_fast_hadamard_transform()` is lazy and cached:

This selects an available **accelerator** implementation. Every transform call still dispatches through `_transform_for(x)` using the live tensor's device: non-CUDA tensors always use the portable Torch butterfly, even on a host with a working CUDA extension. The following priority does not force CPU/MPS tensors into an accelerator kernel.

1. Installed `fast_hadamard_transform` Python package.
2. GPT-QModel's vendored JIT Hadamard extension, when available.
3. TorchAO's Triton Hadamard helper, when importable.
4. Portable Torch butterfly implementation, with a warning.

The Torch fallback requires a power-of-two transformed width. For FP16/BF16 input it normally accumulates the butterfly and applies normalization in FP32, then casts once back to the input dtype. This avoids intermediate half-precision overflow when the normalized result is representable, without making an out-of-range final result finite. On CPU, the portable butterfly widens range-risky BF16 and FP32 inputs to FP64 for the transform. The mixed-width CUDA path applies the extra Hadamard factor with autocast disabled and preserves the input dtype. The TorchAO wrapper uses CUDA FP16/BF16 inputs, power-of-two widths up to `256 ** 2`, and at most two normalized tiled passes; other inputs fall back to Torch. `_HadamardAutograd` preserves the chosen forward and supplies a portable FP64 butterfly backward with one final cast when gradients are needed. This matters when an online rotation is used in a gradient-based workflow; the upstream operator need not provide its own autograd formula.

The lower-level vendored API in `gptqmodel/utils/hadamard.py` is:

```python
def hadamard_transform(x: torch.Tensor, scale: Optional[float] = None) -> torch.Tensor:
    ...
```

This direct wrapper is CUDA-only, accepts FP16/BF16/FP32 according to its documented contract, transforms the last dimension, and defaults `scale` to `1.0`. **That default is unnormalized.** The rotation helpers explicitly supply normalization such as `1 / sqrt(n)`.

| Extension control/helper | Meaning |
| --- | --- |
| `hadamard_supported()` | Checks `torch.cuda.is_available()`, not successful compilation. |
| `hadamard_available()` | Checks the extension API's availability after the CUDA guard. |
| `hadamard_runtime_error()` | Returns the CUDA requirement message or the extension's last error. |
| `hadamard_op(op_name="fast_hadamard_transform")` | Resolves an extension operator. |
| `GPTQMODEL_HADAMARD_BUILD_ROOT` | Overrides the JIT build root. |
| `GPTQMODEL_HADAMARD_FORCE_REBUILD` | Forces extension rebuilding. |
| `GPTQMODEL_EXT_VERBOSE` | Extension build verbosity. |

The extension sources are `gptqmodel_ext/hadamard/hadamard.cpp` and `fast_hadamard_transform_cuda.cu`; registered required operations include the ordinary transform and `12N`, `20N`, `28N`, and `40N` variants. A working CUDA toolchain is needed when building the JIT path. An unavailable native extension can select a slower fallback. The exact weight helper no longer forces `.cuda()`; device-dispatch behavior and its regression evidence are documented in the public [rotation dispatch note](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/docs/rotation-device-dispatch.md).

### 🔬 Weight smoothing internals

`SmootherConfig` is a `BasePreProcessorConfig` with class code `"smoother"` and one field, `smooth: Optional[SmoothMethod] = None`. Its `to_dict()` produces `{"code": "smoother", "smooth": ...}`. A bare `SmootherConfig()` is an inactive descriptor, not a default smoothing algorithm.

`PreProcessorConfig` accepts these fields:

| Field | Default | Accepted form and behavior |
| --- | --- | --- |
| `preprocessors` | New empty list | List of typed preprocessor configs, smoother descriptors, dictionaries, or strings; `None` becomes an empty list. |
| `smoother` | `None` | `SmootherConfig`, `SmoothMethod`, dictionary, or method-name string. Preferred direct smoother field. |
| `smooth` | `None` | Backward-compatible alias; normalized to the active `SmoothMethod`. Use `smoother` in new code. |

Normalization prefers an explicit non-`None` `smoother` over `smooth`. If neither supplies one, the first `SmootherConfig` in `preprocessors` is selected. All smoother entries are removed from their original positions, and the selected smoother is appended after non-smoother preprocessors. Duplicate remaining preprocessor codes are rejected. Consequently, the normalized order can differ from the order written in the constructor, and multiple smoother entries do not compose a chain of clipping operations.

Equivalent typed/dictionary forms:

```python
from gptqmodel import RTNConfig
from gptqmodel.quantization import SmoothPercentile, SmootherConfig

typed = RTNConfig(
    smoother=SmootherConfig(smooth=SmoothPercentile(percentile=99.0)),
)
dictionary = RTNConfig(
    preprocessors=[{
        "code": "smoother",
        "smooth": {"type": "percentile", "percentile": 99.0,
                   "group_size_threshold": 128},
    }],
)
shorthand = RTNConfig(smoother="percentile")
```

#### Every smoother and its defaults

All constructors below accept `group_size_threshold`. The default is `0` for `SmoothMSE` and `128` for the other descriptors.

| Class | Canonical serialized `type` | Constructor-specific arguments and defaults | Implemented operation on a `(rows, group_columns)` block |
| --- | --- | --- | --- |
| `SmoothPercentile` | `"percentile"` | `percentile: float = 99.0` | Find a per-row percentile of absolute weights; clip symmetrically to its positive/negative threshold. |
| `SmoothPercentileAsymmetric` | `"percentile_asym"` | `low: float = 0.5`, `high: float = 99.5` | Find separate per-row quantiles of raw signed weights and clamp to those bounds. Parser also accepts `"percentile_asymmetric"`. |
| `SmoothMAD` | `"mad"` | `k: float = 2.75` | Clip around each row's median, with radius `k * median(abs(w - median(w))) * 1.4826`. Keep any original weight that would move by more than half a quantization step. |
| `SmoothMSE` | `"mse"` | `steps: int = 32`, `maxshrink: float = 0.8` | In the dedicated RTN/fallback branch, score both endpoints with saliency-weighted squared error before searching and refining the per-row range. |
| `SmoothOutlier` | `"outlier"` | `pct: float = 1.0` | Per row, clip at the `k`-th smallest absolute weight, where `k = round(width * (1 - pct/100))`, clamped to `[1, width]`. `pct <= 0` is a no-op. |
| `SmoothSoftNorm` | `"softnorm"` | `k: float = 3.0` | Center each row, divide by centered RMS, clamp normalized values to `[-k, k]`, then undo centering/scaling. This clips outliers; it does not persist standardized weights. |
| `SmoothLog` | `"log"` | `percentile: float = 99.0`, `mu: float = 8.0` | Transform magnitudes with `log1p(mu * abs(w)) / log1p(mu)`, compute the percentile, then invert its threshold with `expm1(threshold * log1p(mu)) / mu` and clip symmetrically. `mu` is floored at `eps`. Using `expm1` preserves small thresholds for small `mu`. |
| `SmoothRowCol` | `"rowcol"` | `axis: str = "row"` | Return normalized weights **and** a scale factor that the caller must reapply after quantization. Row mode uses per-row RMS; `"col"` uses the mean of per-column RMS values, yielding a single scalar factor, not one independent factor per column. |

`smoother="mad"`, `smoother={"type": "mad"}`, and `smoother=SmoothMAD()` all default to `k=2.75`. To reproduce the older shorthand behavior, set `k=3.0` explicitly.

The movement limit is half the original row's range divided by the consuming grid's code width. RTN and the GPTQ and QQQ fallbacks pass `2 ** bits - 1`. GGUF and BitsAndBytes use the width of their selected format. The limit keeps large outliers intact when the median-based window would substantially change their weights. See [smoother applicability](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/docs/smoother-applicability.md#smoothmad-must-not-replace-a-super-weight-6174).

Parser details:

- A string is treated as a method name; dictionary `type` takes precedence over `name`.
- `"none"` disables smoothing. A method dictionary requires `type` or `name`.
- The parser strips whitespace and lowercases method names. Unknown names raise `ValueError`, and unknown keys raise `TypeError`.
- String shorthand and dictionaries with a missing or `None` threshold use the descriptor's default. For `"mse"`, all of these forms start at `0`. Set a positive threshold to restrict the search to larger groups.
- Smoother descriptors validate types, finite numbers, and [parameter ranges](QuantizeConfig-Reference#every-smooth-method) at construction, including inside per-module `dynamic` rules. Dictionary inputs are converted to field types before validation. Percentiles use a 0–100 scale, where `99` is the 99th percentile. For `SmoothPercentileAsymmetric`, the lower bound is `0` or at least `0.1`, and the upper bound must be greater than `1` and `low`.
- Quantiles are implemented with `kthvalue` and linear interpolation. Percentiles at or below zero return the minimum; at or above 100 return the maximum.

#### `fallback_smooth.py`: numerical contract

The helper signatures are:

```python
def smooth_block(
    block: torch.Tensor,
    fallback: Fallback,
    *,
    eps: float = 1e-8,
    group_size: Optional[int] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    ...

def mse_optimal_quant(
    block: torch.Tensor,
    qcfg: QuantizeConfig,
    maxq: int,
    *,
    steps: int,
    maxshrink: float,
    eps: float = 1e-8,
    weights: Optional[torch.Tensor] = None,
    value_limit: float | torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ...
```

`smooth_block()` reads `fallback.smooth`. Without a method, it returns `(block, None)`. A supplied negative `group_size` is replaced with the actual block width. If the supplied effective size is below the method's threshold, the function returns the original block. With `group_size=None`, this threshold check is not performed. Callers commonly pass the configured effective group size, which need not equal the width of a short final group.

Most clipping calculations are in FP32 and cast back to `block.dtype`. Row/column normalization follows the incoming block's arithmetic and returns `(block / scale_factor, scale_factor)`. The caller must multiply both reconstructed weights and quantizer scales by that factor. `axis="col"` selects the scalar column-RMS-average behavior; all other axis values take the row branch after lowercasing.

`SmoothRowCol` and `SmoothSoftNorm` handle finite values whose squares or sum of squares overflow even though their RMS fits in the working dtype. When the direct RMS overflows, the calculation divides a finite row or column by its maximum absolute value before squaring, then restores that magnitude after taking the square root. `SmoothSoftNorm` applies this to the centered FP32 row. The resulting RMS still passes through the usual epsilon floor. [RMS smoother implementation](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/quantization/fallback_smooth.py)

`mse_optimal_quant()` returns `(dequantized_block, scale, zero)`. It uses `qcfg.sym`, an integer `maxq`, and FP32 work:

- Symmetric fitting uses the row maximum absolute value, its negative bound, and zero point `(maxq + 1) / 2`.
- Asymmetric fitting extends each row's range to include zero and derives a rounded zero point.
- `maxshrink` is clamped to `[1e-3, 1]`; the range multiplier lies between that value and `1`.
- The requested `steps` is converted to `max(int(log(max(steps, 2)) / log(1.5)) + 1, 3)` ternary-search iterations, followed by three nearby refinement candidates. It is **not** a literal `steps`-point exhaustive grid, despite the descriptor's older grid-search wording.
- Error is squared reconstruction error reduced per row using the supplied saliency weights, or a mean when no weights are supplied. Scale is floored by `eps`. When supplied, `value_limit` bounds the codes scored and returned, as in [Torch RTN](GPTQ#rtn-direct-weight-only-quantization).

`SmoothMSE` runs in native RTN and the GPTQ-family/QQQ fallbacks when the effective group size is at least `group_size_threshold`. The `SmoothMSE()` default of `0` keeps the search active even at group sizes 32 and 64. With `group_size=-1`, the check uses the weight row's full input width. Below an explicit threshold, the solver skips the MSE search and uses its ordinary unsmoothed path. A direct packer still rejects `SmoothMSE` with `ValueError` if its block meets the descriptor's threshold.

The search scores the full range at multiplier `1.0` and the lower bound for each row before evaluating interior candidates. A smaller range replaces the full range only on a strict improvement in measured MSE. See [quantization scale storage](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/docs/quantization-scale-storage.md).

GPTQ and QQQ fallbacks weight squared error by the Hessian diagonal when available, so errors on input channels with more activation energy count more. On the low-sample path, GPTQ can reduce its captured partials directly to that vector without materializing a new full Hessian and prefers that live diagonal over a previously finalized Hessian, while QQQ saves the diagonal before clearing its Hessian. RTN and fallbacks without usable activation statistics weight each element by its absolute weight plus the row's mean absolute weight. The search still includes the unshrunk range, so clipping must beat it on the same objective. See the [search and saliency helpers](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/quantization/fallback_smooth.py).

To normalize saliency, the search divides each row by its largest positive value before normalizing the sum to one. This prevents a sum of large finite FP32 weights from overflowing and collapsing the scores to zero. Rows with no positive finite saliency use uniform weights.

Large finite weights can make the raw FP32 squared errors overflow and leave the search on the unshrunk range even when its scale is finite. `SmoothMSE` divides reconstruction residuals by a shared divisor per row before squaring, using a power of two when representable. Every candidate for that row uses the same divisor in both weighted and unweighted scoring. If subtracting finite bounds overflows during scale calculation, the search divides each bound by `maxq` before subtracting. This fallback also applies to the winning scale. [SmoothMSE residual overflow](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/docs/quantization-scale-storage.md#smoothmse-residual-overflow)

Do not confuse `SmoothMSE` with `MSEConfig`: the latter controls the ordinary quantizer's shrink objective/workspace, defaults to `norm=0.0` (disabled), and is a separate `qcfg.mse` field.

#### Where smoothing actually runs

| Path | Smoother source | Behavior/limitation |
| --- | --- | --- |
| Native whole-model RTN | `RTNConfig.smoother`, normalized into `qcfg.smooth` | Quantizes weights without entering the activation/Hessian lifecycle; clipping or row/column rescaling is applied group by group, with a separate MSE branch. |
| GPTQ-family low-sample fallback | `qcfg.fallback.smooth` | GPTQ, GPTAQ, and FOEM use the shared `_fallback_quantize()` helper. A top-level smoother is not a substitute for `fallback.smooth` in this branch. |
| QQQ fallback | Fallback smoother | Has the corresponding `smooth_block()`/dedicated MSE behavior. |
| GGUF/BitsAndBytes direct packing | Top-level or per-module weight-only smoother | Both call `_apply_optional_smoother()` in `gguf.py`. Active clipping smoothers are supported; active `SmoothMSE` and post-quantization rescaling such as `SmoothRowCol` raise. |
| Calibrated GPTQ or QQQ solve | None | Rejects a top-level smoother. Use `Fallback(smooth=...)` to smooth only on the fallback path. |
| AWQ, ParoQuant, VPTQ, MACaQ, or EXL3 | None | Rejects a top-level smoother or a fallback smoother. AWQ's own scale and clip searches are separate. |
| NF12, TT block-float, or FP8 | None | Rejects both top-level and fallback smoothers. |

An active smoother supplied through the legacy `smooth` alias or a `SmootherConfig` in the top-level `preprocessors` list follows the same rules. The loader warns and drops unapplied settings from older checkpoints without changing their weights. See [config validation and compatibility](QuantizeConfig-Reference#every-smooth-method).

Native MLX RTN dispatch additionally requires `qcfg.smooth is None`. Configuring a smoother selects the Torch RTN path rather than silently omitting smoothing on MLX.

Direct packers use their own smoothing block width, not necessarily the top-level config's `group_size`: GGUF uses its tensor quantization block size, and BitsAndBytes uses `bnb_block_size`. The default clipping threshold of `128` can therefore disable clipping for smaller packing blocks. Set `group_size_threshold` explicitly when clipping those blocks is intended. The shared helper checks this threshold before it can reject a rescaling smoother; an inactive `SmoothRowCol` may appear to succeed without doing anything.

`Fallback` defaults are `strategy=FallbackStrategy.RTN`, `threshold="0.5%"`, and `smooth=None`. Its enum values are `"rtn"`, `"midpoint"`, `"mean"`, `"median"`, and `"stdclip"`. A percentage threshold expresses weak coverage relative to calibration tokens; the fallback is intended for cases such as under-routed MoE experts. Standalone dictionaries use the same missing-threshold default (`"0.5%"`); partial module overrides inherit the enclosing threshold. Ordinary GPTQ and QQQ separately force RTN for zero-sample modules even when the configured fallback or threshold is disabled; see [QQQ](QQQ#quantizer-api-and-results). Standalone RTN and GPTQ fallback smoothing both enforce the packable scale floor in the final weight domain; see [scale storage](GPTQ#fp16-checkpoint-scale-range).

```python
from gptqmodel import GPTQConfig
from gptqmodel.quantization import Fallback, FallbackStrategy, SmoothMAD

config = GPTQConfig(
    bits=4,
    group_size=128,
    fallback=Fallback(
        strategy=FallbackStrategy.RTN,
        threshold="0.5%",
        smooth=SmoothMAD(k=2.75, group_size_threshold=128),
    ),
)
```

The compatibility `WeightOnlyConfig` defaults to `method=WeightOnlyMethod.RTN`, `smooth=None`. Its method values are `"rtn"`, `"gguf"`, `"fp8"`, `"bitsandbytes"`, and `"nvfp4"`. Use a method-specific config for RTN, GGUF, or BitsAndBytes. The factory rejects the legacy FP8 and NVFP4 weight-only dispatch values. The weight-only per-module config clone accepts dynamic `smoother` overrides, with legacy `smooth` as a fallback key.

### Preprocessor pipeline

`PreProcessorCode` is a string enum with exactly these members:

| Member | Value | Typed configuration and defaults |
| --- | --- | --- |
| `SMOOTHER` | `"smoother"` | `SmootherConfig(smooth=None)` |
| `AUTO_MODULE_DECODER` | `"auto_module_decoder"` | `AutoModuleDecoderConfig(source_dtype="auto", target_dtype=torch.bfloat16, passthrough_forward_policy="native", passthrough_save_policy="decode")` |
| `TENSOR_PARALLEL_PADDER` | `"tensor_parallel_padder"` | `TensorParallelPadderConfig()`; padding is derived, not a user-supplied column count. |

`ModulePreProcessor` is a **no-forward planning processor**: `ForwardConfig(required=False, replay_after_process=False)` in its `ProcessorLifecycleConfig`. It writes ordered `preprocessor_pipeline` descriptors into each `NamedModule.state` and specialized `auto_module_decoder`/`tp_pad_info` state for downstream consumers. Its `process()` is intentionally side-effect free; it does not require calibration inputs. If a feature is no longer configured, it removes stale associated state.

```python
import torch
from gptqmodel import RTNConfig
from gptqmodel.quantization import (
    AutoModuleDecoderConfig,
    SmoothPercentile,
    SmootherConfig,
    TensorParallelPadderConfig,
)

config = RTNConfig(
    bits=4,
    group_size=128,
    preprocessors=[
        AutoModuleDecoderConfig(target_dtype=torch.bfloat16),
        TensorParallelPadderConfig(),
        SmootherConfig(smooth=SmoothPercentile(percentile=99.0)),
    ],
)
```

Decoder requirements and planning behavior:

- `source_dtype` is currently restricted to `"auto"`.
- The target must normalize to FP16 or BF16. FP32 is not an accepted decoder target here.
- Forward policy is `"native"` or `"decode"`; save policy must be `"decode"`.
- The plan labels quantization source decoding `"defer_until_quantization"`. Native source forwarding is a pre-quantization optimization, not permission to keep a floatx source wrapper in a saved standard dense/W4 artifact.
- Use typed `AutoModuleDecoderConfig` when specifying policies: the dictionary-to-preprocessor normalizer constructs this config from `source_dtype` and `target_dtype`, rather than forwarding every policy key from that dictionary.

The padder computes `target_multiple = lcm(2, 4, 8)` and includes a positive `group_size` in that LCM. Padding is `(target_multiple - columns % target_multiple) % target_multiple`. It stores metadata only when padding is nonzero. `transformers.Conv1D` uses its transposed storage convention to determine columns; other weights use the first dimension for rows and the product of remaining dimensions for columns. Padding metadata is not a claim that every serving engine accepts every resulting shape.

#### Floatx source decoding and dtype support

`gptqmodel/quantization/dtype.py` is the shared compatibility/decode layer used around floatx source modules. Its role is distinct from activation calibration:

| API | Purpose and important defaults |
| --- | --- |
| `available_float8_dtype_names()` / `available_float8_dtypes()` | Report only names/dtypes present in the installed Torch: candidates are `float8_e4m3fn`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e5m2fnuz`, and `float8_e8m0fnu`. |
| `available_float4_packed_dtype_names()` / `available_float4_packed_dtypes()` | Conditionally report `float4_e2m1fn_x2`; absence of this Torch dtype is not the same as absence of a portable uint8 decoder. |
| `get_device_dtype_support(device=None, *, validate=False)` | Returns cached `DeviceDTypeSupport`, separating architecture-advertised and runtime-probed linear dtypes. |
| `device_supports_dtype(device, dtype, *, require_validation=False)` | Checks the advertised set by default; requests probing when required. |
| `device_supports_native_fp8(device=None, *, require_validation=False)` | Compatibility wrapper for E4M3FN linear support. |
| `device_supports_native_fp4(device=None, *, require_validation=False)` | Checks packed FP4 linear support, if that dtype exists. |
| `dequantize_f8_e4m3(...)` / `dequantize_fp8(...)` | Decode floating weights with optional scale metadata, `axis=0`, and `target_dtype=torch.bfloat16`. The latter forwards to the former. |
| `dequantize_f4_e2m1(...)` | Decode two E2M1 values per packed byte, with the same scale/axis/target defaults. |
| `decode_e8m0_scale(scale)` | Decode uint8/E8M0FNU exponent bytes to FP32 powers of two; byte 255 is NaN. |
| `quark_floatx_formats(config)` | Inspect global and per-layer Quark weight declarations; distinguish FP8/NVFP4 from MX formats using E8M0 scale declarations and block/group shape. |

The dequantizer signature pattern, copied from the FP4 helper, is:

```python
def dequantize_f4_e2m1(
    tensor: torch.Tensor,
    *,
    scale: Optional[torch.Tensor] = None,
    scale_inv: Optional[torch.Tensor] = None,
    axis: Optional[int] = 0,
    target_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    ...
```

Providing both `scale` and `scale_inv` raises. `scale` multiplies decoded values. For compatibility, `scale_inv` is interpreted by magnitude: a maximum absolute value at most `1` multiplies, otherwise it divides. Check checkpoint metadata conventions instead of assuming the argument name always means division. Scale expansion supports scalar, per-axis, same-shape, and divisible block layouts; incompatible shapes raise.

The portable FP4 fallback interprets the low nibble first, high nibble second, with E2M1 magnitudes `(0, 0.5, 1, 1.5, 2, 3, 4, 6)` and a sign bit. It doubles the last dimension. TorchAO unpack/decode functions are used when available; otherwise a Torch-only path warns once. Eligible CPU FP8/FP4 decoding can use a JIT native extension, with reference fallbacks and layout-dependent dispatch.

Architecture advertising is deliberately not a backend guarantee. The CUDA map includes FP16/FP32, BF16 at major capability `>= 8`, available FP8 dtypes at major `>= 9` or exactly `(8, 9)`, and packed FP4 at major `>= 10`. Non-CUDA/other devices conservatively advertise FP16/FP32/BF16. With `validate=True`, the CUDA path runs small operations; FP4 probing also needs TorchAO NVFP4 support. The non-CUDA path simply accepts those three portable dtypes without executing a probe. This generic map is broader than the concrete GB10-targeted NVFP4 backend described below, and is not a ROCm capability certification.

`DeviceDTypeSupport` is an immutable dataclass containing `device`, optional `(major, minor)` `capability`, `advertised_linear_dtypes`, and `validated_linear_dtypes`. Its `supports(dtype, require_validation=False)` reads the advertised set unless validation is explicitly requested. A record obtained with `validate=False` initializes its `validated_linear_dtypes` to the advertised set too; calling `record.supports(..., require_validation=True)` does not itself run probes. Obtain a record with `get_device_dtype_support(..., validate=True)`, or use `device_supports_dtype(..., require_validation=True)`, to request the validation path. Even then, the non-CUDA shortcut above applies. A returned support record is not evidence that every quantized kernel supports the dtype or that an optional extension built successfully.

### Group Aware Reordering (GAR)

GAR reorders Hessian-sensitive columns without mixing the membership of complete quantization groups. In ordinary `GPTQConfig`, `desc_act` resolves to `False` by default and an unspecified `act_group_aware` resolves to `True` for `METHOD.GPTQ`. The declaration uses `Optional[bool] = None` so explicit user choices can be distinguished during normalization.

```python
from gptqmodel import GPTQConfig

# Explicit form, useful when comparing runs.
config = GPTQConfig(
    bits=4,
    group_size=128,
    desc_act=False,
    act_group_aware=True,
)
```

`desc_act=True` with no explicit GAR choice automatically disables GAR with a warning. Explicitly enabling both raises. GAR uses Hessian statistics and requires a positive group size. With `group_size=-1`, config normalization disables GAR with a warning. Set `act_group_aware=False` explicitly to silence the warning.

#### Permutation construction

The production functions in `gar.py` are:

```python
def compute_local_perms(
    diag_H: torch.Tensor,
    groupsize: int,
    *,
    return_values: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    ...

def compute_global_perm(
    diag_H: torch.Tensor,
    groupsize: int,
    metric: str = "max",
    *,
    precomputed_values: torch.Tensor | None = None,
) -> torch.Tensor:
    ...
```

| Step/helper | Behavior |
| --- | --- |
| `compute_local_perms()` | Reshape complete groups and sort their Hessian diagonal values with `torch.sort(descending=True, stable=True)`. Can also return the sorted values. |
| `compute_global_perm()` | Sort complete groups by score with `torch.argsort(descending=True, stable=True)`. Supported metrics are `"max"`, `"mean"`, `"sum"`, and `"median"`. Production GPTQ uses the default max metric, reusing the first sorted local value. |
| `compose_final_perm(local_perms, global_perm, groupsize)` | Add original group offsets, reorder the groups, and flatten. The result maps `perm[new_position] = old_index`. An empty list of local permutations returns an empty `torch.long` tensor on `global_perm.device`. |
| `extend_perm_with_tail(perm, total_columns)` | Append untouched trailing columns not included in full groups. |
| `invert_perm(perm)` | Preserve the input integer dtype and device. For `int16`, `int32`, and `int64` permutations, `inverse[perm.long()]` gives the original sequence of positions. |

When called directly, `compute_local_perms()`, `compute_global_perm()`, and `compose_final_perm()` raise `ValueError` for `groupsize <= 0`, even with empty input.

The GPTQ solve applies the permutation to weight columns and both Hessian axes, then restores the original column order. It preserves the trailing partial group and returns dynamically fitted scales and zeros to the original group order. Precomputed scales and zeros for static groups already follow that order.

On both CPU and GPU, equal Hessian diagonal values within a group preserve the original column order, and equal group scores preserve the original group order. The local and global sort helpers operate on complete groups. Append the tail before using the result as a full-column permutation.

`gar_ref.py` contains loop-based `compute_local_perms_original`, `compute_global_perm_original`, and `compose_final_perm_original`. Its global metric is max, its loops extract Python scalars, and its final tensor is constructed on CPU. It is a reference implementation, not the selected production fast path. The reference composer's prose is less explicit than its code; use the new-position-to-old-index semantics above when integrating a permutation.

FOEM's solver also uses these permutation helpers when `act_group_aware=True`. It applies the permutation to the weight, the Hessian, and the native correction matrix when that matrix is in use.

### 🔬 FOEM solver reference

#### Solver internals

`FOEM(GPTQ)` accepts `module: NamedModule`, optional `qcfg`, and `region_timer`; its `quantize(self, blocksize=128)` returns the ordinary eight-element quantizer result: reconstructed weight, scales, zeros, group indices, duration, average loss, damping, and sample count.

- `add_batch()` serializes updates with the instance lock.
- `process_batch()` explicitly uses FP32 inputs and accumulates `H`; for correction mode it also accumulates `dXXT` from native versus current inputs. Its sample normalization counts batch requests/examples, not the flattened token count of the newer GPTQ accumulation path.
- Linear and Transformers `Conv1D` inputs flatten all leading dimensions before transposition, including 4-D multi-head latent attention (MLA) captures. FOEM prepares the matching reference inputs the same way when native correction is enabled. Both current and native Conv2d inputs use the layer's effective padding and padding mode before `nn.Unfold`.
- Dead columns are neutralized before solving. Static-group quantizers and descending activation permutations have their own branches.
- The inherited Hessian inverse routine remains eager, because compiling around its damp-recovery exception loop can hang.
- A copy `W_raw` retains the pre-feedback weight. For the current column, the feedback error is `((w - q) - (w - w_raw) * beta) / d`, where `d` is the current diagonal of the inverse factor. Updates propagate through the inverse factor; the next within-block column receives an additional beta correction.
- For nonzero `alpha`, the additional matrix is `P = alpha * triu(dXXT @ Hinv.T, diagonal=1) @ Hinv`. Both within-block and deferred cross-block corrections use each column's working weight from before its update.
- The solver restores activation permutation/layout, produces `g_idx`, sanitizes scales/zeros, and rejects NaN average loss.

`Hinv` here is the upper Cholesky factor produced by the existing inverse path. It is not an invitation to pass the raw Hessian directly to the MLX function.

#### Native MLX FOEM

`gptqmodel/quantization/mlx_foem.py` implements the alpha-zero group update using `mx.fast.metal_kernel`. Its actual signature is:

```python
def foem_quantize_weight_mlx(
    weight,
    inverse_hessian,
    *,
    bits: int = 4,
    group_size: int = 128,
    beta: float = 0.2,
    sym: bool = True,
    return_residuals: bool = False,
):
    ...
```

| Requirement | Direct MLX helper | Automatic dispatch from `foem.py` |
| --- | --- | --- |
| Platform | Uses MLX and Metal | Available only on macOS (`darwin`), ARM64, with `mlx.core` importable. |
| Input matrix | Nonempty rank 2; `(out_features, in_features)`; MLX FP16/BF16/FP32 | Torch CPU/MPS weight with at least `256 * 1024` elements; inverse factor on the same device. |
| Inverse factor | Shape `(in_features, in_features)`, FP32, finite, positive diagonal | Supplied by inherited Hessian inversion. |
| Bits | Integers in `2..8` | Integer config bits in `2..8`. |
| Groups | `16`, `32`, `64`, or `128`, dividing input width | Same, and `blocksize == group_size`. |
| Feedback | `beta` in `[0, 1]`; Boolean `sym` and `return_residuals` | `alpha == 0`, `beta` in `[0, 1]`, no `desc_act`, no static groups, and ordinary MSE search disabled (`not qcfg.mse`). |

The default `blocksize=128` means that merely choosing a smaller supported group size does not automatically meet the blocksize/group-size equality gate. When any automatic-dispatch condition fails, the Torch FOEM implementation remains the path; there is no config flag that overrides the gate.

One Metal thread processes a weight row within a group. The kernel computes group quantization parameters and sequential error feedback in FP32; cross-group correction uses `_accurate_matmul_mlx`. It returns FP32 reconstructed weights, scales, and zeros, plus optional per-weight residuals. The Torch bridge synchronizes MPS inputs before passing them to MLX through DLPack. It copies the results into Torch-owned buffers, reconstructs the loss from residuals, and restores the module's shape and dtype. [FOEM Torch bridge](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/quantization/foem.py)

### 🔬 Activation recipes and producer calibration

#### Recipes in `activation_floatx.py`

| Canonical recipe | Local scale fitting | Extra behavior |
| --- | --- | --- |
| `"nvidia"` | One maximum-based E2M1 `M=6` candidate | Complete E2M1 range. |
| `"four_six"` | Compare candidates based on `M=4` and `M=6` | Select lower actual block squared error. |
| `"least_squares"` | Start with both candidates, refine each code assignment, then refine the winner | Default NVFP4 recipe; accept only strict error improvements. |
| `"least_squares_grid"` | Least-squares result plus an E4M3 encoding-neighborhood search | Search offsets `-8..8`, clamped to positive finite encoding bytes `1..126`. |
| `"nvidia_headroom"` | Local `nvidia` fitting | Legacy headroom-calibrated global maximum policy. |
| `"least_squares_headroom"` | Local least-squares fitting | Legacy headroom-calibrated global maximum policy. |

Legacy names `"lsq"`, `"lsq_headroom"`, and `"lsq_grid"` normalize to their `least_squares*` equivalents. Recipe matching is against the supported names; unknown names raise. The recipe fitter is not learned-scale QAT.

The principal helper signatures are:

```python
def fp8_token_qdq(x: torch.Tensor) -> torch.Tensor:
    ...

def nvfp4_global_scale(amax: torch.Tensor | float, *, grid_dtype: torch.dtype | None = None,
                       recipe: str = "least_squares") -> torch.Tensor:
                           ...

def nvfp4_block_qdq(x: torch.Tensor, global_scale: torch.Tensor | float,
                    recipe: str = "least_squares") -> torch.Tensor:
                        ...
```

- FP8 QDQ converts to FP32, finds the row maximum, uses `amax / 448` (or `1` for a zero row), clamps/casts to E4M3FN, reconstructs, and restores the input dtype. Empty inputs are returned unchanged; non-finite inputs raise.
- NVFP4 QDQ requires the last dimension divisible by 16, finite inputs, and positive finite global scale. It reshapes to blocks of 16, fits E4M3 local scales, uses finite-saturating E2M1 nearest/ties-to-even rounding, reconstructs, and restores the input dtype. Empty inputs are returned unchanged.
- E2M1 magnitudes are `0`, `0.5`, `1`, `1.5`, `2`, `3`, `4`, and `6`. E4M3's maximum used here is `448`.
- `nvfp4_global_scale()` requires a finite nonnegative maximum. The denominator is `448 * 6` for `nvidia` or headroom recipes and `448 * 4` for the optimized non-headroom recipes. Zero maximum yields scale `1`.
- Optional `grid_dtype` can be FP16, BF16, or FP32. Scale stays FP32, retaining a positive FP32 value if source-grid rounding would underflow to zero. Producer maximum calibration does **not** request BF16 grid rounding.

`NVFP4ActivationHeadroom` is a separate bounded-histogram collector, not the post-load producer calibration algorithm. Its constructor defaults are:

```python
def __init__(self, *, anchor_percentile: float = 1.0,
             upper_percentile: float = 99.99, rho: float = 16384.0,
             num_bins: int = 512, log2_min: float = -40.0,
             log2_max: float = 40.0):
                 ...
```

It records one maximum per 16-value block in fixed log2 bins and tracks a running maximum, without retaining activation tensors. Percentiles must be in `(0, 100]` and `rho` in `(0, 28672)`. `collect()` requires width divisible by 16 and finite block maxima; empty inputs do nothing. `compute_amax()` needs nonzero observations. It estimates an upper percentile (or literal maximum when requested), computes an anchor while excluding bins below `upper / 1e6`, and proposes `rho * anchor`. If that does not exceed the upper value, it warns and uses the upper value instead. GPTQ's headroom probe freezes this scale before the Hessian capture pass.

The replay helpers in `gptq_processor.py` require `nn.Linear`, wrap a solved target's forward with FP8/NVFP4 input QDQ, and avoid a second QDQ when the encoded-stream replay pre-hook is already active. They do not turn every arbitrary module into a supported W4A target.

#### Post-load producer maximum calibration

The public method and underlying functions are:

```python
def calibrate_activations(self, samples: List[torch.Tensor], *, progress=None) -> Dict[str, Any]:
    ...

@torch.inference_mode()
def calibrate_nvfp4_producers(core, samples, *, quantize_config=None, progress=None) -> dict:
    ...

@torch.inference_mode()
def measure_nvfp4_producers(core, samples) -> dict:
    ...
```

Use the public method for normal checkpoint saving. It supplies the model's quantize config so the fitted scales are persisted:

```python
from gptqmodel import BACKEND, GPTQModel
from gptqmodel.quantization.activation_calibration import measure_nvfp4_producers

# This checkpoint must carry an NVFP4 activation policy and load with its
# supported encoded Llama stream on compatible hardware.
model = GPTQModel.load("path/to/w4a-nvfp4-checkpoint", backend=BACKEND.GPTQ_W4A_NVFP4)
model.model.eval()

# fit_samples and held_out_samples are separate nonempty lists of unpadded,
# one-dimensional token-ID tensors prepared with this model's tokenizer.
report = model.calibrate_activations(fit_samples)
held_out = measure_nvfp4_producers(model.model, held_out_samples)
model.save("w4a-nvfp4-calibrated")
```

Preconditions are checked before calibration:

- The public wrapper requires an already quantized model and quantize config.
- The core must already have `_w4a_stream_mode == "w4a_nvfp4"` installed and must be in evaluation mode.
- Samples must be nonempty, unpadded, one-dimensional token vectors. Capture disables KV caching and rejects unexpected positional decoder arguments or nonempty past-key-value state.
- Stream and attention recipes must be one of `nvidia`, `four_six`, `least_squares`, or `least_squares_grid`; legacy headroom recipes are rejected.
- If a config is supplied, its activation/attention/MLP promotion policy must match the installed policy.
- Every enumerated NVFP4 boundary must have an idle `NVFP4BoundaryQuantizer`. Mixed FP8 boundaries are not given NVFP4 producer scales.

Calibration captures first-decoder inputs to CPU, then processes producers in layer/topological order. Each boundary observes a finite nonempty token tensor and accumulates absolute maximum, token count, and call count. Its scale is computed with that boundary's runtime recipe and frozen before later boundaries are measured. Actual calibrated encoded outputs become the next layer's cached inputs. Only one layer's samples are retained at a time; the fit set is still cached on CPU, so memory grows with sample count and sequence length.

The result contains `algorithm="producer_maximum"`, the stream recipe, `global_scales`, per-boundary records (`recipe`, `amax`, `global_scale`, `tokens`, `samples`), `upstream_activations="calibrated_encoded_carriers"`, and `weight_updates=0`. An optional `progress(key, record)` callback runs after each producer is calibrated.

On failure, the function restores producer scale bits/calibrated flags, runtime global-scale policy, config activation payload, and HF quantization metadata, and clears observers. With a supplied config, successful scales are validated through config reconstruction and copied into `core.config.quantization_config`. Without one, the caller must export the returned scale map.

`measure_nvfp4_producers()` installs temporary forward hooks, decodes each producer's encoded output to FP32, and collects SSE, reference energy, element count, maximum, and calls. It returns `relative_rmse = sqrt(sse / max(energy, 1e-30))`. It does not update scales, and hooks are removed in a `finally` block. This measures local activation reconstruction, not end-to-end model accuracy.

### 🔬 Norm tuning reference

#### `NormConfig` and eligible modules

| Field | Default | Contract |
| --- | --- | --- |
| `teacher` | `None` in declaration, but required by validation | Unquantized reference path/HF ID or loaded module; `None` raises. |
| `types` | `(NormType.RMSNORM,)` | Selected families. Accepts a member/string or iterable; normalize to a validated, deduplicated tuple. Empty selection raises; `None` selects RMSNorm. |
| `steps` | `400` | Must be positive. |
| `lr` | `1e-3` | Finite and positive Adam learning rate. |
| `reg` | `1e-3` | Finite and nonnegative pull toward checkpoint norm parameters. |
| `seed` | `0` | Seeds the local calibration-batch sampler. |
| `skip` | `()` | Excludes tagged module names ending with any supplied suffix. A single string such as `skip="input_layernorm"` becomes a one-element tuple. An empty string becomes `()`. |

| `NormType` member | Value | Recognition |
| --- | --- | --- |
| `RMSNORM` | `"rmsnorm"` | `nn.RMSNorm`, or class name ending in `RMSNorm`. Includes supported `1 + weight` gain parameterizations. |
| `LAYERNORM` | `"layernorm"` | `nn.LayerNorm`, or class name ending in `LayerNorm`; tunes floating weight and optional bias. |

Eligibility comes from model definitions, not from sweeping every norm-like class in the model. `get_norm_modules()` reads `:norm` tags in module-tree variants. `norm_module_names(types=None, skip=())` expands layer-relative tagged names over decoder layers, filters by family/suffix, and includes `pre_lm_head_norm_module` when appropriate. An unsupported tagged class raises; absent paths can be skipped. A definition with no matching declared modules cannot be norm-tuned by this interface.

`resolve_norm_params()` validates floating trainable gains, matching floating bias shape, and finite values. It deduplicates module names. The tuner also deduplicates aliases of the same `nn.Parameter` object; conflicting effective offsets/scales on that object raise. This is parameter-identity deduplication, not a general check for distinct parameter objects that happen to share underlying storage.

The gain handler probes a private copy of **each module instance** with small stored gains `-0.5` and `0.5`, zeroed bias, alternating-sign inputs, and that module's normalization epsilon. It distinguishes effective gain `weight` from `1 + weight` with maximum absolute tolerance `0.05`. Empty/scalar gains, non-finite probes, incompatible output shapes, ambiguous gain parameterizations, or failed copies/forwards raise. Exclude unsupported instances with `NormConfig.skip`; a matching class-name suffix alone does not guarantee a successful probe.

#### Exact public `requantize()` signature

From `gptqmodel/models/base.py`:

```python
def requantize(
    self,
    calibration: CalibrationConfig,
    *,
    embed_quant_config: Optional[Union[QuantizeEmbedConfig, QuantizeEmbed]] = None,
    tokenizer: Optional[PreTrainedTokenizerBase] = None,
    backend: Optional[BACKEND] = BACKEND.AUTO,
    adapter: Adapter = None,
    embed_quant_mode: Optional[QuantizeEmbed] = None,
    norm: Optional[NormConfig] = None,
) -> Dict[str, List[Dict[str, str]]]:
    ...
```

The annotation is broader lifecycle legacy typing: the actual `"norm"` payload is a statistics dictionary, not a list of string dictionaries. The model must already be quantized, `norm` must be a `NormConfig`, and at least one embedding target or norm target must be supplied. Calibration must be a `CalibrationConfig`; its dataset is prepared through the ordinary helper with the config's concat/sort/batch/minimum-length policy. Norm tuning rejects sink exclusion or weighting through `CalibrationConfig.attention_sink` and a non-`None` `adapter_dataset`. Norm-only processing does not switch the loaded quantized kernel merely because `backend=` is present on this shared signature; load with an autograd-capable backend first.

When combining norm tuning and embedding requantization, the preflight checks the calibration options, matching norms and tokenizer type, and loads teacher checkpoint weights on CPU before replacing any embeddings. The preflight rejects a known mismatch in teacher and student output-head widths before replacing embeddings. A checkpoint load failure also leaves the original embeddings intact. During tuning, teacher and student logits must have identical shapes, including vocabulary width. [Teacher loading order](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/docs/norm-teacher-loading.md) · [Logit validation](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/quantization/norm_tuning.py)

#### Objective and optimization

The lower-level tuning function is:

```python
def tune_norm_params(
    model: nn.Module,
    teacher: nn.Module,
    batches: List[Dict[str, torch.Tensor]],
    module_names: List[str],
    config: NormConfig,
) -> Dict[str, Any]:
    ...
```

Each step samples one prepared batch with replacement using `random.Random(seed)`. The run copies only the batches in that schedule. Both forwards use their established model dtypes with `use_cache=False`, and the teacher uses `no_grad()`. The loss is the mean FP32 KL over attended tokens plus the configured norm regularizer. An absent attention mask becomes all ones. Masked positions contribute zero divergence and zero logit gradient. Identical teacher and student logits have zero KL logit gradient. A separate native teacher can reuse its FP32 targets across repeated batches within a 16 MiB least-recently-used cache. On the same device, it can share the staged input IDs and mask with the student. [Norm tuning implementation](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/quantization/norm_tuning.py)

Only selected norm parameters have gradients enabled. The model and teacher remain in eval mode, because quantized linear implementations can switch layouts in train mode; eval mode does not disable autograd. The optimizer is Adam over FP32 master copies. After each finite-gradient step, the master values are copied back to the original parameter dtype.

Regularization sums per-parameter mean squared deviation from the initial checkpoint parameter, divided by the square of its scale, and multiplies by `reg`. A gain's scale is `mean(abs(weight + detected_offset))`, floored at `1e-6`. Bias uses the same gain scale so a zero-initialized bias is not effectively frozen. Regularization is relative to the effective gain, which is important for Gemma-style near-zero stored weights representing gain near one.

If the ordinary FP32 gain reduction overflows, norm tuning retries with rescaled gains to recover a representable mean. [Gain resolution](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/quantization/norm_tuning.py)

The first step raises if gradients do not reach a selected parameter. Non-finite gradients cause a skipped optimizer step and increment `skipped_steps`. Histories are logged at step 1, every `max(1, steps // 10)` steps, and the final step. On exit, tuning clears gradients and restores the original `requires_grad` flags, each student and teacher submodule's training or evaluation mode, and TorchLinear streaming settings. The batch sampler uses its own RNG and leaves the caller's Torch seed alone. [Norm tuning implementation](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/quantization/norm_tuning.py)

| `result["norm"]` key | Value |
| --- | --- |
| `modules` | Selected module paths, used for persistence. |
| `types` | Requested normalized family strings. |
| `params` | Labels such as `model.layers.0.input_layernorm.weight`, including eligible biases. |
| `steps` | Requested number of steps. |
| `skipped_steps` | Number skipped for non-finite gradients. |
| `history` | Logged records containing `step`, `kl`, and unweighted `penalty`. |

The writer tracks the tuned module prefixes and, for a loaded checkpoint, uses replacement-only saving so other checkpoint tensors are preserved. Norm tuning does not repack or optimize `qweight`, `qzeros`, quantization scales, or group indices. It cannot repair an unsupported inference backend or replace end-to-end quality evaluation.

Replacement-only saving currently requires source checkpoint shards in safetensors format. Keep the original checkpoint available: the writer uses it as the source of untouched tensors and files. Prefer a new sibling output directory; a destination nested inside the checkpoint source is explicitly rejected. Rewritten shards are serialized again, so preserving untouched tensor values does not mean the entire shard file remains byte-for-byte identical. The implementation is in `gptqmodel/models/writer.py`, including `_save_module_replacement_safetensors()` and `_copy_missing_checkpoint_files()`.

#### Required save/reload boundary and embedding interaction

When requantizing input embeddings, calibration follows the live embedding's execution device and uses it to place otherwise unassigned capture inputs. Explicit per-module dispatch still controls where those modules run. [Embedding capture placement](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/looper/stage_inputs_capture.py)

`validate_tuning_model()` runs before dataset preparation or teacher loading and again inside the tuning path. It rejects:

- Meta parameters or buffers, including unresolved meta-backed offload state. Ordinary materialized CPU tensors are not rejected merely for being on CPU.
- Inference tensors among model parameters.
- `TorchLinear` modules in `gptq` (v1) format whose runtime zero points have not been converted to v2 form (`qzero_format() != 2`).

The recovery is to save the quantized model, then reload with `backend=BACKEND.TORCH`. The loader owns the zero-point conversion. The tuner does not silently mutate checkpoint layout or tensor ownership to make backward work. Native `gptq_v2`/planar modules are not rejected just because a conversion marker remains at its default.

Before enabling autograd, it clears TorchLinear inference weight caches and disables streaming, then restores streaming settings afterwards. This is a training-time runtime adjustment, not permission for serving kernels to retain expanded weight caches.

Embedding requantization and norm tuning can share a call for a training-capable `gptq_v2` model. A combined `gptq` (v1) embedding/norm call is explicitly rejected before either mutation. Use separate passes:

```python
from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, NormConfig, QuantizeEmbed

model.requantize(calibration=CalibrationConfig(dataset=calibration), embed_quant_mode=QuantizeEmbed.OUTPUT)
model.save("embedding-requantized")

model = GPTQModel.load("embedding-requantized", backend=BACKEND.TORCH)
model.requantize(calibration=CalibrationConfig(dataset=calibration), norm=NormConfig(teacher="path/to/teacher"))
model.save("embedding-and-norm-refined")
```

Allow memory for both teacher and student plus full-vocabulary logits. Moving a teacher to a different device does not remove the student's autograd or calibration memory requirements. A failed tuning call restores modes/runtime settings, but is not a transactional rollback of successful parameter updates from earlier steps; reload the saved source checkpoint to restart a failed experiment cleanly.

### Pitfalls and edge cases

| Symptom or assumption | Check/action |
| --- | --- |
| Rotation constructor succeeds but quantization fails | Check the explicit model-type opt-in (`llama` or `qwen2`), selected backend, live tensor-device dispatch/extension requirements, and supported Hadamard dimensions. A subclass or registry alias does not inherit rotation support. Config metadata is not the runtime capability check. |
| Rotated checkpoint produces wrong outputs in another engine | Confirm the engine applies the online Hadamard transform once on the input to the down projection (`mlp.down` in the bundled Llama decoder) and retains the rotation metadata. |
| Smoother appears to do nothing | Check actual quantizer/packer path, threshold versus effective group size, whether the descriptor is active, and whether fallback was selected. `ModulePreProcessor` itself only records plans. |
| MAD results differ from an older shorthand configuration | Set `k=3.0` to reproduce the earlier parser default. Current shorthand and typed configs both use `2.75`. |
| MSE smoothing runs on small groups | The default threshold is `0` in every form. Set a larger threshold to skip the search below that group size. |
| Row/column smoothing fails during GGUF or BitsAndBytes direct packing | Both use a helper that rejects post-quantization scale factors. Use a clipping smoother supported by the chosen path instead. |
| GAR with `group_size=-1` or `desc_act=True` | GAR requires a positive group size and mutually exclusive ordering. Explicitly disable GAR for full-row quantization. |
| FOEM plus `gptaq` does not combine as expected | GPTAQ has processor precedence. Use `FOEMConfig(alpha=..., beta=...)` alone for combined feedback. |
| MLX FOEM not selected on Apple Silicon | Check every dispatch predicate, including matrix size, MSE disabled, blocksize equal to group size, alpha zero, and supported device/dtype/layout. |
| Producer calibration rejects a checkpoint | It needs an installed encoded NVFP4 Llama stream in eval mode, modern non-headroom recipes, matching save config, and idle boundary quantizers. It is not a generic dense-model calibration API. |
| Norm tuning raises before loading the teacher | Save/reload into Torch, inspect `:norm` eligibility and selected `types`, and check meta/inference tensors and zero-point layout. |
| Norms selected but no gradient reaches them | Use an autograd-capable loaded backend; selecting an inference-only W4A kernel is not sufficient. |
| Norm tuning reports no matching modules | LayerNorm is opt-in; inspect `norm_module_names()`, the definition's tags, and `skip` suffixes. |
| Calibration reconstruction error improves but generation does not | Local activation RMSE and training KL are not end-to-end accuracy. Evaluate held-out generation/perplexity/task metrics using the actual serving policy. |

### Source files

Paths below are relative to the repository root:

| Source | Responsibility |
| --- | --- |
| [`gptqmodel/quantization/config.py`](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/quantization/config.py) | Rotation field; every smoother; preprocessor configs/normalization; `NormConfig`/`NormType`; `FOEMConfig`; activation policies; method-specific config dispatch. |
| [`gptqmodel/quantization/rotation/rotation.py`](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/quantization/rotation/rotation.py) | Norm fusion, basis generation, embedding/attention/MLP/head rotation. |
| [`gptqmodel/quantization/rotation/hadamard_utils.py`](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/quantization/rotation/hadamard_utils.py) | Fixed Hadamard matrices, dimension factorization, backend selection, online transforms and autograd wrapper. |
| [`gptqmodel/utils/hadamard.py`](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/utils/hadamard.py) | Vendored JIT extension registration and direct transform wrapper. |
| `gptqmodel_ext/hadamard/hadamard.cpp`, `gptqmodel_ext/hadamard/fast_hadamard_transform_cuda.cu` | Native Hadamard operator sources. |
| [`gptqmodel/quantization/fallback_smooth.py`](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/quantization/fallback_smooth.py) | Weight clipping/rescaling and dedicated MSE range search. |
| `gptqmodel/quantization/rtn.py`, `gptqmodel/quantization/qqq.py` | RTN and QQQ smoothing consumers. |
| [`gptqmodel/quantization/gptq.py`](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/quantization/gptq.py) | GPTQ fallback smoothing, GAR integration, Hessian inverse and scale handling. |
| [`gptqmodel/quantization/gar.py`](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/quantization/gar.py), [`gar_ref.py`](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/quantization/gar_ref.py) | Production permutations and loop-based reference. |
| [`gptqmodel/quantization/foem.py`](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/quantization/foem.py), [`mlx_foem.py`](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/quantization/mlx_foem.py) | FOEM accumulation/solve and Metal group-update implementation/dispatch. |
| [`gptqmodel/quantization/activation_floatx.py`](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/quantization/activation_floatx.py) | FP8/NVFP4 QDQ, recipes, global-scale math, bounded headroom histogram. |
| [`gptqmodel/quantization/activation_calibration.py`](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/quantization/activation_calibration.py) | Topological producer maximum calibration, rollback, reconstruction measurement. |
| [`gptqmodel/quantization/dtype.py`](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/quantization/dtype.py) | Floatx dtype registries, capability probes, FP8/FP4/E8M0 decode helpers. |
| [`gptqmodel/quantization/norm_tuning.py`](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/gptqmodel/quantization/norm_tuning.py) | Norm classification/probing, guardrails, teacher KL objective, FP32 master optimization. |
| `gptqmodel/models/base.py`, `gptqmodel/models/loader.py`, `gptqmodel/models/writer.py` | Lifecycle entry points, norm selection, teacher loading, replacement persistence, online Hadamard setup. |
| `gptqmodel/looper/module_preprocessor.py`, `gptqmodel/looper/gptq_processor.py`, `gptqmodel/looper/native_processor.py` | Plan construction, algorithm dispatch, replay hooks and native activation capture. |
| `gptqmodel/nn_modules/qlinear/gguf.py`, `bitsandbytes.py` | Weight-only packing/smoothing consumers. |
| `gptqmodel/nn_modules/qlinear/w4a_nvfp4.py`, `w4a_activation.py`, `w4a_boundary.py`, `w4a_llama_replay.py` | Concrete NVFP4 backend, encoded carriers, producer boundary quantizers, Llama replay. |
| [`README.md`](https://github.com/ModelCloud/GPTQModel/blob/97f8330cc17aae04bcd9ed25c4794eb81bb42436/README.md) | Preprocessor usage and experimental norm-tuning guide. |
| `docs/gptq-w4a-gb10.md`, `docs/gptq-w4a-accuracy-notes.md` | W4A policy/hardware guide and accuracy interpretation. |
| `tests/test_norm_config.py`, `test_norm_guards.py`, `test_norm_lifecycle.py`, `test_norm_requant.py`, `test_norm_review_regressions.py` under `tests/` | Norm family, parameterization, guard and lifecycle regression coverage. |
| `tests/models/test_w4a_producer_calibration.py`, `tests/models/test_w4a_calibration_lifecycle.py`, `tests/kernels/test_w4a_nvfp4_gb10.py` | Producer calibration, rollback and floating activation numerical tests. |

### See also

- [QuantizeConfig Reference](QuantizeConfig-Reference) — shared configuration and method-specific fields.
- [Quantization Lifecycle](Quantization-Lifecycle) — dataset preparation, quantization, packing and save/load boundaries.
- [Looper Processors](Looper-Processors) — preprocessing, GPTQ/native capture and replay integration.
- [GPTQ](GPTQ) and [QQQ](QQQ) — Hessian solves and low-sample fallback context.
- [GGUF](GGUF) and [BitsAndBytes](BitsAndBytes) — weight-only packing. [FP8 and NVFP4](FP8-and-NVFP4) — existing floating checkpoints and GPTQ activation streams.
- [Paro](ParoQuant) — the separate learned Givens-rotation quantization method; not the `rotation="hadamard"` path.
- [MLX Apple Silicon](MLX-Apple-Silicon) — Apple-specific quantization and inference distinctions.
- [Model Definitions and Module Tree](Model-Definitions-and-Module-Tree) — architecture declarations and `:norm` eligibility tags.
- [Loading and Inference](Loading-and-Inference) and [Kernel Backends Reference](Kernel-Backends-Reference) — runtime compatibility and kernel requirements.
- [Evaluation](Evaluation) — held-out accuracy and end-to-end validation.
- [Troubleshooting and FAQ](Troubleshooting-and-FAQ) — loading, calibration and backend failures.
