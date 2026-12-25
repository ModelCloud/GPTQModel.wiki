# 🧩 EoRA: recover quality with a low-rank adapter

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [Overview](#overview)
- [Workflow at a glance](#workflow-at-a-glance)
- [🚀 Use it: generate, save, and reload](#-use-it-generate-save-and-reload)
- [🧠 Go deeper: mathematics and deployment reference](#-go-deeper-mathematics-and-deployment-reference)

</details>
<!-- navigation:end -->

<a id="eora-eigenspace-low-rank-adapter"></a>

EoRA adds a small floating-point correction alongside a quantized model to recover some of the output error from compression—without gradient-based adapter training.

**For:** readers who have the original model, representative calibration data, and an adapter-capable deployment path. If you only have a packed checkpoint, read the [prerequisites](#overview) before starting.

## Overview

EoRA recovers part of the output error introduced by weight quantization using a low-rank correction. It measures activation statistics on calibration data, factors the difference between the original and dequantized weights in an activation-weighted eigenspace, and saves the resulting factors as a LoRA-compatible adapter.

The method comes from [EoRA: Training-free Compensation for Compressed LLM with Eigenspace Low-Rank Approximation](https://arxiv.org/abs/2410.21271) and the [NVlabs reference](https://github.com/NVlabs/EoRA).

EoRA is **training-free**: adapter generation uses covariance accumulation, an eigendecomposition, and an SVD, rather than a gradient-based fine-tuning loop. It still requires calibration forward passes and access to the original floating-point weights. It can run during quantization or generate an adapter afterward for an existing compatible quantized checkpoint.

The quantized base and the adapter remain separate at inference. EoRA does not change the base checkpoint's quantization method or bit width, and the low-rank factors are floating-point tensors rather than packed low-bit weights.

API and loading guidance was checked against public source revision [`0df23ef0a`](https://github.com/ModelCloud/GPTQModel/tree/0df23ef0a7cea28d2ed2682f92708077970a28e4). GPT-QModel source links below use that revision; external research and recipe references retain their own version context.

### 🧭 Is this the right recovery tool?

| Choose EoRA when… | Consider another path when… |
| --- | --- |
| You can keep a matching quantized base **and** an adapter together. | Your deployment engine cannot apply the adapter; use a supported base-only recipe or deliberately merge into dense weights and requantize. |
| You have the exact original weights and calibration inputs. | You only have a low-bit checkpoint: EoRA cannot infer the missing original residual. |
| You want training-free compensation rather than task fine-tuning. | You need gradient-based task adaptation: see [PEFT training and loading](#peft-training-and-loading). |
| You can afford eigensolve/SVD generation and two low-rank matmuls at inference. | Calibration memory or runtime overhead is unacceptable: compare the base model first, or explore [GSQ](GSQ) on a supported recipe. |

**Prerequisites:** corresponding original/quantized modules; Torch FP64 eigensolve and FP32 SVD on the generation device; FP16/BF16 replay weights; an inference backend declaring `Lora` support. NVIDIA CUDA and AMD ROCm requirements remain backend- and architecture-specific; a portable factorization formula is not a qualification of every kernel.

**Read in three passes:** [generate and reload](#usage) → [understand the weighted residual](#concepts-and-mathematics) → [loading, metadata, and PEFT details](#save-load-and-correction-lifecycle).


<!-- workflow:start -->
## Workflow at a glance

![Fit a correction without changing the packed base. Activation-weighted factorization produces a separate low-rank adapter.](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/eora.svg)

**Reading the diagram:** Generation requires calibration and matching original weights. The post-hoc API is limited to the GPTQ TorchLinear path. Training-free does not mean calibration-free or merged weights.

<details>
<summary>Text version of the workflow</summary>

- **Training-free adapter generation:** Capture activation stats → Weight the residual → Factor low-rank A and B → Save a separate adapter.
- **Adapter-aware inference:** Load the quantized base → Load matching factors → Add the low-rank output.

</details>

[Open full-size SVG](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/eora.svg)
<!-- workflow:end -->

## 🚀 Use it: generate, save, and reload

### Usage

#### Generate an adapter while quantizing

Set `QuantizeConfig.adapter` to a `Lora` descriptor. The same calibration data is used for the quantizer and EoRA unless `CalibrationConfig.adapter_dataset` supplies separate samples.

This complete example writes the base and adapter to separate local directories and reloads with an explicit adapter. The selected model may require access permission from its publisher. This is an API workflow with an example sampling policy, not a validated accuracy recipe. Use representative calibration of adequate length and keep held-out evaluation separate.

```python
from pathlib import Path
from datashoal.hf_compat import load_dataset
from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, QuantizeConfig
from gptqmodel.adapter.adapter import Lora

source_model = "meta-llama/Llama-3.2-3B"
base_dir = str(Path("llama-gptq").resolve())
adapter_dir = str(Path("llama-eora").resolve())

dataset = load_dataset(
    "allenai/c4",
    data_files="en/c4-train.00001-of-01024.json.gz",
    local_only=False,
    split="train",
    streaming=True,
)
calibration = [row["text"] for row in dataset.take(128)]

qcfg = QuantizeConfig(
    bits=4,
    group_size=128,
    desc_act=True,
    adapter=Lora(rank=64, path=adapter_dir),
)
model = GPTQModel.load(source_model, quantize_config=qcfg)
model.quantize(
    calibration=CalibrationConfig(dataset=calibration, batch_size=1, concat_size=None),
)
model.save(base_dir)
del model

model = GPTQModel.load(
    base_dir,
    backend=BACKEND.GPTQ_TORCH,
    adapter=Lora(rank=64, path=adapter_dir),
)
tokens = model.generate("Capital of France is", max_new_tokens=32)[0]
print(model.tokenizer.decode(tokens))
```

The absolute adapter location in this example is intentionally loaded with `adapter=...`. It is not a portable checkpoint-relative manifest. Do not expect another machine to resolve it automatically from saved metadata.

To use a different EoRA distribution:

```python
from gptqmodel import CalibrationConfig

model.quantize(
    calibration=CalibrationConfig(
        dataset=quantizer_calibration,
        adapter_dataset=eora_calibration,
        batch_size=1,
        concat_size=None,
    ),
)
```

These are input datasets, not labels or gradient-training batches. Make them representative of intended inference prompts.

On ROCm, a run plan containing EoRA requests the deterministic rocBLAS scope for the **whole quantization run**, including an AWQ primary. EoRA accumulates an FP32 input Gram and applies `eigh`; selecting the scope only from the primary method left AWQ + EoRA adapters exposed to hipBLASLt's cross-process variation. The scope includes calibration forwards that feed the adapter, not just the secondary EoRA solve. This is the run-plan BLAS policy, not a universal determinism guarantee; its runtime checks, caller overrides, and timeout caveat still apply. See [ROCm quantization policy](Kernel-Backends-Reference#rocm-quantization-blas-is-not-an-inference-backend).

#### Generate after quantization

`GPTQModel.adapter.generate` requires the original model, the quantized model, an output adapter path, and calibration data:

```python
from gptqmodel import CalibrationConfig, GPTQModel
from gptqmodel.adapter.adapter import Lora

GPTQModel.adapter.generate(
    calibration=CalibrationConfig(dataset=calibration, concat_size=None, batch_size=1),
    adapter=Lora(rank=64, path="./post-quant-eora"),
    model_id_or_path="meta-llama/Llama-3.2-3B",
    quantized_model_id_or_path="./existing-gptq-base",
)
```

Here `existing-gptq-base` is a previously quantized base checkpoint without an active adapter descriptor. It is an alternative workflow to generating the adapter during quantization above. This method generates **and saves** the adapter; it returns without returning a model. At this revision it explicitly loads the quantized base using `BACKEND.GPTQ_TORCH` and finds `TorchLinear` modules. It is not a backend-independent post-hoc adapter generator for every format in GPT-QModel. The original and quantized checkpoints must represent corresponding modules and compatible dimensions.

The exact classmethod signature from `gptqmodel/models/auto.py` is:

```python
def generate(
    cls,
    adapter: Adapter,
    model_id_or_path: str, # native model
    quantized_model_id_or_path: str, # gptqmodel quantized model
    calibration: CalibrationConfig,
    *,
    tokenizer: Optional[PreTrainedTokenizerBase] = None,
    trust_remote_code: bool = False,
    dtype: Optional[Union[str, torch.dtype]] = None,
    device: Optional[Union[str, torch.device]] = None,
):
    ...
```

It only accepts `Lora` and validates the output path as local. Calibration uses the same public `CalibrationConfig` as `quantize()` and `requantize()`. The default sort is now `"desc"`; pass `sort=None` to preserve the input order used by the former adapter-generation default. EoRA reuses the main preparation policy (concatenation, sort, batch size, separator and minimum length); `adapter_dataset=None` reuses `dataset`. Supplying adapter samples without a `Lora` adapter raises. See [calibration policy and migration](Quantization-Lifecycle#calibrationconfig-data-and-policy).

#### Per-module rank overrides

EoRA clones the base adapter descriptor for each module and reads `dynamic[pattern]["adapter"]["rank"]`. A dynamic exclusion skips EoRA for the corresponding module as well. This example uses the bundled Llama decoder's projection paths.

```python
qcfg = QuantizeConfig(
    bits=4,
    group_size=128,
    adapter=Lora(rank=64, path="./eora-adapter"),
    dynamic={
        r".*self_attn\.(q|k|v)$": {"adapter": {"rank": 32}},
    },
)
```

See [QuantizeConfig reference](QuantizeConfig-Reference) for dynamic-pattern precedence and exclusion syntax. Saved `rank_pattern` entries preserve per-module adapter ranks; the base rank remains in `LoraConfig.r`. New EoRA exports mirror those ranks into `alpha_pattern` for unit conventional scaling; check older variable-rank exports before external PEFT or current runtime use.

#### ✅ Check the result before deployment

1. Keep the original base and generated adapter paired. A path naming another checkpoint is not sufficient evidence that it matches.
2. Compare **base-only vs base-plus-adapter** using the same prompts, tokenizer, backend, and generation settings. For a clean base-only run, use a checkpoint without an adapter descriptor; `adapter=None` can still allow metadata discovery.
3. Save both standard adapter files and reload with an **explicit local directory**. If checking an existing export, `Lora(rank=None, path=...)` adopts the saved base rank.
4. Evaluate held-out task quality and latency before increasing rank. Rank `r` adds roughly `r × (in_features + out_features)` floating-point values per adapted projection—about twice that many bytes for FP16/BF16 factors, excluding metadata.

The examples use rank 64, not a universal optimum. Larger ranks cost more storage and compute and do not guarantee better downstream behavior. For file orientation and external-engine scaling, continue to [Save, load, and correction lifecycle](#save-load-and-correction-lifecycle).


## 🧠 Go deeper: mathematics and deployment reference

### Concepts and mathematics

#### The correction being approximated

For a linear layer with weight $W\in\mathbb{R}^{d_{out}\times d_{in}}$, let $W_q$ be the dequantized packed weight and $\Delta=W-W_q$. EoRA constructs

```math
B\in\mathbb{R}^{d_{out}\times r},\qquad
A\in\mathbb{R}^{r\times d_{in}}
```

so that $BA$ approximates the important part of $\Delta$ for the observed activations. For row-vector input $X$, inference is conceptually

```math
Y=XW_q^T+(XA^T)B^T+b.
```

For calibration inputs with uncentered second moment $C=X^TX/N$ (with $N$ captured tokens), the rank-constrained target is

```math
\min_{\operatorname{rank}(BA)\le r}
\|(\Delta-BA)C^{1/2}\|_F^2
=\frac{1}{N}\|X(\Delta-BA)^T\|_F^2.
```

Here $r$ is adapter rank; the Frobenius norm sums squared matrix entries. In numerically discarded eigendirections, use the retained-spectrum approximation described below. This objective weights *observed output error*, not task labels or language-model perplexity.

Ordinary truncated SVD of $\Delta$ minimizes an unweighted weight-space error. EoRA instead scales the residual by an eigenspace transform derived from calibration inputs, emphasizing directions that those inputs exercise.

#### Activation-statistic accumulation

`eora_process_input` receives the forward-hook input tuple. It takes `input[0]`, converts it to FP32, promotes a two-dimensional input to a batch of one, and computes:

```math
C_t=\sum_{b=1}^{B_t}X_b^TX_b,
\qquad n_t=B_tS_t.
```

Here $S_t$ is the captured sequence length. The helper returns raw FP32 sums and the activation-token count; its retained `sample_size` parameter no longer scales each contribution. The processor sums device-local contributions and normalizes once:

```math
C=\frac{\sum_t C_t}{\sum_t n_t}.
```

This is an uncentered activation second moment, not mean-centered covariance. It no longer applies a batch-order-dependent scale-product recurrence.

Accumulation stays on the originating device. Each device record stores its raw total and token count. Finalization moves contributions to the target device and sums them in device type and index order before dividing by the total token count. This keeps worker arrival order from affecting floating-point rounding. Zero-token statistics raise `RuntimeError`. `merge_eora_segments` has been removed.

Within each calibration batch, EoRA flattens the token axes before forming one feature-by-feature second moment. This bounds the covariance intermediate to one matrix per update. [Covariance update](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/eora/eora.py)

Aligned `[B, S, H]` and flattened `[B*S, H]` captures apply the calibration keep mask before contributing to the Gram matrix or token count. For natively routed MoE inputs, EoRA zeroes padding at the MoE block boundary so those rows contribute nothing to the expert’s Gram matrix. The router still determines the number of expert rows. [EoRA capture hooks](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/looper/eora_processor.py)

#### Eigenspace scaling, numerical rank, and SVD

On Apple Silicon, MPS lacks FP64 support. EoRA solves the covariance eigensystem on CPU and transfers both scaling matrices back to MPS in FP32 before applying them to the weight residual. [EoRA scaling](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/eora/eora.py)

`eora_compute_lora` receives the FP32 weight residual and the accumulated scaling matrix $C$:

1. Convert $C$ to FP64 and compute $C=Q\Lambda Q^T$. Eligible small matrices use the [native CUDA or HIP eigensolver](Kernel-Backends-Reference#cuda-and-hip-linear-algebra) and other matrices use `torch.linalg.eigh`.
2. Reject non-finite eigenvalues.
3. Retain eigenvalues satisfying $\lambda_i>\lambda_{max}\tau$, with
   $\tau=\min(1,\max(1,d_{in})\,\epsilon_{FP32})$ and $\lambda_{max}$ clamped to at least zero.
4. Set the square roots and reciprocal square roots of discarded eigenvalues to zero. Negative, zero, and numerically insignificant directions are discarded; they are not inverted or shifted to an arbitrary positive floor.
5. Form $S_C=Q\sqrt{\Lambda}$ and $S_C^+=\Lambda^{-1/2}Q^T$, with discarded directions zeroed, and convert both transforms to FP32.
6. Permute the columns of $S_C$ to put the retained directions first, and apply the same permutation to the rows of $S_C^+$. Compute the reduced SVD of $\Delta S_C=U\Sigma V^T$ in that order.
7. Keep the first requested $r$ singular components and split their singular values between the factors:

```math
B=U_r\sqrt{\Sigma_r},\qquad
A=\sqrt{\Sigma_r}V_r^TS_C^+.
```

The returned factors are cast to the requested module dtype. Thus the eigensolve is FP64, while the scaled residual and SVD are FP32. A warning reports discarded eigenvalues and the cutoff when the calibration matrix is numerically rank deficient.

Putting the zeroed columns last avoids an NVPL LAPACK crash during FP32 SVD on AArch64 systems such as NVIDIA GB10. The corresponding row permutation of the pseudoinverse preserves the factorization in exact arithmetic.

If covariance has unsupported/null directions, this is a truncated pseudoinverse, not an exact inverse on the entire feature space. A requested rank beyond the available SVD dimension is sliced down by Torch; the function does not create additional independent components or pad the factors to the requested rank.

The exact factorization API is:

```python
def eora_compute_lora(
        w_wq_delta: Tensor,
        name: str,
        eigen_scaling_diag_matrix: torch.Tensor,
        rank: int,
        dtype: torch.dtype,
        device: torch.device,
) -> tuple[Tensor, Tensor]:
    ...
```

The returned order is `(A, B)`, even though the weight correction is `B @ A`.

### Adapter configuration reference

#### `Adapter`, `Lora`, and the serialized descriptor

There is no separate class named `AdapterConfig` in this revision. The adapter configuration is `QuantizeConfig.adapter`, declared as `Optional[Union[Dict[str, Any], Lora]]` with default `None`, plus the saved PEFT-compatible `LoraConfig`. Distinguish the runtime descriptor, factor tensors, and adapter JSON rather than treating them as one configuration class.

```python
class Adapter:
    def __init__(self, rank: int = None, path: str = None):
        ...

class Lora(Adapter):
    def __init__(self, rank: int, path: str = None,
                 lora_A: torch.Tensor = None, lora_B: torch.Tensor = None):
        ...
```

| `Lora` parameter | Default | Meaning |
|---|---|---|
| `rank` | Required argument | Requested generation rank or expected saved base rank. Pass `None` explicitly when loading to adopt `adapter_config.json`'s `r`. |
| `path` | `None` | Output directory during generation; existing local directory or explicitly authorized pinned Hub source during loading. Whitespace is stripped from string paths; path-like objects are converted to strings. |
| `lora_A` | `None` | Optional preloaded factor. Runtime `apply` uses `(in_features, rank)` orientation; generated/saved factors use PEFT's transposed orientation. |
| `lora_B` | `None` | Optional preloaded factor. Runtime `apply` uses `(rank, out_features)` orientation. |

`Lora.name()` returns `"lora"`; `Lora.parameter_keys()` returns `["lora_A", "lora_B"]`. `to_dict()` emits only `name`, `path`, and `rank`, not the factor tensors or remote pinning options.

The serialized form is accepted by `normalize_adapter`:

```python
adapter = {"name": "lora", "path": "./eora-adapter", "rank": 64}
model = GPTQModel.load("./llama-gptq", adapter=adapter)
```

`normalize_adapter` accepts `None`, an existing `Adapter`, or a dictionary. It copies dictionary inputs, requires a recognized `name`, and rejects non-tensor values for supplied factor fields. The registered type map contains `"lora": Lora`.

#### PEFT-compatible `LoraConfig`

`gptqmodel/adapter/peft.py` defines GPT-QModel's own dataclass, separate from `peft.LoraConfig`. It reads/writes PEFT-compatible metadata; it is not a complete implementation of every PEFT training feature. The runtime `Lora.apply` adds a two-matmul correction. File loading resolves conventional LoRA/RSLoRA alpha/rank scaling into the B factor first. Unsupported features that change adapter math are rejected as described below; `lora_dropout` remains metadata rather than a runtime dropout operation.

| Field | Type | Default | Purpose / limits |
|---|---|---|---|
| `base_model_name_or_path` | `str` | `""` | Associated base checkpoint location. |
| `r` | `int` | `8` | Saved base rank. This is not the rank-64 choice used in repository EoRA examples. |
| `target_modules` | `Optional[Union[list[str], str]]` | `None` | Exact/dotted-suffix list, full-match regex string, or `"all-linear"`; lists normalize to sets. See runtime targeting below. |
| `exclude_modules` | `Optional[Union[list[str], str]]` | `None` | Exact/dotted-suffix list or full-match regex string; an exclusion wins over a target. Lists normalize to sets. |
| `lora_alpha` | `int` | `8` | PEFT scaling metadata; EoRA writer sets it equal to `r`. |
| `lora_dropout` | `float` | `0.0` | PEFT dropout metadata. |
| `fan_in_fan_out` | `bool` | `False` | PEFT layout metadata. |
| `bias` | `Literal["none", "all", "lora_only"]` | `"none"` | Only `"none"` is supported; other values raise. |
| `use_rslora` | `bool` | `False` | PEFT rank-stabilized scaling option; restrictions below. |
| `modules_to_save` | `Optional[list[str]]` | `None` | Nonempty values raise; additional saved modules are unsupported. |
| `init_lora_weights` | `bool` or initialization literal | `True` | Declared literals: `"gaussian"`, `"eva"`, `"olora"`, `"pissa"`, `"pissa_niter_[number of iters]"`, `"loftq"`; some combinations are rejected below. |
| `layers_to_transform` | `Optional[Union[list[int], int]]` | `None` | Layer indices; cannot accompany regex `target_modules`. |
| `layers_pattern` | `Optional[Union[list[str], str]]` | `None` | Layer-name pattern; requires `layers_to_transform` to be set (layer index `0` is valid metadata) and cannot accompany regex `target_modules`. |
| `rank_pattern` | `Optional[dict]` | `{}` (new dictionary) | Per-module rank overrides. |
| `alpha_pattern` | `Optional[dict]` | `{}` (new dictionary) | PEFT per-module alpha metadata. |
| `megatron_config` | `Optional[dict]` | `None` | Megatron metadata. |
| `megatron_core` | `Optional[str]` | `"megatron.core"` | Megatron core module name. |
| `loftq_config` | `Union[Any, dict]` | `{}` (new dictionary) | Nonempty values are rejected. |
| `eva_config` | `Optional[Any]` | `None` | Must agree with `init_lora_weights="eva"`; not an EoRA generation control. |
| `use_dora` | `bool` | `False` | `True` raises regardless of Megatron settings; DoRA is unsupported. |
| `layer_replication` | `Optional[list[tuple[int, int]]]` | `None` | Nonempty values raise. |
| `lora_bias` | `bool` | `False` | `True` is rejected. |
| `task_type` | `Optional[str]` | `"CAUSAL_LM"` | Task metadata. |
| `peft_type` | `Optional[str]` | `"LORA"` | File loading accepts only `"LORA"` (case-insensitive); an omitted or null value defaults to LoRA. |
| `auto_mapping` | `Optional[dict]` | `None` | Base-model mapping metadata. |

Additional constructor validation:

- `init_lora_weights="loftq"` is rejected even with an empty `loftq_config`.
- `init_lora_weights="eva"` without `eva_config`, or an `eva_config` with another initialization choice, is rejected.
- `use_rslora` combined with nonempty rank/alpha patterns and PiSSA or OLoRA initialization is rejected.
- String `target_modules` cannot be combined with `layers_to_transform` or `layers_pattern`.

`to_dict()` removes `None` and empty list/dictionary values, converts sets to lists, and leaves ordinary scalar values. `save_pretrained(save_dir)` creates the directory and writes `adapter_config.json`. Before filtering unknown and empty fields, `from_pretrained` rejects a declared non-LoRA `peft_type` and enabled `use_qalora`, `alora_invocation_tokens`, `target_parameters`, `corda_config`, `use_corda`, or `trainable_token_indices` options. Other unknown fields, including newer metadata keys, are warned about and ignored. Weight loading also rejects recognized non-LoRA tensor layouts (such as IA3, LoHa, LoKr, and AdaLoRA), DoRA magnitude vectors, `.modules_to_save.` tensors, `.trainable_tokens_delta` tensors, and adapter bias tensors, even if the JSON omitted their type or feature flags. For trained-token adapters, fold those deltas into the dense base model before using a supported plain-LoRA adapter; the runtime does not silently drop them.

The file-loading signature is:

```python
@classmethod
def from_pretrained(
    cls,
    path: str,
    filename: str,
    *,
    allow_remote: bool = False,
    revision: Optional[str] = None,
):
    ...
```

The minimal runtime honors conventional LoRA and RSLoRA alpha/rank scaling, including per-module rank/alpha patterns. It does not implement every PEFT feature merely because its configuration accepts the metadata; use the PEFT path below for unsupported wrapper/training behavior.

### Save, load, and correction lifecycle

Standalone EoRA generation now disables `auto_dtype_cast="auto_nf12"` for that pass (with a warning), because it rewrites dense native weights using `w - wq` and `wq + BA`. This does not change the saved adapter format/dtype or the quantized checkpoint. The dequantization pass also honors the checkpoint's dynamic exclusions instead of looking up quantized weights for modules that were saved dense. Ordinary EoRA capture can resolve the device from a packed AUTO_NF12 source without assuming it has a `.weight` attribute.

#### File format and tensor orientation

| Artifact | Contents |
|---|---|
| `adapter_model.safetensors` | EoRA factor tensors; metadata includes `{"format": "pt"}`. |
| `adapter_config.json` | `LoraConfig` metadata, base rank/alpha, target-module names, and dynamic rank patterns. |
| Base quantized checkpoint | Packed weights and its quantization configuration; adapter descriptor is separate metadata, not the factors themselves. |

The writer preserves canonical, case-sensitive module keys and uses:

```text
base_model.model.<module_key>.lora_A.weight
base_model.model.<module_key>.lora_B.weight
```

Saved `A` has shape `(rank, in_features)` and saved `B` has shape `(out_features, rank)`. Runtime loading transposes both to the matrix orientation used by `x @ lora_A @ lora_B`.

`eora_save` constructs `LoraConfig` with `r=quantize_config.adapter.rank`, `lora_alpha=r`, and collected terminal module names as `target_modules`. It derives `rank_pattern` from the ranks actually produced in `lora_results`, emitting one escaped full module name for each non-base rank rather than copying dynamic regex rules. Each trained rank must still agree with the current first-match `dynamic_get` result; an excluded module or stale rank raises. Modules at the base rank need no entry. This preserves prefix rules and shadowed overrides under PEFT's different pattern semantics. Matching the base alpha and rank gives unit conventional LoRA scaling for modules using the base rank; the EoRA factors already encode the required correction.

For dynamically overridden ranks, the writer mirrors `rank_pattern` into `alpha_pattern`, keeping each module's effective alpha/rank ratio at one. Older variable-rank exports without matching alpha patterns can acquire non-unit scaling under both current GPT-QModel and PEFT; verify or regenerate their metadata rather than assuming format compatibility guarantees identical outputs.

#### Saving

`EoraProcessor.finalize` attaches generated adapter tensors as `model.lora_results`. The model writer's `save_quantized` path calls `eora_save`, selecting an explicit `eora_path` override when provided, otherwise `quantize_config.adapter.path`. Both the model output directory and the explicit `eora_path` accept strings or `pathlib.Path` objects. The writer serializes the model directory as text in `adapter_config.json`'s `base_model_name_or_path`. Saving retains the tensors on the model so later saves can export the same adapter again.

Supply a real output directory. Historical example comments mentioning a default `lora.safetensors` do not describe the current directory-based writer. The two current standard filenames are the ones listed above.

#### Runtime loading

Adapter attachment honors `target_modules` and `exclude_modules`, independently of which modules the base checkpoint quantizes. A string target is matched with `re.fullmatch`; list/set entries match an exact name or dotted suffix (`q_proj` does not match `my_q_proj`), while entries beginning `re:` use full-match regexes. `"all-linear"` selects offered linear modules; exclusions take precedence. Without target metadata, the historical unrestricted targeting remains.

File-backed LoRA accepts PEFT projection aliases when the bundled model registers a canonical name, such as `q_proj` and `v_proj` for native `q` and `v`. Both A and B tensors must match the full key or a dotted suffix of the key, including when the export uses a prefix such as `base_model.model.`. [Adapter lookup](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/adapter/adapter.py) · [Projection alias resolution](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/adapter/targeting.py)

Only selected modules with both A/B tensors receive an adapter. If normal targeting misses a mixed-case module, GPT-QModel also tries its lowercase name for legacy EoRA exports, but only attaches it if a matching A/B pair exists. A selected module with missing weights is warned about and skipped, so a partial `q_proj`/`v_proj` adapter need not contain tensors for every quantized layer. Separate file-backed adapters also attach to eligible materialized dense `nn.Linear` and Transformers `Conv1D` modules, including an unquantized `lm_head` or dynamic exclusion, through a forward hook. Backend-specific adapter restrictions still apply to quantized modules.

The native adapter loader rejects PEFT embedding factors (`lora_embedding_A` and `lora_embedding_B`) instead of silently omitting the embedding update. Use a PEFT-managed workflow for that adapter, merge the update into the original dense base before quantization, or use an adapter that does not target embeddings.

`Lora.post_init(weight_key, device, ..., dtype=None)`:

1. Resolves the selected adapter source and validates remote pinning if present.
2. Loads `LoraConfig` and the safetensors file. Remote cache entries are keyed by path, revision, and digest. Unpinned local entries also track the config and weights files' timestamps and sizes, so a rewritten adapter does not reuse stale tensors.
3. Adopts the saved base rank when `rank is None`; an explicitly supplied different base rank raises an error.
4. Finds A/B keys by canonical module-key suffix and transposes their tensors; legacy lowercased exports have a fallback.
5. Records consumed keys separately without deleting source tensors, so partial loads do not damage a later load; the cache entry is released once all its weights have been consumed.
6. Resolves `rank_pattern` and `alpha_pattern` independently using PEFT's case-sensitive suffix-regex rule. The first case-sensitive match in declaration order wins. Only if none match does GPT-QModel try the legacy case-insensitive fallback for a lowercase pattern or lowercase module name, without rewriting pattern text or regex escapes.
7. Moves the factors to the module device. The loader warns about stored dtypes outside FP16 and BF16. With a `dtype` hint it casts both factors to that dtype and locks it. Without a hint, FP64 factors are narrowed to FP32, and `model.optimize()` or the first eager forward sets the lock.
8. Validates positive rank/alpha and computes alpha/rank, or alpha/sqrt(rank) for `use_rslora=True`. It folds the scale into a private B-factor clone only if the result stays finite and preserves nonzero elements in B's storage dtype and the hinted activation dtype. Without a hint it uses FP16 as the second check. When folding would overflow or round a nonzero element to zero, the runtime applies the scale after both matmuls, in PEFT's order. Positive real alpha-pattern values are accepted. See the [adapter implementation](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/adapter/adapter.py).

When both `lora_A` and `lora_B` are supplied to `post_init`, the caller supplies tensors in runtime orientation with compatible shapes and devices. An explicit `dtype` casts and locks both factors before assignment. Direct factors bypass file loading, transposition, rank checks, and file-based scaling.

Dense `nn.Linear` and Transformers `Conv1D` attachments pass the weight dtype as the hint. For quantized linears, `model.optimize()` aligns and locks the factors to the model's dtype before tracing. In eager execution, the first forward aligns them to the activation dtype if they are still unlocked. A later dtype mismatch raises `RuntimeError`. The factors can still move to the input device while keeping their dtype. If you call `torch.compile` directly and the factors need a dtype cast, run an eager forward at the target dtype before tracing. See the [LoRA forward dtype contract](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/adapter-forward-dtype.md).

Direct `post_init` calls still assert when A/B tensors are missing. Ordinary module attachment performs the selection and weight checks above first. `Lora.apply` disables ambient autocast for `(x @ lora_A) @ lora_B` and the separate scale multiplication so the adapter update uses the activation dtype. The function returns a **new tensor** containing the base output plus the update, preserving base and adapter gradient paths without writing in place. Broadcasting that would expand the base output shape raises an error. The `optimize` hook is currently a no-op. [Adapter implementation](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/adapter/adapter.py) · [Runtime composition flow](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/lora-runtime-output.md)

`path` must identify a directory/source, not a direct `.safetensors` file. An explicit local directory is the simplest deployment option:

```python
model = GPTQModel.load(
    "./llama-gptq",
    adapter=Lora(rank=None, path="./llama-eora"),
)
```

#### Checkpoint-relative manifests versus explicit external adapters

Adapter paths obtained from quantization metadata are treated as untrusted **checkpoint-relative directory paths**. They must already exist inside the checkpoint directory. Absolute paths, traversal, backslashes, drive prefixes, and symlinked directory components are rejected. The two standard files cannot link outside checkpoint storage, apart from the narrow allowance for the same Hugging Face repository cache's normal snapshot-to-blob links.

For an adapter outside the checkpoint, pass `adapter=` explicitly. Remote authorization flags supplied without an explicit adapter are rejected; checkpoint metadata cannot authorize a download. A saved external or absolute path is therefore not a portable automatic-loading manifest. Arrange checkpoint-relative files/metadata deliberately or load the external adapter explicitly.

#### Remote adapters: explicit opt-in and immutable pinning

| Load option | Default | Required behavior |
|---|---|---|
| `adapter` | `None` | Must be explicitly supplied for remote loading. |
| `allow_remote_adapter` | `False` | Must be `True` to authorize a remote adapter. |
| `adapter_revision` | `None` | Exactly 40 hexadecimal characters: immutable Hub commit. |
| `adapter_sha256` | `None` | Exactly 64 hexadecimal characters: SHA-256 of `adapter_model.safetensors`. |

```python
model = GPTQModel.load(
    "./llama-gptq",
    adapter=Lora(rank=None, path="organization/adapter-repository"),
    allow_remote_adapter=True,
    adapter_revision=verified_commit_sha,  # 40 hexadecimal characters
    adapter_sha256=verified_weights_sha256,  # 64 hexadecimal characters
)
```

Obtain the expected digest and revision from a trusted source. The digest covers the weights file; `adapter_config.json` is loaded from the same pinned revision. Supplying only one pin is rejected. Remote options cannot be used with a local adapter directory.

The resolver supports a Hub repository ID, a nested adapter folder after the repository ID, or an HTTPS Hugging Face blob URL on `huggingface.co`/`hf.co`. URL revisions must equal the explicit revision. Arbitrary HTTP hosts and mutable revision names are not accepted. Remote path segments reject empty, `.`/`..`, backslashes, null characters, and drive fragments.

Older repository README examples that load a Hub adapter solely by `Lora(path="repo", ...)` need these explicit authorization and pinning options at this revision.

#### What “fusing” or “merging” means here

| Operation | Behavior |
|---|---|
| Correction during calibration replay | `EoraProcessor.process` temporarily sets a floating-point module weight to `Wq + B @ A` so subsequent calibration sees the corrected output. It retains the uncorrected `wq` separately and stores A/B for export. |
| Runtime adapter addition | The quantized projection and low-rank correction are evaluated separately; packed base weights remain packed. |
| Dense LoRA merge | Add the correction to a dense floating-point base. This is not the same operation as writing into packed integer weights. |
| PEFT `merge_and_unload()` on packed GPTQ/AWQ | Unsupported by the documented PEFT wrappers: GPTQ raises `ValueError`; AWQ raises `NotImplementedError`. |

Temporary corrected dense weights inside calibration do not mean the deployed packed checkpoint has absorbed the adapter. For a standalone merged checkpoint, the documented PEFT workflow merges into the **original floating-point model**, saves it, and quantizes that merged model again. Requantization can introduce new error; it is not bitwise equivalent to retaining the original quantized base plus its separately evaluated adapter.

### Processor and package internals

`gptqmodel/eora/__init__.py` re-exports `eora.py`. The package's computational functions are:

| Function | Role |
|---|---|
| `eora_process_input(input, name, sample_size, device)` | Return `(batch_count, raw FP32 contribution, token_count)`. |
| `eora_compute_lora(w_wq_delta, name, eigen_scaling_diag_matrix, rank, dtype, device)` | Return `(A, B)` from eigenspace-weighted residual SVD. |

The accumulation APIs are:

```python
def eora_process_input(
        input: Tensor,
        name: str,
        sample_size: int,
        device: torch.device,
) -> tuple[int, torch.Tensor, int]:
    ...
```

Despite the `input: Tensor` annotation, the processor passes the forward-hook input tuple; the function indexes `input[0]`. Supply compatible three-dimensional activation data (or two-dimensional data that the helper promotes to three dimensions). `sample_size` remains in the signature but does not normalize contributions; the processor performs the single final token-count normalization.

`EoraProcessor` is registered/logged as `"eora"`. Its lifecycle is:

1. Record calibration-batch count and initialize per-module/per-device accumulators.
2. Copy the configured `Lora`, apply dynamic rank overrides, and skip dynamically excluded modules.
3. Collect forward-hook statistics, retaining matrix accumulation on each originating device.
4. Merge segments for one module and consume its FP32 `w_wq_diff` from the preceding quantization/dequantization processor.
5. Compute A/B, update the floating-point module to its corrected replay weight, and retain the base `wq` separately. Tensor-parallel padding metadata is used to trim replay weights back to the original columns.
6. Store generated A/B on CPU under `module.state["adapter"]`; finalize each module into the processor result map.
7. Release accumulation maps and attach `lora_results` to the model for the writer.

When AWQ generates EoRA in the same run, it preserves a separate copy of its scaled, fake-quantized weights for the packer. The packed base therefore matches the weights used to calculate the adapter correction, even if replay reloads the original dense weights. [AWQ processor](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/looper/awq_processor.py)

The processor requires collected statistics before processing. Its continuation-state serializer records rank, path, and tensors explicitly rather than pickling adapter instances or runtime kernels. It raises the Torch Dynamo cache-size limit to at least `64` during initialization.

In normal quantization, `models/base.py` appends `EoraProcessor` after the selected quantization processor when a `Lora` adapter is requested. In post-quantization generation, a `DequantizeProcessor` first makes the quantized residual available, followed by `EoraProcessor`; configured preprocessors may run before those stages. This ordering is why EoRA needs the matching original model rather than only a low-bit checkpoint.

#### Device and precision requirements

| Area | Requirement / behavior |
|---|---|
| Factorization | Torch backend must support FP64 `eigh` and FP32 reduced SVD on the selected device; there is no native MLX implementation in `gptqmodel/eora/`. |
| ROCm | Before Torch 2.10, the code temporarily selects the `magma` preferred linear-algebra backend and restores it after successful factorization. Torch 2.10+ skips that workaround. |
| Processor replay weights | The implementation asserts corrected weights are FP16 or BF16. Factors are generated in the module dtype. |
| Runtime | Select a quantized linear backend that advertises `Lora` support. The adapter does not make unsupported base formats/backends compatible. |
| Metadata/files | JSON configuration, `safetensors` tensor storage, PCRE rank-pattern matching, and Hub resolution for authorized remote sources. |

Torch GPTQ, Torch AWQ, Marlin, and the Paro Torch/Triton runtime classes declare `Lora` support at this revision. Their hardware and dtype requirements still apply independently; consult [Kernel backends reference](Kernel-Backends-Reference). In Paro, the adapter receives the original, unrotated input.

The scaling matrix is quadratic in input width, and its eigendecomposition plus the residual SVD can dominate generation memory/time. EoRA avoids an optimizer loop, not linear-algebra cost. Calibration sequence lengths and per-module widths still matter.

### PEFT training and loading

EoRA's generated adapter and a gradient-trained PEFT LoRA share a file convention, but they are different workflows. `docs/peft.md` documents training on a frozen GPTQ/AWQ base using Transformers and PEFT.

```bash
pip install "gptqmodel[hf]" peft accelerate
```

The documented integration requires `optimum>=2.3.0` and a current PEFT release. Transformers' `Trainer` uses Accelerate for training. See [PEFT training and adapter interchange](HuggingFace-Integration#peft-lora-training-and-adapter-interchange).

The historical FSDP recipe records validation with PEFT `0.21.3.dev0`, Optimum `2.3.0`, Transformers `5.20.2`, and Torch `2.14`. Use a compatible Torch build because the current [runtime safety gate](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/torch-runtime-safety-gate.md) rejects Torch 2.14.

#### Select a trainable backend

| Base quantization | Transformers-facing backend |
|---|---|
| GPTQ | `"gptq_torch"` |
| AWQ | `"torch_awq"` (alias for GPT-QModel's `AWQ_TORCH`) |

The PEFT training recipe must not use ordinary inference-only kernels that do not propagate gradients through the quantized layer.

```python
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM

config = AutoConfig.from_pretrained(quant_path)
method = config.quantization_config["quant_method"]
config.quantization_config["backend"] = {
    "gptq": "gptq_torch", "awq": "torch_awq",
}[method]
base = AutoModelForCausalLM.from_pretrained(
    quant_path, config=config,
)
model = get_peft_model(
    base,
    LoraConfig(
        r=16, lora_alpha=32,
        target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM",
    ),
)
# Run the training loop, then save only the adapter.
model.save_pretrained(adapter_path)
```

For PEFT-managed inference, including its scaling and wrapper behavior:

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained(quant_path)
model = PeftModel.from_pretrained(base, adapter_path)
```

For merging, load the original dense base instead, attach the adapter with PEFT, call `merge_and_unload()`, save the dense checkpoint, then quantize it using the normal workflow. Do not call merge on the packed GPTQ/AWQ base.

#### FSDP recipe

The checked-in `docs/peft/fsdp_config.yaml` uses one machine, four processes, BF16 mixed precision, full sharding, transformer-based wrapping, CPU-RAM-efficient loading, synchronized module states, no parameter offload, and `fsdp_use_orig_params: false`. The documentation records validation on four RTX 4090 GPUs with an 8B GPTQ Llama checkpoint.

Use PEFT's `examples/sft` dependencies and script, plus the documented integration changes:

- Set the GPTQ backend to `gptq_torch` before loading the base.
- Set `trainer.accelerator.state.fsdp_plugin.auto_wrap_policy` using `peft.utils.other.fsdp_auto_wrap_policy(trainer.model)` after creating `SFTTrainer` and before training.
- At save time request `FULL_STATE_DICT`, gather the full state, and on the world-process-zero rank select LoRA A/B tensors, move them to contiguous CPU storage, and replace `.default.weight` with `.weight` before writing `adapter_model.safetensors`.
- Keep `--use_4bit_quantization False` for an already GPTQ-quantized checkpoint: that flag enables a different bitsandbytes QLoRA path.

The exact launch recipe and save snippet are maintained in [`docs/peft.md`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/peft.md). Lower sequence length when memory is limited; the documented recipe uses batch size one per GPU.

### Repository examples and evaluation

| File under `docs/eora/` | Role / actual choices |
|---|---|
| `README.md` | Overview, task-specific calibration motivation, generation/inference/evaluation examples, and paper reference. |
| `eora_generation.py` | Quantization plus EoRA. CLI defaults: bits `4`, group size `128`, rank `64`. Always uses C4 for base quantization; EoRA can use C4 or MMLU. Sets forward batch size `1`, `desc_act=True`, and concatenation size `0`. |
| `post_quant_eora_generation.py` | Calls `GPTQModel.adapter.generate`; positional dataset choices are `c4`, `arc`, `mmlu`. Explicitly supply quantized checkpoint, adapter output path, and rank. |
| `eora_load_and_inference.py` | Loads an explicit adapter using `BACKEND.TORCH` and generates a short completion; requires the adapter argument. |
| `eora_calibration_data_construction.py` | C4 text and task-plus-general calibration constructors. |
| `evaluation.py` | Compares a base or adapter-equipped checkpoint on ARC Challenge and/or MMLU; imports checkout tooling from `tests.eval`. |

`construct_c4()` selects 1,024 texts from the named English C4 training shard and forces redownload. `construct_ARC()` builds question/answer text from 1,024 ARC-Easy and 1,024 ARC-Challenge training examples, then appends 1,024 C4 texts. `construct_mmlu()` formats the MMLU validation split with answer letters and appends 1,024 C4 texts. These are example sampling policies, not mandatory EoRA defaults or unbiased held-out evaluation sets.

The factorization docstring recommends mixing general and downstream-task input when expanding calibration. Avoid using evaluation answers as calibration data for the same benchmark you intend to report as held-out accuracy.

Example post-quantization command from the checkout:

```bash
python docs/eora/post_quant_eora_generation.py meta-llama/Llama-3.2-3B c4 \
  --quantized_model ./existing-gptq-base \
  --eora_save_path ./post-quant-eora \
  --eora_rank 64
```

Run paired evaluations with otherwise identical settings:

```bash
python docs/eora/evaluation.py --quantized_model ./existing-gptq-base --eval_task all
python docs/eora/evaluation.py --quantized_model ./existing-gptq-base \
  --eora_save_path ./post-quant-eora --eora_rank 64 --eval_task all
```

The evaluation script's task choices are `"mmlu"`, `"arc"`, and `"all"` (default); `"arc"` evaluates `arc_challenge`. It passes the adapter when a path is supplied and `adapter=None` otherwise. Use a base checkpoint without an adapter descriptor for the unadapted baseline: `adapter=None` does not disable an adapter that the loader discovers in checkpoint metadata. Use [Evaluation](Evaluation) for broader evaluation setup and methodology.

### Pitfalls and edge cases

- EoRA needs the original and quantized weights' **difference**. An unrelated floating-point checkpoint is not a valid substitute.
- Post-hoc generation is tied to the GPTQ Torch module discovery path at this revision; adapter application support on another backend does not imply post-hoc generation support for that backend.
- Covariance rank can be much lower than feature width, especially with limited calibration. The implementation discards numerically insignificant directions instead of amplifying them with an unstable inverse.
- Rank is not a percentage and not a quantization group size. It changes the size of floating-point A/B factors and their runtime cost.
- Choose a rank compatible with module dimensions. Oversized ranks do not create additional components, and saved metadata can then misrepresent effective tensor rank.
- When loading, omit rank checking by explicitly passing `rank=None`, or supply the saved **base** rank; dynamic rank overrides are applied afterward.
- Generated/saved A/B orientation differs from runtime orientation. Do not pass saved matrices directly to runtime `apply` without the transpose performed by normal loading.
- EoRA export uses base `lora_alpha=r`, exact per-module trained ranks, and matching alpha patterns for unit correction scale. The runtime supports LoRA/RSLoRA scaling; unsupported DoRA, trained biases, saved extra modules, and layer replication raise rather than silently running as plain LoRA. Runtime dropout is not implemented.
- Saving consumes `lora_results`; do not assume a second adapter export from the same consumed result state will work.
- Supply a directory, not `adapter_model.safetensors`, as `Lora.path`.
- Explicit external adapters and checkpoint-relative manifests have different trust/path rules. Do not disable those restrictions to make a stale path load.
- Remote loading needs caller opt-in, immutable revision, and weights digest. `trust_remote_code` is not remote-adapter authorization.
- Temporary replay fusion is not packed-weight merging. Keep the adapter with the deployed checkpoint unless you deliberately merge into a dense base and requantize.

### Source files

Paths are relative to the [repository](https://github.com/ModelCloud/GPTQModel/tree/0df23ef0a7cea28d2ed2682f92708077970a28e4):

- [`gptqmodel/eora/__init__.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/eora/__init__.py) — package exports.
- [`gptqmodel/eora/eora.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/eora/eora.py) — raw token-counted statistics and eigen/SVD factorization.
- [`gptqmodel/looper/eora_processor.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/looper/eora_processor.py) — calibration hooks, dynamic rank, correction installation.
- [`gptqmodel/looper/dequantize_processor.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/looper/dequantize_processor.py) — post-quantization residual preparation.
- [`gptqmodel/adapter/adapter.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/adapter/adapter.py) — adapter interface, `Lora`, cache, normalization/loading.
- [`gptqmodel/adapter/targeting.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/adapter/targeting.py) — PEFT target/exclusion matching; `gptqmodel/utils/model.py` attaches eligible dense-module adapters.
- [`gptqmodel/adapter/peft.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/adapter/peft.py) — PEFT-compatible metadata and JSON I/O.
- [`gptqmodel/adapter/remote.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/adapter/remote.py) — checkpoint path confinement, pinning, downloads, digest validation.
- [`gptqmodel/quantization/config.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/config.py) — adapter field and dynamic rank-pattern extraction.
- [`gptqmodel/models/auto.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/models/auto.py) — public post-quantization adapter-generation API.
- [`gptqmodel/models/base.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/models/base.py) — processor ordering and generation loop.
- [`gptqmodel/models/loader.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/models/loader.py) — explicit versus manifest adapter selection.
- [`gptqmodel/models/writer.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/models/writer.py) — EoRA factors/config saving.
- [`gptqmodel/nn_modules/qlinear/torch.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/nn_modules/qlinear/torch.py), `torch_awq.py`, `marlin.py` — adapter-capable runtimes.
- [`gptqmodel/nn_modules/qlinear/paro.py`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/nn_modules/qlinear/paro.py), `paro_triton.py` — original-input Paro adapter application.
- [`docs/eora/README.md`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/eora/README.md) and its five Python example files listed above — calibration, generation, inference, evaluation.
- [`docs/peft.md`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/peft.md) — PEFT training/loading/merge and FSDP integration recipe.
- [`docs/peft/fsdp_config.yaml`](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/peft/fsdp_config.yaml) — four-process FSDP configuration.

### See also

- [GPTQ](GPTQ)
- [AWQ](AWQ)
- [Paro](ParoQuant)
- [QuantizeConfig reference](QuantizeConfig-Reference)
- [Quantization lifecycle](Quantization-Lifecycle)
- [Looper processors](Looper-Processors)
- [Loading and inference](Loading-and-Inference)
- [Kernel backends reference](Kernel-Backends-Reference)
- [Hugging Face integration](HuggingFace-Integration)
- [Evaluation](Evaluation)
- [packing formats and compatibility](Packing-Formats-and-Compatibility)
- [Troubleshooting and FAQ](Troubleshooting-and-FAQ)
