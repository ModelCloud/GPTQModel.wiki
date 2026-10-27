# GSQ (Gumbel-Softmax refinement and staged training)

<!-- navigation:start -->
[Documentation home](Home) · [Quickstart](Installation-and-Quickstart) · [Lifecycle](Quantization-Lifecycle)

<details>
<summary>On this page</summary>

- [Overview](#overview)
- [Workflow at a glance](#workflow-at-a-glance)
- [Concepts](#concepts)
- [Local scalar refinement](#local-scalar-refinement)
- [Per-method adapter constraints](#per-method-adapter-constraints)
- [Staged Llama block training](#staged-llama-block-training)
- [Configuration reference](#configuration-reference)
- [Serialization, diagnostics, and saved metadata](#serialization-diagnostics-and-saved-metadata)
- [Paper reproduction scripts and measured results](#paper-reproduction-scripts-and-measured-results)
- [Pitfalls and edge cases](#pitfalls-and-edge-cases)
- [Source files](#source-files)
- [See also](#see-also)

</details>
<!-- navigation:end -->

## Overview

GSQ adapts the Gumbel-Softmax quantization ideas from the [IST-DASLab GSQ paper](https://arxiv.org/abs/2604.18556) (Dadgarnia et al.) and its [reference implementation](https://github.com/IST-DASLab/GSQ) into two opt-in features that run during quantization:

* **Local scalar refinement** (`GSQConfig`): after a supported method's ordinary quantizer produces an initial quantized layer, candidate code assignments are sampled through a Gumbel-Softmax relaxation and scored against a method-specific local reconstruction objective. The initializer is retained unless a hard, export-aware candidate improves that objective.
* **Staged block training** (`GSQTrainingConfig`): for a materialized dense Llama model, decoder blocks are trained in reconstruction stages and each block is packed through an existing GPTQ or AWQ checkpoint format before the next block's inputs are captured.

GSQ is **not a new runtime format**: every path saves each method's existing scales, zero points, packing, and checkpoint layout. External runtimes and training integrations keep supporting only the formats they already accept. Both options are off by default, both increase quantization time, and both are experimental adaptations: the paper's reported quality gains do not transfer automatically to either path. Measure downstream quality on your own workload before adopting GSQ broadly.

This page documents source revision [`c1976918cfe3703fbcf6d1ce2440a82b26394375`](https://github.com/ModelCloud/GPTQModel/tree/c1976918cfe3703fbcf6d1ce2440a82b26394375). Constraint details are version-dependent; use the source matching your installed GPTQModel version.

<!-- workflow:start -->
## Workflow at a glance

![Refine or retrain code assignments inside existing formats. Two opt-in paths: per-linear scalar refinement and staged Llama block training.](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/gsq.svg)

**Reading the diagram:** The two lanes are alternatives selected by different config fields; `gsq` refines per-linear outputs of an existing quantizer, while `gsq_training` replaces the ordinary quantize loop for a dense Llama model. Both lanes end at the base method's existing checkpoint format.

<details>
<summary>Text version of the workflow</summary>

- **Local scalar refinement:** Calibrate and solve with the base method → Sample hard code candidates via Gumbel-Softmax → Keep improved codes → Pack as usual.
- **Staged Llama block training:** Load a materialized dense Llama → Train each block's stages (Q/K, then V/O, then MLP) → Pack each block through GPTQ or AWQ → Save config and run metadata.

</details>

[Open full-size SVG](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/gsq.svg)
<!-- workflow:end -->

## Concepts

### What the two paths change

`gsq` and `gsq_training` are mutually exclusive on one config: validation raises when both are enabled. Local refinement still runs the base quantizer first and then perturbs the resulting hard assignments, so the base method's solve remains the initializer. Staged training is a separate loop inside `quantize()` — it dispatches before the ordinary looper pipeline, so ordinary processors (rotation, smoothing, GPTAQ, FOEM, adapters, preprocessors) are not silently applied on that path.

### Local objective, not end-to-end training

Per-linear refinement optimizes each calibrated `nn.Linear` independently against its captured calibration statistics — a calibration Hessian for GPTQ, captured moments for QQQ, native weight-only or calibration-aware objectives for FP8. It is not the paper's full block-training schedule and not a claim that downstream perplexity improves; it changes only the stored hard codes (and optionally stored scales where `learn_scales` is allowed).

### Module selection

`GSQConfig.modules` is an optional tuple of regular expressions matched with `pcre.search` against the module's full name; a `None` value refines every eligible module. On the GPTQ processor path a `dynamic` override can also set `gsq` per module pattern (see [QuantizeConfig reference](QuantizeConfig-Reference#dynamic-per-layer-overrides)):

```python
dynamic={
    r".*self_attn\.(q_proj|k_proj)$": {"gsq": {"enabled": True, "steps": 50}},
    r"-:lm_head": {},                      # excluded entirely
}
```

## Local scalar refinement

Enable it on the method's config. Every method accepts either a `GSQConfig` or a dictionary:

```python
from gptqmodel.quantization import GSQConfig, QuantizeConfig

quant_config = QuantizeConfig(
    bits=4,
    group_size=128,
    gsq=GSQConfig(enabled=True, steps=100, candidates=16, learn_scales=False),
)
```

For GPTQ, local GSQ applies to calibrated `nn.Linear` layers in the scalar `FORMAT.GPTQ`, `FORMAT.GPTQ_V2`, and `FORMAT.GPTQ_P` exports, at 2–8 bits and all GPTQ group sizes. The GPTQ path requires calibration activations and rejects tensor-parallel padded projections; when the data-independent fallback policy triggers, refinement is skipped and `gsq_diagnostics` records `{"status": "skipped", "reason": "data_independent_fallback"}`.

`max_candidate_bytes` bounds the code-candidate bank per output-row chunk (64 MiB by default); the optimizer and temporary tensors need additional memory beyond that bound. `learn_scales=True` tunes stored scales where the method supports it — currently the GPTQ/AWQ affine paths; QQQ, FP8, and ParoQuant validation rejects it.

## Per-method adapter constraints

| Config | Where refinement applies | Validation constraints when `gsq.enabled` |
| --- | --- | --- |
| `GPTQConfig` | Calibrated `nn.Linear` layers | `format` in GPTQ, GPTQ_V2, GPTQ_P; `mock_quantization` off; no `gptaq`/`foem`. |
| `AWQConfig` | AWQ scalar export | `format` in GEMM, GEMV, GEMV_FAST, LLM_AWQ; `bits` must be 4; non-GEMM formats also require `group_size` in -1, 32, 64, 128. |
| `RTNConfig` | Scalar GPTQ or AWQ export | `format` in GPTQ, GPTQ_V2, GEMM, GEMV, GEMV_FAST, LLM_AWQ; AWQ-family formats require `bits` 4. |
| `QQQConfig` | QQQ packing | `format` must be FORMAT.QQQ and `learn_scales` must stay `False`. Staged `gsq_training` is unsupported. Non-`nn.Linear` or TP-padded modules skip refinement. |
| `FP8Config` | FP8 weight export | `learn_scales` unsupported (fixed inverse scales required); `float8_e8m0fnu` is rejected — GSQ needs finite E4M3/E5M2 weight storage. `gsq_calibration=True` requires enabled GSQ and `weight_scale_method` row or block, and runs the calibration-aware looper path instead of the weight-only lifecycle. |
| `ParoConfig` | 4-bit module-scope optimization | `bits` 4, `opt_scope` `"module"`, and `opt_train_on_noisy_inputs` `False`. |

Each adapter keeps its method's native scales, zero points, packing, and format constraints; refinement records `gsq_diagnostics` (objective value before/after, or a skip reason) into the module state for writer-side provenance.

## Staged Llama block training

`gsq_training` selects a staged reconstruction recipe instead of the ordinary loop. On `GPTQConfig` the initializer must be `"gptq"` or `"rtn"`; on `AWQConfig` pass `{"initializer": "awq"}` (the dict form fills it in automatically) and export must be 4-bit GEMM.

```python
from gptqmodel.quantization import AWQConfig, FORMAT, GPTQConfig, GSQTrainingConfig

training = GSQTrainingConfig(enabled=True, epochs=20, qk_steps=2000)

gptq_config = GPTQConfig(
    bits=4, group_size=128, format=FORMAT.GPTQ_V2,
    act_group_aware=False, offload_to_disk=False,
    gsq_training=training,
)

awq_config = AWQConfig(
    bits=4, group_size=128, format=FORMAT.GEMM,
    gsq_training={"enabled": True, "epochs": 20, "qk_steps": 2000},
)
```

The public staged path — `quantize_llama_gsq_public` for `METHOD.GPTQ` — enforces all of the following at this revision:

* A fully materialized, unquantized dense Llama in eval mode on **one** CPU or CUDA device, with `attn_implementation="eager"`.
* Symmetric W2/W3/W4 GPTQ scalar export (`format` GPTQ or GPTQ_V2) with `desc_act` and `act_group_aware` off, or AWQ W4 GEMM export using AWQ's scaled weights, integer zero points, and packer.
* `pack_dtype` int32 and the Torch packing backend (`AUTO`/`GPTQ_TORCH`).
* No `dynamic`, `rotation`, `adapter`, `gptaq`, `foem`, `mock_quantization`, `static_groups`, `adjacent_model`, `adaptive_clipping`, `lm_head`, `preprocessors`, `smoother`, `offload_to_disk`, or adaptive damping, and no `adapter`/`adapter_calibration_dataset`/`embed_quant_config`/`checkpoint` arguments to `quantize()`. Unsupported options raise rather than being ignored.

The staged recipe trains all seven projections of every decoder block without dynamic skipping: query and key projections separately, value and output jointly against attention output, then the MLP projections against the decoder block output. It trains assignments and scales with the selected optimizer (Lion by default) under temperature and logit-multiplier schedules, and packs each block before capturing the next block's inputs. Block state can be checkpointed so a long W3/W2 run resumes safely; a resume validates capture metadata in the checkpoint signature.

`restore_best` controls which epoch is exported:

| `restore_best` | Behavior |
| --- | --- |
| `None` (default) | Automatic: selects the best held-out validation epoch when validation batches exist; exports the last epoch when they do not. |
| `True` | Requires nonempty held-out validation batches for every reconstruction stage; staged runs without `validation_documents` raise. |
| `False` | Always exports the last epoch. |

Held-out validation uses validation documents supplied through the training capture path; ordinary `calibration=` alone does not create a held-out split for this guard.

## Configuration reference

### GSQConfig

| Field | Declared type | Declared default | Meaning and validation |
| --- | --- | --- | --- |
| `enabled` | `bool` | `False` | Master switch; must be bool. `None`/absent disables refinement entirely. |
| `steps` | `int` | `100` | Refinement steps per layer; integer >= 1. |
| `candidates` | `int` | `33` | Hard-code candidates sampled per row chunk; integer >= 2. |
| `seed` | `int` | `7` | Refinement RNG seed; integer >= 0. |
| `learning_rate` | `float` | `0.1` | Candidate optimizer rate; finite positive number. |
| `temperature_start` | `float` | `1.0` | Initial Gumbel-Softmax temperature; finite positive. |
| `temperature_end` | `float` | `0.1` | Final temperature; finite positive. |
| `max_candidate_bytes` | `int` | `64 * 1024**2` | Candidate-bank byte budget per output-row chunk; integer >= 1. Not a total-memory cap. |
| `learn_scales` | `bool` | `False` | Tune stored scales where the method permits; rejected for QQQ, FP8, and ParoQuant. |
| `modules` | `Optional[Tuple[str, ...]]` | `None` | Nonempty sequence of PCRE regular expressions restricting refinement to matching module full names; each pattern must compile. |

Configs accept a `GSQConfig`, a dictionary (normalized to `GSQConfig`), or `None`.

### GSQTrainingConfig

| Field | Declared type | Declared default | Meaning and validation |
| --- | --- | --- | --- |
| `enabled` | `bool` | `False` | Master switch; must be bool. |
| `initializer` | `str` | `'gptq'` | `gptq`, `rtn`, or `awq`. GPTQ export requires `gptq`/`rtn`; AWQ export requires `awq`. |
| `optimizer` | `str` | `'lion'` | `lion` or `adamw`. |
| `seed` | `int` | `7` | Training RNG seed; integer >= 0. |
| `epochs` | `int` | `20` | Reconstruction epochs per stage; integer >= 1. |
| `batch_size` | `int` | `64` | Documents per training batch; integer >= 1. |
| `microbatch_size` | `int` | `2` | Microbatch documents; integer >= 1 and <= `batch_size`. |
| `qk_steps` | `int` | `2000` | Update steps for the Q/K stage; integer >= 1. |
| `damp_percent` | `float` | `0.01` | Hessian damping fraction for staged fitting; finite nonnegative. |
| `assignment_lr` | `float` | `1e-4` | Assignment (logit) learning rate; finite and > 0. |
| `scale_lr` | `float` | `5e-5` | Scale learning rate; finite and > 0. |
| `weight_decay` | `float` | `1.0` | Optimizer weight decay; finite nonnegative. |
| `betas` | `tuple[float, float]` | `(0.9, 0.95)` | Two optimizer moments, each in [0, 1). |
| `temperature` | `tuple[float, float]` | `(2.0, 0.05)` | (start, end) sampling temperature endpoints; both positive. |
| `multiplier` | `tuple[float, float]` | `(100.0, 500.0)` | (start, end) logit-scale multiplier endpoints; both positive. |
| `warmup_steps` | `int` | `0` | LR warmup steps; integer >= 0. |
| `min_lr` | `float` | `0.1` | Final LR fraction of peak; finite, <= 1. |
| `decay` | `str` | `'cosine'` | LR decay: `cosine`, `linear`, or `constant`. |
| `restore_best` | `bool \| None` | `None` | Best-validation-epoch export; see table above. `None` is auto. |

`training_kwargs()` drops `enabled` and renames `damp_percent` to `qk_damp_percent` for the fitting entry points. `to_dict()` re-validates before serializing.

## Serialization, diagnostics, and saved metadata

When a `gsq`/`gsq_training` option is set, `to_dict()` writes it into the quantize config payload:

| Key | Emitted by |
| --- | --- |
| `gsq` | GPTQ, AWQ, RTN, QQQ, ParoQuant, FP8 configs when `gsq` is not `None` (as a plain dict). |
| `gsq_calibration` | FP8Config always (bool). |
| `gsq_training` | GPTQConfig and AWQConfig when set, via `GSQTrainingConfig.to_dict()`. |

A staged run additionally records `meta["gsq_training"]` (per-block run metrics) and `meta["gsq_training_recipe"] = "experimental_staged_llama_v1"` in the saved checkpoint, and the model wrapper exposes `gsq_training_run["blocks"]`. Per-module refinement leaves `gsq_diagnostics` in module state — `before`/`after` objective values, `learn_scales`, or a `skipped` status with its reason. These diagnostics are provenance, not a quality guarantee: a recorded `after` below `before` is a local-objective improvement, not evidence of better downstream accuracy.

## Paper reproduction scripts and measured results

`scripts/gsq_paper/` reproduces the paper's staged-GSQ comparison (App. G.1) on a single Llama 3.2 1B Instruct checkpoint — a GPTQ-only arm versus a GPTQ-initialized arm that also runs staged reconstruction training:

```bash
python scripts/gsq_paper/build_corpus.py --model meta-llama/Llama-3.2-1B-Instruct \
    --out /models/datasets/gsq-paper
scripts/gsq_paper/run_all.sh --model meta-llama/Llama-3.2-1B-Instruct \
    --corpus /models/datasets/gsq-paper --out /models/gsq-paper-out \
    --gpus 0,1,2,3,4,5 --bits "2 3 4"
python scripts/gsq_paper/compare_arms.py --corpus /models/datasets/gsq-paper \
    --models /models/gsq-paper-out/w{2,3,4}-gsq-s7/model \
             /models/gsq-paper-out/w{2,3,4}-gptq-s7/model \
    --dense meta-llama/Llama-3.2-1B-Instruct --n 128
```

Measured against matched GPTQ baselines on that model (group size 128, full 4096/512/128 splits, 20 epochs, 2000 Q/K steps): **W2 −3.395 NLL / +1.19 avg accuracy**, **W4 −0.537 NLL / +0.30**, while **W3 is noise-dominated** at this scale — three runs straddle the GPTQ baseline within a 0.219-NLL spread against a nominal 0.05 effect, below the evaluation's resolution. Documented deviations: the paper's final 2-bit scale-only end-to-end stage is absent (from both this implementation and the released reference), Q/K is fit on the GPTQ-initialization split rather than the training split, and the paper's Llama 3.1 8B/70B absolute numbers do not transfer to a 1B model. The scalar relaxation's backward pass has a duplicate-index `scatter_add_`: the Q/K stage is bit-identical across reruns only with `torch.use_deterministic_algorithms(True)` (off by default; `run_arm.py --deterministic`).

Full recipe tables, per-document analysis, and statistical-power notes: [`docs/experiments/gsq-paper-reproduction.md`](https://github.com/ModelCloud/GPTQModel/blob/c1976918cfe3703fbcf6d1ce2440a82b26394375/docs/experiments/gsq-paper-reproduction.md) and [`docs/experiments/gsq-paper-budget-1b-w3.md`](https://github.com/ModelCloud/GPTQModel/blob/c1976918cfe3703fbcf6d1ce2440a82b26394375/docs/experiments/gsq-paper-budget-1b-w3.md).

## Pitfalls and edge cases

* `gsq` and `gsq_training` cannot both be enabled on one config; staged and per-linear are separate paths.
* GSQ requires **enabled** configs: a `GSQConfig()` default (or `gsq` set without `enabled=True`) is accepted but does nothing.
* Refinement increases quantization time and allocates optimizer/candidate tensors beyond `max_candidate_bytes`.
* The staged path runs inside `quantize()` before the ordinary looper; ordinary transforms and adapters are rejected, not silently applied. Passing calibration-free options or adapter arguments raises.
* FP8 `gsq_calibration=True` flips FP8 off the weight-only lifecycle and requires calibration data; adapter generation is not supported on that path.
* GPTQ local GSQ needs calibration activations, calibrated `nn.Linear` modules, and rejects tensor-parallel padded projections; data-independent fallback skips refinement rather than failing.
* Staged GSQ validates resumable block checkpoints by capture metadata; checkpoint payloads are version-tagged, so resumes must match the producing configuration.
* An accepted config is not a quality promise: the README's measured gains are model- and data-specific, and the paper recipe is only partially reproduced here.

## Source files

* [`gptqmodel/quantization/config.py`](https://github.com/ModelCloud/GPTQModel/blob/c1976918cfe3703fbcf6d1ce2440a82b26394375/gptqmodel/quantization/config.py) — `GSQConfig`, `normalize_gsq_config`, and per-method validation.
* [`gptqmodel/quantization/gsq_training_config.py`](https://github.com/ModelCloud/GPTQModel/blob/c1976918cfe3703fbcf6d1ce2440a82b26394375/gptqmodel/quantization/gsq_training_config.py) — `GSQTrainingConfig`.
* [`gptqmodel/quantization/gsq_scalar.py`](https://github.com/ModelCloud/GPTQModel/blob/c1976918cfe3703fbcf6d1ce2440a82b26394375/gptqmodel/quantization/gsq_scalar.py) — per-linear refinement core (`refine_gptq_scalar`, `refine_affine_scalar`, `gsq_enabled_for`).
* [`gptqmodel/quantization/gsq_training.py`](https://github.com/ModelCloud/GPTQModel/blob/c1976918cfe3703fbcf6d1ce2440a82b26394375/gptqmodel/quantization/gsq_training.py) — staged reconstruction fitting, `restore_best`, schedules.
* [`gptqmodel/quantization/gsq_fp8.py`](https://github.com/ModelCloud/GPTQModel/blob/c1976918cfe3703fbcf6d1ce2440a82b26394375/gptqmodel/quantization/gsq_fp8.py), [`gsq_fp8_task.py`](https://github.com/ModelCloud/GPTQModel/blob/c1976918cfe3703fbcf6d1ce2440a82b26394375/gptqmodel/quantization/gsq_fp8_task.py), [`gsq_paro.py`](https://github.com/ModelCloud/GPTQModel/blob/c1976918cfe3703fbcf6d1ce2440a82b26394375/gptqmodel/quantization/gsq_paro.py), [`gsq_qqq.py`](https://github.com/ModelCloud/GPTQModel/blob/c1976918cfe3703fbcf6d1ce2440a82b26394375/gptqmodel/quantization/gsq_qqq.py), [`gsq_calibration.py`](https://github.com/ModelCloud/GPTQModel/blob/c1976918cfe3703fbcf6d1ce2440a82b26394375/gptqmodel/quantization/gsq_calibration.py), [`gsq_batching.py`](https://github.com/ModelCloud/GPTQModel/blob/c1976918cfe3703fbcf6d1ce2440a82b26394375/gptqmodel/quantization/gsq_batching.py), [`gsq_training_affine.py`](https://github.com/ModelCloud/GPTQModel/blob/c1976918cfe3703fbcf6d1ce2440a82b26394375/gptqmodel/quantization/gsq_training_affine.py), [`gsq_cuda_relaxation.py`](https://github.com/ModelCloud/GPTQModel/blob/c1976918cfe3703fbcf6d1ce2440a82b26394375/gptqmodel/quantization/gsq_cuda_relaxation.py) — method adapters and training internals.
* [`gptqmodel/looper/gsq_training_model.py`](https://github.com/ModelCloud/GPTQModel/blob/c1976918cfe3703fbcf6d1ce2440a82b26394375/gptqmodel/looper/gsq_training_model.py), [`gsq_training_capture.py`](https://github.com/ModelCloud/GPTQModel/blob/c1976918cfe3703fbcf6d1ce2440a82b26394375/gptqmodel/looper/gsq_training_capture.py), [`gsq_training_awq.py`](https://github.com/ModelCloud/GPTQModel/blob/c1976918cfe3703fbcf6d1ce2440a82b26394375/gptqmodel/looper/gsq_training_awq.py), [`fp8_gsq_processor.py`](https://github.com/ModelCloud/GPTQModel/blob/c1976918cfe3703fbcf6d1ce2440a82b26394375/gptqmodel/looper/fp8_gsq_processor.py) — staged dispatch, capture, and calibrated-FP8 processor.
* [`scripts/gsq_paper/`](https://github.com/ModelCloud/GPTQModel/tree/c1976918cfe3703fbcf6d1ce2440a82b26394375/scripts/gsq_paper) — paper reproduction runner and comparison tooling.

## See also

* [GPTQ](GPTQ) — the initializer and scalar export format GSQ refines.
* [AWQ](AWQ), [QQQ](QQQ), [ParoQuant](ParoQuant), [FP8 and NVFP4](FP8-and-NVFP4) — the other methods with GSQ adapters.
* [QuantizeConfig Reference](QuantizeConfig-Reference) — `gsq`/`gsq_training` fields and dynamic per-layer overrides.
* [Quantization Lifecycle](Quantization-Lifecycle) — where staged GSQ dispatches in `quantize()`.
* [EoRA](EoRA) — a different, adapter-based accuracy-recovery approach.
