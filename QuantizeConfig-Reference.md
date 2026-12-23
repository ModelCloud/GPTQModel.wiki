# QuantizeConfig reference 🎛️

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [🧭 Choose and understand](#-choose-and-understand)
- [🚀 Use it](#-use-it)
- [Workflow at a glance](#workflow-at-a-glance)
- [🔬 Go deeper](#-go-deeper)

</details>
<!-- navigation:end -->

<a id="quantizeconfig-reference"></a>

Turn a quantization plan into explicit Python settings. This page is for people choosing configuration objects, tuning a known workflow, or reading checkpoint metadata; it keeps practical recipes ahead of the full field inventory.

## 🧭 Choose and understand

Choose the **algorithm/config class** first, then its bit width and grouping, then a compatible storage layout and runtime. `QuantizeConfig` remains a compatibility factory; concrete classes make intent easier to see. For a broader decision, start with [Choosing a Method and Dtype](Choosing-a-Method-and-Dtype).

| Need | Choose this when | Consider another path when |
| --- | --- | --- |
| A concrete config such as `GPTQConfig` or `AWQConfig` | You are starting a new workflow and want its method-specific fields. | You are decoding older generic metadata; use the documented normalization/factory path. |
| `GPTQConfig` with optional `GPTAQConfig` | You can provide calibration and want GPTQ or its asymmetric-calibration variant. | You need weight-only RTN, a floating representation, or lossless BF16 encoding. |
| `RTNConfig` | You intentionally want the supported weight-only path. | You assume a GPTQ storage token means GPTQ’s Hessian algorithm was run. |
| Dynamic overrides | A known layer pattern needs a deliberate supported difference. | You have not yet checked the baseline workflow or regex matches. |

**Before you begin:** know the model architecture, representative calibration workload where required, target consumer, and memory budget. A valid config object does not establish hardware support, inference quality, or a successful complete model workflow. NVIDIA CUDA and AMD ROCm capabilities must be checked against the selected backend separately.

| Reading level | Start here |
| --- | --- |
| Choose / understand | [Algorithm/storage/execution concepts](#concepts-algorithm-storage-execution), [GPTQ versus GPTAQ versus RTN](#-choose-gptq-gptaq-or-rtn) |
| Use it | [Starter config choices](#-choose-gptq-gptaq-or-rtn), [recipes](#usage-examples), [dynamic overrides](#dynamic-per-layer-overrides) |
| Go deeper | [Common fields](#basequantizeconfig-every-field), the method-specific sections, [serialization](#serialization-and-checkpoint-loading) |

GGUF selects from multiple tensor qtypes rather than one dtype; NF12 preserves BF16 values losslessly with data-dependent effective storage. Use [Dtypes and Formats](Dtypes-and-Formats) when comparing those goals with integer or floating quantization.

Guide source: [config.py](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/config.py), [__init__.py](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/__init__.py).

### Overview

`QuantizeConfig` is the compatibility factory for method-specific dataclasses. For new code, construct the class for your method directly. The package root and `gptqmodel.quantization` export `GPTQConfig`, `ADMMQConfig`, `OstQuantConfig`, `AWQConfig`, `ParoConfig`, `QQQConfig`, `TWLAConfig`, `VPTQConfig`, `TetraConfig`, `LLVQConfig`, `FITQConfig`, `FTQConfig`, `MacaqConfig`, `NVFP4Config`, `CPTCConfig`, `NF12Config`, `TTBlockfloatConfig`, `FP8Config`, `BitsAndBytesConfig`, `EXL3Config`, `RTNConfig`, `SINQConfig`, and `GGUFConfig`. [Package exports](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/__init__.py)

This reference describes the source API at revision [`f19c8b258`](https://github.com/ModelCloud/GPTQModel/tree/f19c8b2584b1160e2de8d7e8a865009aa160b5b6). Defaults below distinguish the declared dataclass default from the value produced by normalization. Config acceptance does not guarantee kernel feasibility: device, bit width, group size, packing dtype, shape alignment, and optional dependencies are checked again when a layer/kernel is selected.

Import MoE routing classes and enums such as `VramStrategy`/`GcMode` from `gptqmodel.quantization.config` where needed. Runtime `Lora` is defined in `gptqmodel.adapter.adapter`.

## 🚀 Use it

<a id="-choose-gptq-gptaq-or-rtn"></a>
<a id="-choose-gptq-gptaq-g2ptq-or-rtn"></a>
### 🧪 Choose GPTQ, GPTAQ, G2PTQ, ADMM-Q, or RTN

These are different optimization/calibration choices, even when they eventually use a GPTQ-compatible checkpoint layout.

| Choice | What changes | Choose this when | Consider another path when |
| --- | --- | --- | --- |
| GPTQ | Uses calibration activations and curvature/Hessian information to compensate weight quantization error. | You can supply representative calibration and want a second-order weight quantization workflow. | You need to avoid activation collection and its memory/compute cost. |
| GPTAQ | Enables asymmetric calibration inside `GPTQConfig` through `GPTAQConfig`; `alpha` controls that correction. | You deliberately want that calibration variant and can evaluate its effect. | You expect a new checkpoint format or a separate `METHOD.GPTAQ` enum. |
| [G2PTQ](GPTQ#enable-g2ptq) | Uses block-level gradient compensation inside `GPTQConfig`. | You can run differentiable calibration replay and want to evaluate a block-level objective. | You need a calibration-free or forward-only workflow. |
| [JointQ](JointQ) | Refines a symmetric GPTQ solution's group scales and integer codes together. | You can supply calibration data and budget for the refinement workspace. | You need asymmetric quantization or another GPTQ refinement. |
| [ADMM-Q](GPTQ#enable-admm-q) | Uses `ADMMQConfig` for an iterative layer solve with optional PairSwap. | You can supply calibration data and want to compare solvers using the same GPTQ checkpoint layout. | You need to limit solve time per layer. |
| RTN | Uses a weight-only round-to-nearest path rather than GPTQ’s Hessian compensation. | You need a simpler weight-only baseline or a method-supported weight-only export. | Your quality target needs activation-aware/second-order optimization. |

```python
from gptqmodel.quantization import GPTAQConfig, GPTQConfig, RTNConfig

# Configuration-only API demo: constructing these does not quantize a model.
gptq = GPTQConfig(bits=4, group_size=128)
gptaq = GPTQConfig(
    bits=4,
    group_size=128,
    gptaq=GPTAQConfig(alpha=0.25, device="auto"),
)
rtn = RTNConfig(bits=4, group_size=128)
```

Select **one** config for your workflow. RTN defaults to `METHOD.GPTQ` / `FORMAT.GPTQ` metadata here; there is no `METHOD.RTN` enum. The shared storage family does not make its optimization algorithm identical to GPTQ. See [GPTQ](GPTQ) for the objective and math, [RTN usage](GPTQ#quantize-without-calibration-using-rtn) for the weight-only path, and [GPTQConfig](#gptqconfig) below for field-level controls.

GPTAQ’s asymmetric calibration correction is separate from choosing asymmetric zero points with `sym=False`. Its cross-term correction uses `alpha`; that coefficient is not GPTQ damping. [GPTAQ implementation](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/gptaq.py).

For GPTQ, start with the model’s real calibration workload, then tune group size, damping, activation ordering, or optional controls one at a time. Tiny strings in any snippet are **API demos, not accuracy recipes**. GSQ changes quantization controls and EoRA supplies a correction adapter; neither is a replacement storage format. [Public config definitions](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/config.py).

### Usage examples

The following are focused configuration recipes. Match each recipe to its own algorithm and checkpoint consumer; they are not a sequence to apply to one model. For a complete calibration workflow, continue to the linked method page after choosing a config.

```python
import torch
from gptqmodel.quantization import (
    QuantizeConfig, GPTQConfig, HessianConfig, MSEConfig, RTNConfig,
    GGUFConfig, FP8Config, BitsAndBytesConfig, EXL3Config,
    SmootherConfig, SmoothMAD, TelemetryConfig,
)

qcfg = GPTQConfig(
    bits=4, group_size=128,
    hessian=HessianConfig(chunk_size=4096, staging_dtype=torch.float16),
    mse=MSEConfig(norm=2.4, grid_budget="256M"),
    telemetry=TelemetryConfig(device=True),
)
assert isinstance(qcfg, QuantizeConfig)

gguf = GGUFConfig(bits=4, format="q_k_m")
fp8 = FP8Config(weight_scale_method="block", weight_block_size=[128, 128])
bnb = BitsAndBytesConfig(bits=4, format="nf4", block_size=64)
exl3 = EXL3Config(bits=3.0, head_bits=6.0)
rtn = RTNConfig(bits=4, smoother=SmootherConfig(smooth=SmoothMAD(k=2.75)))
```

These construct configs; install the appropriate runtime/backend and choose a supported model/device before quantizing. Full model loading/calibration/save examples are in [Quantization Lifecycle](Quantization-Lifecycle).

### Dynamic per-layer overrides

This example uses the registered paths in GPT-QModel's bundled Llama decoder.

```python
from gptqmodel.quantization import GPTQConfig, MSEConfig

qcfg = GPTQConfig(
    bits=4,
    group_size=128,
    mse=MSEConfig(norm=2.4, grid_budget="256M"),
    dynamic={
        r"-:^model\.layers\.0\.self_attn\.q$": {},
        r"+:^model\.layers\.1\.mlp\.down$": {"bits": 8},
        r"^model\.layers\.[0-9]+\.mlp\.": {"mse": {"norm": 2.0}},
    },
    offload_to_disk=False,
)
```

Rules use full module paths, not just leaf names. PCRE `.match()` is start-anchored; use `$` to require a full match and escape literal dots. `+:` marks a positive rule; no prefix is also positive. `-:` returns False (skip that module). Use `{}` as the payload of a negative rule: ordinary config normalization iterates payload dictionaries, so a raw boolean payload is not generally safe even though some internal helpers recognize False. `-:` exclusions precede positive rules both on construction and after root-level mutations such as assignment, `update`, `setdefault`, or `|=`; ordering within each group remains stable. Appending an exclusion therefore takes effect immediately and agrees with save/reload. The **first matching rule wins**, and dictionaries from different matching rules are not merged.

When `lm_head=True` includes an eligible output head during GPTQ quantization and no user rule matches it, the looper adds a rule with `bits=8`, `group_size=32`, `sym=True`, `desc_act=False`, and `mse=2.4`. For a composite model whose definition names the root-level `lm_head`, that generated rule also matches nested names such as `language_model.lm_head` used by serving engines. AWQ uses the run-level settings for the head unless an explicit rule selects or excludes it. [Head rule construction](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/looper/module_looper.py)

Unknown keys inside a `dynamic` rule raise `TypeError` at construction and during serialization, with a close-match suggestion where available. For example, the bit width field is `{"bits": 8}`. The accepted key set includes fields from all known quantization config classes, the legacy `fmt`, `bnb_quant_type`, `bnb_block_size`, and `bnb_compress_statistics` aliases, and the opaque `nested` payload. Each method consumes its own subset of these keys. BitsAndBytes normalizes its aliases to `format`, `block_size`, and `compress_statistics` and removes the alias keys. Legacy embedding and LM-head checkpoints may contain the unused `scale_search` key. GPT-QModel accepts it on load and drops it on save. GPT-QModel validates and matches `dynamic` patterns using PyPcre (`import pcre`). Invalid patterns raise `ValueError` during validation. See the [configuration validator](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/config.py).

Protocol selectors use search semantics. Compiling a negative selector such as `visual` emits a dynamic pattern with a leading `.*`, preserving its match anywhere in the module path; `*` excludes every module. Handwritten `dynamic` regexes still use the start-anchored semantics above.

`dynamic_get(layer_name, key=None, default=None, sub_key=None)` returns a copy of the override dictionary (or selected value), False for an exclusion, or the supplied default for no match/key. The module-level `dynamic_matching_pattern()` identifies the deciding rule. Exact anchored literal patterns use a fast lookup; mixed regex rules preserve the same ordering. Mutable tracked dictionaries/lists invalidate caches after in-place edits. Trees containing mutable typed leaves use content keys on every lookup; dataclass fields are fingerprinted structurally, so changing an embedded `MSEConfig` field takes effect even if its representation stays unchanged. Trees containing only tracked containers and immutable leaves retain the identity/version fast path. Cache helpers are implementation details, not serialization fields.

Validation/consumption differs by method:

Configs that use base normalization validate every `dynamic` key, including keys whose value is `None`. A supported key set to `None` usually inherits the run-level value. For methods supporting scalar GSQ, `{"gsq": None}` disables it on the matched module, and omitting the key inherits the run-level setting. Per-module overrides for fields annotated `bool` or `Optional[bool]` require actual booleans. This includes `sym`, `desc_act`, `static_groups`, `mock_quantization`, `act_group_aware`, and BitsAndBytes `compress_statistics` or `bnb_compress_statistics`. Invalid types raise `TypeError` during construction. Related settings are validated as the effective per-module combination, subject to method-specific restrictions.

Numeric overrides are also checked at construction. For example, `group_size` must be a positive integer or `-1`, `damp_percent` must be finite and strictly between 0 and 1, and `damp_auto_increment` must be finite and nonnegative. Nested `mse`, `gptaq`, `foem`, and `hessian` payloads go through their config validators. Errors for invalid nested values identify the matching rule's pattern and field.

Paro overrides such as `krot` and `opt_batch_size` require positive integers, and `opt_rotation_epochs` and `opt_finetune_epochs` accept zero. Booleans and fractional floats are rejected for these fields. `opt_betas` requires two finite values in `[0, 1)`. `opt_eps` and both channel-scale clamp bounds must be positive, and the effective minimum must be smaller than the maximum after considering inherited bounds. Other integer checks include a power of two of at least 32 for MACaQ's `had_block` and a nonnegative `n_flip_iters`. Consult the method's supported overrides before setting a field.

MLX conversion has an additional consumer-specific restriction: every nonempty dynamic dictionary must explicitly include `bits`; a group-only rule raises `KeyError` in the conversion wrapper. This is not a general restriction on inherited GPTQ overrides. See [MLX Apple Silicon](MLX-Apple-Silicon).

| Method | Recognized dynamic behavior / restrictions |
| --- | --- |
| GPTQ | Applies per-module `bits`, `group_size`, `sym`, `desc_act`, `damp_percent`, `damp_auto_increment`, `static_groups`, group awareness, MSE, Hessian, and GPTAQ/FOEM controls where supported. |
| RTN | Applies per-module `bits`, `sym`, `group_size`, `desc_act`, `mse` and smoother settings. |
| Paro | `opt_scope` is a top-level setting. Module scope allows per-module optimizer settings. Grouped scopes require shared optimizer and training controls at the top level. See [optimization scope](ParoQuant#choose-optimization-scope). |
| AWQ | Effective per-module bits, group_size and sym drive scale/clip search, pseudo-quantization, staging, refinement, and packing. `mse.clip_grid_budget` sizes clip-search scratch per projection. Non-4-bit GEMM requires portable AWQ_TORCH. A rule with desc_act=True raises. |
| GGUF | bits and/or format normalize together during quantization and reconstruction/reload. A numeric width inherits the base subtype; a named bits subtype such as `q6_k` supplies its own format. Format-only rules inherit the width. |
| FP8 | bits must stay 8; group_size must be -1/None. format/fmt, scale method, block size and multiplier/inverse semantics normalize per module on load. Switching block scaling to row/tensor clears an inherited block size; an explicit incompatible size raises. A block rule may inherit the global block geometry. |
| BitsAndBytes | bits in 4/8; group_size -1/None; no desc_act; sym must be True. Per-layer format/block_size/compress_statistics and legacy aliases are recognized. Width-only rules infer a compatible subtype (8-bit becomes int8); an explicit incompatible subtype raises. |
| EXL3 | `bits` and `head_bits` follow the effective [EXL3 codebook rates](EXL3#trellis-widths-and-mixed-model-wide-bitrate). EXL3 validates numeric `group_size` and `mse` overrides before dropping those fields along with `sym` and `desc_act`. A `NaN` or infinite `group_size` or `mse` raises `ValueError` even though EXL3 does not use those fields. |
| CPTC | Dynamic rules can override `bits` within the global trellis and table limits or skip projections. Set `trellis_depth`, `table_q`, `codebook`, `block_size`, `format`, `yaqa`, and `yaqa_seed` globally. |
| FTQ | Dynamic rules can override only `bits` in 0.125-bit steps. |
| FITQ | Dynamic rules can override only `bits` or skip projections. Encoder settings are global. |
| LLVQ | Dynamic rules can skip projections. Encoder settings are global. |
| QQQ | Inherited GPTQ checks. Rules reject `act_group_aware=True` and non-None `gptaq`. A rule with `desc_act=True` normalizes to `False` when its effective `group_size=-1` and raises for grouped layouts. |
| VPTQ | No nonempty per-layer override dictionaries. |

For GPTQ and RTN, a per-module `mse` dictionary merges with the run-level settings field by field. A numeric override replaces `norm` and preserves budgets.

The staged `gsq_training` path interprets `dynamic` differently from ordinary processing: it accepts only a per-block width assignment — every entry must name a whole decoder block (`model.layers.<n>`, literal name rather than a general pattern) and set only `bits` (W2/W3/W4) — and publishes the same assignment back into the exported config. Any other module or field raises. See [GSQ — non-uniform bit allocation](GSQ#non-uniform-bit-allocation-rco).

<!-- workflow:start -->
## Workflow at a glance

![Configuration normalization and dispatch. Different entry points converge on method-specific configuration objects.](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/quantizeconfig-reference.svg)

**Reading the diagram:** Entry lanes are alternatives. JSON and constructor alias precedence differ. Config acceptance does not guarantee kernel compatibility.

<details>
<summary>Text version of the workflow</summary>

- **QuantizeConfig factory:** Constructor keywords → Normalize aliases → Dispatch and filter → Run class validation.
- **Direct concrete class:** Choose a config class → Normalize aliases → Run class validation.
- **Checkpoint config import:** Read saved fields → Import aliases and meta → Dispatch and filter → Run class validation.

</details>

[Open full-size SVG](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/quantizeconfig-reference.svg)
<!-- workflow:end -->

## 🔬 Go deeper

| Reference area | Jump to |
| --- | --- |
| Shared lifecycle / collection | [Base fields](#basequantizeconfig-every-field), [telemetry](#telemetryconfig), [activation streams](#activation-stream-sub-configs), [preprocessing](#preprocessorconfig-and-preprocessing-descriptors) |
| Calibrated / weight-only algorithms | [GPTQ](#gptqconfig), [RTN](#rtnconfig-and-legacy-weightonlyconfig), [AWQ](#awqconfig), [QQQ](#qqqconfig), [VPTQ](#vptqconfig), [LLVQ](#llvqconfig), [Paro](#paroconfig) |
| Other representations | [FP8](#fp8config), [bitsandbytes](#bitsandbytesconfig), [MACaQ](#macaqconfig), [NF12](#nf12config), [EXL3](#exl3config), [CPTC](#cptcconfig), [FITQ](#fitqconfig), [FTQ](#ftqconfig), [GGUF](#ggufconfig-and-structured-bits), [TT block float](#ttblockfloatconfig) |
| Model-specific controls | [Fallback/smoothing](#fallback-and-smoothing), [norms/embeddings](#normconfig-and-embedding-targeting), [MoE routing](#moe-routing), [adapters](#adapterconfig--lora) |
| Interchange / diagnosis | [Enums](#enum-reference), [checkpoint serialization](#serialization-and-checkpoint-loading), [pitfalls](#pitfalls-and-edge-cases) |

### Concepts: algorithm, storage, execution

| Concept | API | Responsibility |
| --- | --- | --- |
| Algorithm | `method: METHOD` | Quantization family, not the inference backend. RTN is a lifecycle/config choice; there is no `METHOD.RTN`. |
| Serialized layout | `format` / compatibility property `checkpoint_format` | Defines the tensor contract. GGUF/FP8/BitsAndBytes use a subtype rather than only a family token. |
| Execution | `BACKEND` or concrete `BackendConfig` passed as `backend=` | Chosen independently, subject to support for the algorithm/layout. A typed config selects and tunes a fixed backend; Marlin runtime does not require a Marlin-format checkpoint. |
| Calibration-only controls | Damping, Hessian, MSE budgets, routing, telemetry, optimizer fields | Generally recorded under `meta`, or intentionally not serialized. |
| Per-module exception | `dynamic` | Ordered first-match overrides or negative exclusions. |

#### Factory dispatch and compatibility

`QuantizeConfigMeta.__call__(cls, *args, **kwargs)` normalizes compatibility keywords: `quant_method -> method`, `checkpoint_format`/`version`/`fmt -> format`, `wbits -> bits`, and boolean `zero_point -> not sym`; canonical names take precedence. `is_marlin_format: false` is accepted and dropped; a truthy value raises because the legacy layout was removed. Direct `QuantizeConfig(...)` resolves a concrete class and validates the keyword set before preparing method-specific kwargs. Unknown keys raise `TypeError` with a close-match hint where available (for example, `damp_percnt` suggests `damp_percent`). Known fields belonging to another method warn and are ignored; use the matching concrete class to set them. Checkpoint JSON import remains lenient toward unknown keys. Class selection uses keyword payloads; do not rely on positional arguments to select an algorithm.

A fresh `QuantizeConfig(...)` call raises `ValueError` for unapplied smoother settings and non-default shared options the selected method cannot use, including in `dynamic` rules. For example, `QuantizeConfig(method="awq", desc_act=True)` and `QuantizeConfig(method="awq", mse=2.0)` both raise. AWQ consumes `MSEConfig(clip_grid_budget=...)` for its clipping search. See [checkpoint loading](#serialization-and-checkpoint-loading) for how older saved settings are handled.

Tetra, LLVQ and FITQ reject `static_groups=True` on new configs. Leave the default `static_groups=False`. Tetra and LLVQ encode fixed blocks of 24 weights and FITQ encodes 16 × 16 tiles. When loading an older checkpoint, `from_quant_config()` drops the unused setting.

When you call `from_quant_config()` on a subclass of a concrete config such as `AWQConfig` or `MacaqConfig`, checkpoint loading constructs that subclass and applies its inherited method, format, and payload normalization rules. [Config factory](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/config.py)

Dataclass validation now checks every top-level quantization-config field annotated `bool`: use actual `True`/`False`, not `"False"`, `"True"`, or `0`/`1`. This includes method-specific fields such as `static_groups`, `mock_quantization`, `act_group_aware`, direct `BitsAndBytesConfig.compress_statistics`, and MACaQ/Paro switches; bad types reaching this hook raise `TypeError` instead of silently changing the algorithm. `Optional[bool]` also accepts `None` for the field's documented default/inheritance policy. Base normalization still treats third-party `sym=None` as `True`; MACaQ validates caller input before forcing symmetry. Some compatibility paths normalize before this hook: the BitsAndBytes factory and checkpoint loader still bool-coerce `compress_statistics`, so use actual booleans there too.

Resolution order is significant: explicit `method="macaq"` selects `MacaqConfig` first, including for its transform-free `format="mxfp4"`. Otherwise GGUF hints (`method="gguf"`, `format="gguf"`, registered GGUF bits, a public GGUF subtype, or the legacy weight-only method) take priority; legacy weight-only FP8 is rejected, then legacy BitsAndBytes/RTN routes follow; then load-only FP8, BitsAndBytes, EXL3, Paro, VPTQ, the `mxfp4_macaq` format hint, NF12, CPTC, TT block-float, QQQ, AWQ, and finally GPTQ. A bare `format="mxfp4"` still selects GGUF. AWQ layout hints GEMM/GEMV/GEMV_FAST/LLM_AWQ select AWQ. MARLIN retains the explicit method family. Concrete-class preparation can repair incompatible method/format hints; an unknown value is not a promise of automatic recovery. Config loading without an explicit format preserves the natural GGUF/FP8/BitsAndBytes subtype defaults instead of forcing `FORMAT.GPTQ` onto these methods.

`isinstance(any_base_config, QuantizeConfig)` and `issubclass(ConcreteConfig, QuantizeConfig)` intentionally recognize `BaseQuantizeConfig` descendants through the metaclass. `QuantizeConfig` adds **no dataclass fields** to the base.

### BaseQuantizeConfig: every field

All concrete classes inherit these fields unless overridden below. Default factories create fresh sub-configs. Internal computed fields are included for completeness but are not constructor arguments.

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `compile` | `bool` | `True` | Allows Torch-kernel compilation when layers are built from this config. Runtime-only: not serialized into a checkpoint. `False` keeps the Torch dequantize path eager. Deferred compiler failures also fall back to eager; user-code errors still propagate. See [compile fallback](Troubleshooting-and-FAQ#deferred-torch-compilation-failures). |
| `bits` | `Union[int, str, GGUFBits]` | `4` | Weight precision; normalization and method-specific restrictions are described below. Kernel validation can be narrower than configuration parsing. |
| `dynamic` | `Optional[Dict[str, Dict[str, Union[int, str, bool, GGUFBits]]]]` | `None` | Ordered PCRE per-module rules. Negative rules are moved before positive rules; first match wins. See Dynamic per-layer overrides. |
| `group_size` | `int` | `128` | Number of input channels sharing quantization parameters; -1 means a whole row. Base validation accepts -1 or a positive integer. Finite whole-number floats are normalized to integers; booleans, fractions, NaN, and infinities are rejected. Kernel constraints still apply. |
| `desc_act` | `Optional[bool]` | `None` | GPTQ activation-ordering toggle. None resolves through default_desc_act(); BaseQuantizeConfig and ParoConfig use True, while GPTQConfig uses False. Non-boolean explicit values raise `TypeError`; the string `"False"` is not False. |
| `sym` | `bool` | `True` | True selects symmetric weight quantization; False requests asymmetric quantization where supported. `QQQConfig` and `ParoConfig` reject `sym=False` at construction, including in `dynamic` overrides. None normalizes to True; other non-boolean values raise. |
| `true_sequential` | `bool` | `True` | Calibrate downstream modules with the preceding quantized computation rather than quantizing every module against the same unmodified layer input. |
| `lm_head` | `bool` | `False` | Include the output language-model head in ordinary model quantization. EXL3 has its own default described below. Embedding-only APIs have their own targeting rules. |
| `method` | `METHOD` | `METHOD.GPTQ` | Algorithm family, normalized to METHOD. Concrete classes validate their allowed family; the factory may repair incompatible family hints. |
| `format` | `FORMAT` | `FORMAT.GPTQ` | Authoritative serialized layout. Usually a FORMAT value; GGUF, FP8, and BitsAndBytes instead expose a subtype string and resolve their family separately. |
| `activation` | `Optional[Union[str, Dict[str, Any]]]` | `None` | Optional W4A activation-stream policy; normalized to a canonical dictionary. Requires the strict INT4 GPTQ contract documented below. Does not change saved weight packing. |
| `auto_dtype_cast` | `AutoDtypeCast` | `AutoDtypeCast.AUTO_NF12` | Source-storage policy for quantization forwards: `"auto_nf12"` or `"off"`. Eligible BF16/exact-round-trip FP16 matrices use packed NF12 until the quantizer needs the original source; output method/format are unchanged. Serialized as the enum string value. See [automatic source storage](#automatic-source-storage). |
| `meta` | `Optional[Dict]` | `None` | Dictionary with string keys for provenance and non-runtime settings. None becomes {}. Values must ultimately be JSON serializable. |
| `device` | `Optional[Union[str, torch.device]]` | `None` | Requested load/quantization device; normalized by the loading path, not by this base config hook. |
| `telemetry` | `Union[TelemetryConfig, Dict[str, Any]]` | `TelemetryConfig()` | TelemetryConfig instance or dictionary; controls diagnostics, not quantization/resume algorithm identity. |
| `mse` | `Union[MSEConfig, Dict[str, Any], int, float]` | `MSEConfig()` | MSEConfig, dictionary, or legacy numeric exponent. Normalized to MSEConfig except in the separate EXL3 post-init path; see serialization caveats. |
| `pack_dtype` | `Optional[Union[str, torch.dtype]]` | `torch.int32` | Integer storage word dtype for packed weights/zeros: int8, int16, int32, or int64 as torch.dtype or lowercase-normalized name. None becomes int32. Not every kernel supports every word size. |
| `pack_impl` | `str` | `'auto'` | Packing implementation hint: auto, original, cpu/block, or gpu in the packing utilities. The base hook does not validate this string. Packing may fall back when the requested implementation is unavailable. |
| `adapter` | `Optional[Union[Dict[str, Any], Lora]]` | `None` | Lora instance or a serialized adapter descriptor normalized by normalize_adapter(); None disables EoRA/LoRA recovery. |
| `offload_to_disk` | `bool` | `True` | Offload completed quantization modules to disk to reduce CPU memory. A truthy rotation or [A-SINQ](#sinqconfig) disables it automatically. |
| `offload_to_disk_path` | `str` | `None` | Offload directory. When enabled with an empty path, a managed temporary directory with prefix gptqmodel_ is created. |
| `keep_processor_logs` | `bool` | `True` | Keep per-processor `logs/<processor>_log_*.log` files. Set False to remove them in base processor finalization after successful quantization; failures retain partial logs. |
| `_offload_temp_dir` | `Optional[_SharedTemporaryDirectory]` | `None` | Internal shared temporary-directory owner, excluded from initialization, repr, and equality. Copies share cleanup ownership; not a public tuning parameter. |
| `rotation` | `Optional[str]` | `None` | Optional hadamard or random orthogonal weight rotation. Requires materialized tensors and disables disk offload. The quantization entry point requires an explicit, non-inherited definition opt-in: only `model_type="llama"` or `"qwen2"` is supported; other types fail before rotation mutates weights. Backend must be GPTQ_TORCH, GPTQ_TRITON, GPTQ_W4AFP8 or GPTQ_W4A_NVFP4. Not supported for QQQ; distinct from Paro's internal rotations. See [rotation support](Rotation-Smoothing-and-Norm-Tuning#configuration-and-supported-runtime-paths). |
| `fallback` | `Optional[Fallback]` | `Fallback()` | Low-calibration-coverage fallback, normalized from Fallback/dict/scalar/None. None disables the configured threshold/NaN-retry policy, not GPTQ's zero-sample RTN safety guard; the default is a fresh Fallback(). |
| `compute_device_filter` | `Optional[callable]` | `None` | Optional callback fn(devices: List) -> List filtering devices for compute-heavy forwarding/quantization stages. It is not serialized. |
| `calibration_data_device` | `Optional[Union[str, torch.device]]` | `None` | Storage placement for captured calibration data. A specific string/torch.device is canonicalized; balanced (case-insensitive) distributes captures across accelerators. |
| `auto_forward_data_parallel` | `bool` | `True` | Allow multi-device forwarding clones; can increase startup cost and memory, particularly for MoE. |
| `p2p` | `Optional[Union[P2PConfig, Dict[str, Any]]]` | `None` | Peer-copy policy for multi-GPU quantization. A dictionary is normalized to `P2PConfig`; `None` uses defaults. Saved under `meta.p2p` and restored by config loading. An explicit top-level `p2p`, including `{}` or `None`, takes precedence over saved metadata. For inference use `GPTQModel.load(..., p2p=...)`. See [P2P fields and defaults](Memory-Offload-and-Multi-GPU#gpu-peer-access-p2p). |
| `kernel` | `Optional[Union[KernelConfig, Dict[str, Any]]]` | `None` | Legacy runtime-only kernel, numerical-path and thread-count policy. Dictionaries normalize to `KernelConfig`. Accepted with enum/string backend selectors; cannot combine with typed `backend=` or `runtime=`. Not serialized into checkpoints. See [kernel policy](#kernel-policy). |
| `runtime` | `Optional[RuntimeConfig]` | `None` | Shared quantizer, worker and host settings; requires a `RuntimeConfig` instance. Cannot combine with legacy `kernel=`. Runtime-only; not serialized. Loaders also accept `runtime=`. |
| `dense_vram_strategy` | `VramStrategy` | `VramStrategy.EXCLUSIVE` | Dense-pool strategy: exclusive or balanced. Dense calculation groups, including Q/K/V, remain co-located under balanced placement. |
| `dense_vram_strategy_devices` | `Optional[List[Union[str, torch.device]]]` | `None` | Optional nonempty explicit dense-device list. Device-like values are canonicalized and duplicate device strings removed, preserving first occurrence. Ordinals are relative to visible devices. |
| `moe_vram_strategy` | `VramStrategy` | `VramStrategy.EXCLUSIVE` | Expert-pool strategy: exclusive or balanced. Gate/up/down belonging to one expert stay together. |
| `moe_vram_strategy_devices` | `Optional[List[Union[str, torch.device]]]` | `None` | Optional nonempty explicit expert-device list; same canonicalization and deduplication as the dense pool. |
| `gc_mode` | `GcMode` | `GcMode.INTERVAL` | interval performs regular staged garbage collection; on_stage_end collects at stage boundaries. Strings are lowercased into GcMode. |
| `wait_for_submodule_finalizers` | `bool` | `False` | Wait for layer packing/offload finalization before advancing to the next layer; trades overlap for potentially lower memory pressure. |
| `moe` | `Optional[MoEConfig]` | `None` | MoEConfig, dictionary with a tagged routing payload, or None. See MoE routing. |

<a id="kernel-policy"></a>
Set `CalibrationConfig.attention_sink` on the [calibration call](Quantization-Lifecycle#calibrationconfig-data-and-policy). The default `(SinkTokenPolicy(),)` follows the model definition for BOS. Llama 3 enables exclusion for GPTQ and QQQ calibration outside staged GSQ. Use `attention_sink=()` to keep all attended rows. Plain GPTQ also supports per-token Hessian weights. Move any old `exclude_attention_sinks` setting from the constructor or `dynamic` to a run-wide `SinkTokenPolicy(exclude=...)`. See [examples and restrictions](GPTQ#exclude-bos-attention-sinks-during-calibration).

Model-wide `rotation` is accepted only when the resolved checkpoint layout is `FORMAT.GPTQ` or `FORMAT.GPTQ_V2`. Other layouts raise `ValueError` during construction, and quantization revalidates mutated configs before changing weights. The model-definition and runtime-backend gates apply as well; see [rotation requirements](Rotation-Smoothing-and-Norm-Tuning#configuration-and-supported-runtime-paths).

<a id="kernelconfig-runtime-kernel-policy"></a>
#### BackendConfig, RuntimeConfig, and legacy KernelConfig

Use a concrete `BackendConfig` through `backend=` to select and tune execution, and `RuntimeConfig` through a loader's `runtime=` or `BaseQuantizeConfig.runtime` for shared quantizer/host controls. Import both from `gptqmodel.backend` or `gptqmodel`; see [all typed backend configurations](Inference-Backends#typed-backend-configurations). These are frozen dataclasses validated at construction. `BackendConfig` is abstract and each concrete class fixes its backend identity.

```python
from gptqmodel import GPTQModel
from gptqmodel.backend import GGUFCPPConfig, RuntimeConfig
from gptqmodel.quantization import GPTQConfig

qcfg = GPTQConfig(
    bits=4,
    group_size=128,
    runtime=RuntimeConfig(cpu_workers=4, max_packers=1),
)
# Supply qcfg as quantize_config when loading the source model.
# Inference: force floating-activation CPU arithmetic within GGUF_CPP.
model = GPTQModel.load(
    "path/to/quantized-model",
    device="cpu",
    backend=GGUFCPPConfig(native_matmul=False),
)
```

Legacy `BaseQuantizeConfig.kernel` and `GPTQModel.load(..., kernel=...)` still accept `KernelConfig`, a dictionary of its fields, or `None`. Use them with enum/string selectors. A typed backend plus an independently supplied legacy policy raises `ValueError`; `runtime=` and legacy `kernel=` are also mutually exclusive. `runtime` does not accept dictionaries. An explicit loader `kernel=` wins over the config's legacy `kernel` when using a legacy selector.

Typed execution options omit their backend prefix: `TorchConfig(stream_tile=256)` adapts to `KernelConfig.torch_stream_tile`; `MarlinConfig(fp32=False)` adapts to `marlin_fp32`. `RuntimeConfig` retains shared names: `cpu_workers`, `cuda_workers`, `max_packers`, `pool_intraop_threads`, `gptq_fused_block_update`, `npu_cholesky_block_size`, the `floatx_cpu_*` controls, `cpu_bf16x3_matmul`, `disable_bitblas`, `gsq_disable_*_relaxation`, `rocm_quant_blas`, `rocm_llc`, Paro STE/rotation-launch controls, and EXL3 scratch/capture controls. Their defaults match the corresponding legacy fields below and in the [complete dataclasses](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/utils/backend_config.py). `RuntimeConfig` does not expose every legacy field; consult the dataclass for the complete shared control surface.

Set the JIT compiler launcher policy with `RuntimeConfig(compiler_cache=...)`. The default, `None`, skips sccache older than 0.18.0 or with an unreadable version, and retries a failed build through an allowed launcher once with the launcher disabled. `False` disables the launcher. `True` uses Torch's launcher when available and makes a single build attempt. See [compiler launchers and remembered build failures](Troubleshooting-and-FAQ#compiler-launchers-and-remembered-build-failures).

Each `BaseQuantLinear` stores a fresh policy snapshot. Later loads or mutations of the caller's legacy object do not change existing modules; native execution receives the module's settings explicitly. `resolve_kernel_config` honors an explicit policy, then an owner's resolved execution policy, caller-supplied `kernel`, `runtime`, and finally the process fallback. Generated typed policies are kept separately from `QuantizeConfig.kernel`, so the same config can be reused across loads without a false legacy-policy conflict. Explicit loader `kernel=`/`runtime=` replace their corresponding config fields; conflicts are validated across arguments and fields. Shared quantizer/host utilities retain a process-wide fallback guarded by an `RLock`, so concurrent quantizations with different shared settings are not isolated. Both loopers reset an unset run policy to fresh defaults; `configure_kernel(None)` also resets the fallback without modifying constructed modules. Load entry points install the new shared policy before pool setup; changes to `RuntimeConfig.cpu_workers`, `cuda_workers`, or `pool_intraop_threads` drain and replace the existing singleton pool rather than retaining the first load's settings. BF16x3 host/EXL3 helpers read `cpu_bf16x3_matmul` on each use, caching only hardware capability. These shared helpers remain distinct from per-module policy snapshots. Neither `kernel` nor `runtime` is saved in checkpoint metadata; supply host settings again on reload.

Former kernel/thread environment switches replaced by this API have no effect. At package import and load boundaries, each present retired variable in the migration registry warns once and names its API replacement, for example `GPTQMODEL_CPU_WORKERS` → `RuntimeConfig.cpu_workers`. Separately, `GPTQMODEL_RESUME=1` raises at `quantize()` entry; use `checkpoint=CheckpointConfig(path=...)`. Build/cache paths and diagnostic readers remain separate; see [Troubleshooting](Troubleshooting-and-FAQ#environment-variable-reference).

The resolution boundary also owns a snapshot: `resolve_backend_config()` copies a caller-supplied legacy `KernelConfig`. After resolution, editing that original request cannot change `QuantizeConfig._resolved_kernel` or modules constructed from it. This is separate from mutating a request before a new resolution, and does not remove the shared-process fallback limitations above. See the [resolution contract](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/docs/kernel-config.md).

For methods that apply per-module kernel policy, such as Paro, a matching `dynamic` rule with a `kernel` dictionary overrides only the named fields of the resolved run policy. For example, `{"kernel": {"paro_cpu_avx512": True}}` enables that option for the matched module and inherits the other fields. A `KernelConfig` instance supplies the full policy. Unknown keys in the dictionary raise `TypeError` when the rule is applied.

Selected defaults (all names below are `KernelConfig` fields):

| Fields | Default | Purpose |
| --- | --- | --- |
| `gptq_fused_block_update` | `True` | Permit the eligible native GPTQ/QQQ update; `False` forces the eager path, not CPU placement. |
| `npu_cholesky_block_size` | `64` | Positive NPU Cholesky block size. |
| `fp32_accum`, `marlin_fp32`, `awq_fused_splitk_reduce` | `True` each | Separate accumulation/reduction choices; changing them may change numerical results. |
| `awq_triton_schedule` | `"auto"` | `"auto"` or `"legacy"`, still subject to hardware/shape gates. |
| `torch_streaming`, `torch_stream_tile`, `torch_triton_dequant` | `False`, `512`, `None` | Bounded streaming and optional Triton dequantization; `None` follows availability. |
| `torch_rocm_gemv`, `torch_rocm_gemm` | `True` each | Permit eligible architecture-specific fused paths, not arbitrary GPU support. |
| `torch_cache_weights`, `torch_lookahead` | `False` each | Retired compatibility options: requesting them warns and does not retain expanded weights. |
| `gguf_cpp_native_matmul`, `gguf_cpp_threads` | `None` each | Capability-based native CPU selection / Torch-derived thread count; `False` selects exact floating-activation arithmetic. |
| `gguf_native_quantized_loader` | `True` | Permit native packed GGUF checkpoint detection. Shared with `RuntimeConfig`; typed GGUF backend configs do not expose it. |
| `gguf_dequant_device` | `None` | Optional Torch `cpu` / `cuda[:INDEX]` conversion target (including ROCm through Torch's spelling). Invalid/unavailable targets raise at validation/resolution. Also in `RuntimeConfig`. |
| `gguf_dequant_chunk_bytes` | `268435456` | Positive integer sign-only NumPy-facing conversion-chunk budget in bytes, with at least one row; not total load memory. Also in `RuntimeConfig`. |
| `cpu_bf16x3_matmul`, `blockfloat_cublas` | `True` each | Permit eligible CPU BF16x3 and block-float CUDA cuBLAS paths. |
| `bitsandbytes_cpu_packed`, `bitsandbytes_cpu_int8_dense`, `bitsandbytes_triton` | `False`, `True`, `False` | Permit candidates subject to backend gates; the Triton option does not disable the RDNA4 default when false. |
| `fp8_scaled_mm` | `None` | Probe FP8 W8A8 row scaling per device and output dtype. Skip the probe with `False` to use W8A16 or `True` to accept row scaling subject to the other [W8A8 requirements](FP8-and-NVFP4#fp8-weight-implementation). |
| `bitblas_enable_tuning` | `None` | Tune when loading a serialized BitBLAS checkpoint and skip tuning when repacking weights. Set `True` to tune in both cases or `False` to skip tuning in both. |
| `disable_bitblas` | `False` | Suppress BitBLAS probing/selection; cannot make an explicit BitBLAS request succeed. |
| `gsq_disable_cuda_relaxation`, `gsq_disable_hip_relaxation` | `False` each | Force eager relaxation everywhere / skip only HIPRTC, respectively. |
| `exl3_tile_batch` | `None` | Automatic workspace cap based on EXL3 codebook and stage. A positive integer lowers the cap and splits larger integer-rate tile sets into separate launches. See [EXL3 tile workspace](EXL3#quantization-tile-workspace). |
| `fitq_cpu_isa` | `None` | [FITQ](FITQ#quantize-save-and-reload) CPU encoder instruction set ceiling. Automatic by default, or cap at scalar (`0`), AVX2 (`1`), or AVX-512 (`2`). Replaces the retired `GPTQMODEL_FITQ_CPU_ISA`. |
| `exl3_exact_decode` | `False` | Round standard codebook weights to FP16 before grouped expert decode on [DeepSeek V4.1 Flash](DeepSeek-V4.1-Flash-Module-Inventory#exl3-for-routed-experts). Replaces the retired `GPTQMODEL_EXL3_EXACT_DECODE`. |
| `exl3_fp16_gemv`, `exl3_fused_gemm`, `exl3_int8_gemv` | `False`, `False`, `0` | Direct `KernelConfig` names for [native EXL3 CUDA options](EXL3#native-cuda-execution-options). On [native RDNA4](EXL3#native-rocm-inference), only `exl3_int8_gemv` applies: `1` for residual or `2` for plain INT8 activation decode. |
| `rocm_quant_blas`, `rocm_llc` | `None`, `True` | Method-specific BLAS policy / best-effort LLC backport. `None` retains the reproducible BLAS default; an empty string opts out. Names are stripped/lowercased; unknown names raise `ValueError`. See [accepted values](Kernel-Backends-Reference#rocm-quantization-blas-is-not-an-inference-backend). |
| `cpu_pack_workers`, `cpu_pack_start_method` | `None` each | Use platform defaults for [CPU packing](Memory-Offload-and-Multi-GPU#devicethreadpool-and-auxiliary-workers). Set workers to 0 or 1 for serial execution. Choose `spawn`, `forkserver`, or `fork` where supported. |
| `metal_linalg`, `mlx_grid_fit`, `mlx_gptq_block` | `True` each | Allow eligible Metal linear algebra, standalone weight grid fitting, and GPTQ/GPTAQ block updates. Set the corresponding field to `False` to reproduce a former disable switch. |
| `pool_prewarm`, `linear_prewarm`, `quantize_prewarm` | `True` each | Prewarm the source quantization worker pool, accelerator linear libraries, and quantization payloads respectively. |
| `machete_offline` | `False` | Require a verified local CUTLASS source cache when Machete would otherwise download sources. |
| `nf12_hip_force_dot_fallback` | `False` | Force the fallback dot product when building the NF12 HIP extension. |
| `tt_cooldown_secs`, `tt_gddr_soft_limit_c`, `tt_gddr_max_wait_secs` | `None` each | Tenstorrent thermal pacing defaults to a 5-second cooldown, an 80 °C GDDR soft limit and a 900-second maximum wait. Overrides must be nonnegative. |
| `image_fetch_max_bytes`, `image_fetch_max_pixels` | `None` each | Remote image limits default to 32 MiB and 67,108,864 pixels. Positive integer overrides apply when the caller omits the corresponding limit. |
| `kernel_rebuild` | `False` | Force a [JIT rebuild](Troubleshooting-and-FAQ#inspect-or-rebuild-an-extension-without-loading-a-model) and bypass cached build failures. |
| `nvcc_compile_level` | `None` | Keep the extension's C++ and CUDA optimization level (usually `O3`). Choose `O0`–`O3` or remove the flag with `NONE`, `NOOPT`, `NO_OPT`, `OFF`, `DISABLE` or `0`. An empty string restores the default. |
| `torch_ops_lock_timeout` | `None` | Override the adaptive JIT lock wait of `max(600.0, 5.0 * compile_baseline_seconds)` with a nonnegative number of seconds. |
| `cpu_workers`, `cuda_workers`, `max_packers`, `floatx_cpu_threads` | `None` each | Platform/size-derived counts; explicit counts must be positive integers. |
| `pool_intraop_threads` | `None` | Divide the caller's Torch intra-op budget across device-pool workers at pool construction, minimum one per worker. `0` keeps inherited teams; positive integers pin a per-worker team size. Also exposed by `RuntimeConfig`; changing this setting at a later load rebuilds the singleton pool. See [pool lifetime](Memory-Offload-and-Multi-GPU#devicethreadpool-and-auxiliary-workers). |
| `floatx_cpu_native_fp8`, `floatx_cpu_simd_level` | `False`, `2` | Native CPU FP8 candidate and SIMD preference (0 scalar, 1 AVX2/F16C, 2 AVX512), with actual ISA checks. |
| `swordfish_deterministic`, `swordfish_dense_m` | `False`, `0` | Deterministic reduction and dense-tier crossover; zero keeps measured per-SM heuristics. |

See [GGUF tuning](GGUF#runtime-controls-and-edge-cases) and [Paro](ParoQuant) for their additional field defaults, and the [complete kernel policy reference](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/docs/kernel-config.md) plus [source dataclass](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/utils/kernel.py) for EXL3 capture/telemetry and all other fields. Booleans require actual `bool` values, not `0`/`1` or environment-style strings. Wrong types and out-of-range values raise instead of silently falling back. Optional launch choices accept `None` or their listed integer choices.

#### Base normalization sequence and limits

The base `__post_init__` first normalizes `auto_dtype_cast`, telemetry, MSE and nullable `sym`, then validates boolean fields; normalizes method, format family, pack dtype, and bits; verifies allowed method/export formats; normalizes fallback; checks bit choices; auto-routes GPTQ with any 5/6/7-bit global or positive dynamic layer to `GPTQ_P`; moves negative dynamic rules first; normalizes layer bits/group sizes; resolves `desc_act`; validates activation-stream constraints and `meta`; normalizes adapters; disables offload for rotation; creates the offload directory; then normalizes placement strategies, GC, MoE and calibration storage devices.

The declared base bit choices are `[2, 3, 4, 5, 6, 7, 8]`. Without a method-specific table, the generic bit parser recognizes 1..8 and NF12's 12; base/concrete metadata still restricts the chosen method (for example, base GPTQ rejects 1 and 12). Group-size validation is **not** a whitelist of the sizes shown in its error text: it rejects only values other than -1 that are <=0. A kernel may impose an actual whitelist or divisibility requirement. `sym`, `true_sequential`, `lm_head`, `compile`, `offload_to_disk`, `keep_processor_logs`, `auto_forward_data_parallel`, and `wait_for_submodule_finalizers` require actual booleans, not strings or integers. `pack_impl` and `rotation` retain their separate validation limits.

#### Automatic source storage

```python
from gptqmodel import AutoDtypeCast, QuantizeConfig

config = QuantizeConfig(auto_dtype_cast=AutoDtypeCast.AUTO_NF12)
dense_source_config = QuantizeConfig(auto_dtype_cast="off")
```

`AutoDtypeCast` is exported from `gptqmodel` and `gptqmodel.quantization`. Its values are `AUTO_NF12="auto_nf12"` (default) and `OFF="off"`; the base normalization hook converts exact strings to the enum and rejects unknown values. This field is distinct from `AutoModuleDecoderConfig.target_dtype` and from `METHOD.NF12`/`FORMAT.NF12`.

The policy targets materialized, aligned `[N, K]` matrices (`N % 16 == 0`, `K % 64 == 0`) in exact `nn.Linear`, calibration `HookedLinear`, and selected `nn.Embedding` modules with `max_norm=None`. It requires NVIDIA SM80+ or supported AMD RDNA4 HIP execution. BF16 is lossless; FP16 qualifies only when every bit survives an FP16 → BF16 → FP16 round trip. Unsupported modules/devices/shapes/dtypes remain dense. Native floatx forward plans take precedence, and an NF12 output-method run is not repacked by this policy. The original dtype and bits are restored before source quantization; a packed calibration forward does not promise identical GEMM rounding or a lower whole-run memory peak. See [NF12 source storage](NF12#automatic-nf12-source-storage-during-quantization) for handoff, EoRA, hook preservation, diagnostics, and runtime requirements.

#### Concrete defaults and lifecycle

| Class | Method | Initial/default format | Bits | Group size | Resolved desc_act | Calibration dataset required by config? |
| --- | --- | --- | --- | --- | --- | --- |
| `BaseQuantizeConfig` | GPTQ | GPTQ | 4 | 128 | True | Yes |
| `GPTQConfig` / bare factory | GPTQ | GPTQ | 4 | 128 | False | Yes |
| `ADMMQConfig` | ADMMQ | GPTQ | 4 | 128 | False | Yes |
| `RTNConfig` | GPTQ | GPTQ | 4 | 128 | False | No |
| `AWQConfig` | AWQ | GEMM | 4 | 128 | False | Yes |
| `QQQConfig` | QQQ | QQQ | 4 | 128 | False | Yes |
| `VPTQConfig` | VPTQ | VPTQ | derived, default 2 | -1 | False | Yes |
| `LLVQConfig` | LLVQ | LLVQ | 2 (fixed) | -1 | False | Yes |
| `TetraConfig` | TETRA | TETRA | 2 (fixed) | -1 | False | Yes |
| `TWLAConfig` | TWLA | TWLA | 2 (fixed) | 128 | False | Yes |
| `ParoConfig` | PARO | PARO | 4 | 128 | True (base default) | Yes |
| `EXL3Config` | EXL3 | EXL3 | 3 | forced -1 | forced False | Yes |
| `CPTCConfig` | CPTC (`cptc`) | CPTC (`cptc`) | 4 | -1 | False | Only with `yaqa=True` |
| `FTQConfig` | FTQ (`ftq`) | FTQ (`ftq`) | 4 | -1 | False | No |
| `FITQConfig` | FITQ (`fitq`) | FITQ (`fitq`) | 3 | -1 | False | Yes |
| `FP8Config` (load-only) | FP8 | float8_e4m3fn | 8 | forced -1 | forced False | Not applicable |
| `NVFP4Config` | NVFP4 (`nvfp4`) | NVFP4 (`nvfp4`) | 4 | fixed 16 | False | Yes |
| `NF12Config` | NF12 (`nf12`) | NF12 (`nf12`) | 12 | forced -1 | forced False | No |
| `TTBlockfloatConfig` | TT_BLOCKFLOAT (`tt-blockfloat`) | TT_BLOCKFLOAT (`tt_blockfloat`) | 4 | forced 16 | forced False | Inference/export only; normal `quantize()` rejects it |
| `BitsAndBytesConfig` | BITSANDBYTES | fp4 for 4-bit; int8 for 8-bit | 4 | forced -1 | forced False | No |
| `GGUFConfig` | GGUF | q_0 for default 4-bit | 4 | fixed -1 | fixed False | No |

These are config lifecycle flags (`requires_calibration_dataset()` is the negation of `uses_weight_only_lifecycle()`), not a claim that every model/backend can run without other initialization data.

### TelemetryConfig

| Field | Type | Default | Normalization |
| --- | --- | --- | --- |
| `device` | `bool` | `False` | Detailed device diagnostics. Must be an actual bool, not an integer or truthy string. |

Base configuration accepts a typed TelemetryConfig or a dictionary, and rejects other types. Diagnostics do not define the stored weight layout or calibration-resume identity.

### Activation stream sub-configs

These policies change activation operands, not INT4 weight packing. Policy classes are defined in `gptqmodel.quantization.config`.

#### ActivationConfig

| Field | Type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `mode` | `str` | `"w4afp8"` | Exactly w4afp8 or w4a_nvfp4. FP8 carries E4M3 codes plus one FP32 scale per token; NVFP4 carries E2M1 codes, one E4M3 scale per 16 elements, and one FP32 global scale per tensor. |
| `recipe` | `Optional[str]` | `None` | Forbidden for FP8. For NVFP4, None resolves to least_squares. |
| `attention` | `Optional[ActivationAttentionConfig]` | `None` | Attention-group override; only on an NVFP4 stream. |
| `mlp` | `Optional[ActivationMlpConfig]` | `None` | Selected MLP decoder layers promoted to FP8; only on an NVFP4 stream. |
| `global_scales` | `Optional[Dict[str, float]]` | `None` | NVFP4-only nonempty calibrated producer→scale map. Keys must start with model.layers.; values must be positive finite int/float, not bool, and remain positive finite after FP32 rounding. |

Canonical recipes are nvidia, nvidia_headroom, four_six, least_squares, least_squares_headroom, least_squares_grid. The recipe helper expands legacy lsq/lsq_headroom/lsq_grid. Global calibrated scales disallow headroom recipes, including an attention override using headroom. Appropriate W4A backend/hardware support is still required; see [FP8 and NVFP4](FP8-and-NVFP4).

`ActivationConfig.from_value(value)` accepts None, an existing object, a mode string, or a dictionary. Dictionary parsing requires mode and rejects unknown keys. Nested attention/MLP values must be dictionaries with required keys. Base configuration serializes the policy back into a canonical dictionary, omitting absent values.

#### ActivationAttentionConfig

| Field | Type | Default | Normalization |
| --- | --- | --- | --- |
| `mode` | `str` | `"w4afp8"` | w4afp8 or w4a_nvfp4. |
| `recipe` | `Optional[str]` | `None` | FP8 forbids it. NVFP4 requires a resolved recipe; the outer dictionary parser inherits the stream recipe if this key is omitted. Direct construction must supply it. |

#### ActivationMlpConfig

| Field | Type | Default | Normalization |
| --- | --- | --- | --- |
| `mode` | `str` | `"w4afp8"` | Only w4afp8 is accepted. |
| `layers` | `Tuple[int, ...]` | `()` | Supply a nonempty list/tuple of unique nonnegative int indices, excluding bool. Duplicates raise, accepted indices sort into a tuple. The bare default constructor therefore raises. |

#### Base activation constraints

An activation stream requires METHOD.GPTQ, GPTQ/GPTQ_V2 format, bits=4, group_size=128, sym=True, desc_act=False, pack_dtype=torch.int32, lm_head=False. Dynamic dictionaries cannot override bits, sym, group_size or desc_act. EXL3's separate post-init does not apply the base activation check; this omission is not evidence of stream support there.

```python
from gptqmodel.quantization import GPTQConfig

config = GPTQConfig(activation={
    "mode": "w4a_nvfp4",
    "recipe": "least_squares",
    "attention": {"mode": "w4afp8"},
    "mlp": {"mode": "w4afp8", "layers": [0, 1]},
})
```

### PreProcessorConfig and preprocessing descriptors

`PreProcessorConfig` extends the base and is inherited by GPTQ, AWQ, RTN, QQQ, VPTQ, Paro, FP8, NF12, CPTC, FTQ, BitsAndBytes, GGUF and EXL3. EXL3 normalizes preprocessing in its own post-init rather than calling the full base hook.

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `preprocessors` | `Optional[List[Union[BasePreProcessorConfig, Dict[str, Any], str]]]` | `list()` | Ordered preprocessing list. Entries normalize to BasePreProcessorConfig objects. None becomes an empty list; duplicate codes are rejected. |
| `smoother` | `Optional[Union[SmootherConfig, SmoothMethod, Dict[str, Any], str]]` | `None` | SmootherConfig, SmoothMethod, dict, string, or None. Overrides the legacy smooth alias; an enabled smoother is placed last in preprocessors. |
| `smooth` | `Optional[Union[SmoothMethod, Dict[str, Any], str]]` | `None` | Optional SmoothMethod/string/dict. In PreProcessorConfig this is a legacy alias for smoother; in Fallback/WeightOnlyConfig it configures that flow only. |

`smoother` wins over `smooth`. If neither is supplied, an existing SmootherConfig in the list becomes the smoother. All smoother entries are removed and the selected smoother is appended last; non-smoother order is preserved. Duplicate remaining `code` values raise. Preprocessors serialize as `meta.preprocessors` when the class's metadata hook calls the parent hook; see the serialization caveats below.

Entries can be typed descriptors, SmoothMethod objects, recognized code strings, smoothing-name strings, or dictionaries. `preprocessors` itself must be a list or None.

#### BasePreProcessorConfig

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `code` | `ClassVar[str]` | `''` | Class-level serialized preprocessing identifier; not a dataclass constructor parameter. |

#### SmootherConfig

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `code` | `ClassVar[str]` | `PreProcessorCode.SMOOTHER.value` | Class-level serialized preprocessing identifier; not a dataclass constructor parameter. |
| `smooth` | `Optional[SmoothMethod]` | `None` | Optional SmoothMethod/string/dict. In PreProcessorConfig this is a legacy alias for smoother; in Fallback/WeightOnlyConfig it configures that flow only. |

#### AutoModuleDecoderConfig

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `code` | `ClassVar[str]` | `PreProcessorCode.AUTO_MODULE_DECODER.value` | Class-level serialized preprocessing identifier; not a dataclass constructor parameter. |
| `source_dtype` | `str` | `'auto'` | Automatic dtype detection only: auto after strip/lower. |
| `target_dtype` | `Union[str, torch.dtype]` | `torch.bfloat16` | Decoder target: torch.float16 or torch.bfloat16; accepts float16/half/fp16 and bfloat16/bf16 strings. |
| `passthrough_forward_policy` | `str` | `'native'` | native or decode after strip/lower; native tries an execution view and decode is the portable fallback. |
| `passthrough_save_policy` | `str` | `'decode'` | Only decode is accepted: artifacts contain ordinary dense/quantized weights, never runtime wrapper objects. |

For native floatx source quantization, the loader creates a decoder with the resolved FP16 or BF16 model dtype if you omit the descriptor. If you supply one, its `target_dtype` must match the model dtype. For example, use `AutoModuleDecoderConfig(target_dtype=torch.float16)` for an FP16 model. [Loader](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/models/loader.py)

#### TensorParallelPadderConfig

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `code` | `ClassVar[str]` | `PreProcessorCode.TENSOR_PARALLEL_PADDER.value` | Class-level serialized preprocessing identifier; not a dataclass constructor parameter. |

`TensorParallelPadderConfig` has no instance tuning fields: padding is derived from module weight shapes. `BasePreProcessorConfig.to_dict()` emits `{"code": self.code}`. `SmootherConfig` adds a serialized `smooth` descriptor. Decoder serialization emits canonical dtype strings.

The dictionary preprocessor normalizer currently forwards only `source_dtype` and `target_dtype` to `AutoModuleDecoderConfig`; use a typed descriptor if you need a non-default forward policy. The descriptor itself validates `passthrough_forward_policy` and `passthrough_save_policy`.

### GPTQConfig

Inherits `PreProcessorConfig`; adds the following fields. Supported exports are GPTQ, GPTQ_V2, GPTQ_P, MARLIN and BITBLAS at the config level. The model quantization entry point rejects new MARLIN-format quantization: use GPTQ and select the Marlin runtime instead.

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `damp_percent` | `Optional[float]` | `None` | Hessian diagonal damping fraction: None becomes 0.05 for both GPTQ and QQQ; must satisfy 0 < value < 1. |
| `damp_auto_increment` | `Optional[float]` | `None` | Damping retry increment: None becomes 0.01 for GPTQ or 0.001 for QQQ. An explicit value must be finite and nonnegative. |
| `act_group_aware` | `Optional[bool]` | `None` | Activation-group-aware ordering; None becomes True only for METHOD.GPTQ. Mutually exclusive with desc_act=True, and disabled with a warning when `group_size <= 0` (one group spans the whole input, so there is nothing to reorder). See ordering rules. |
| `static_groups` | `bool` | `False` | Use fixed group assignments during GPTQ quantization rather than recomputing groups under activation ordering. |
| `gptaq` | `Optional[GPTAQConfig]` | `None` | Optional GPTAQConfig/dict using a full-precision reference path for calibration-error correction. |
| `foem` | `Optional[FOEMConfig]` | `None` | Optional FOEMConfig/dict for FOEM error correction; see alpha/beta semantics and serialization caveat. |
| `g2ptq` | `Optional[G2PTQConfig]` | `None` | Enables [G2PTQ](#g2ptqconfig) for a calibrated GPTQ run. Accepts a config object, dictionary, or boolean. |
| `jointq` | `Optional[JointQConfig]` | `None` | Enables [JointQ](#jointqconfig) for calibrated symmetric GPTQ. Accepts a config object, dictionary, or boolean. |
| `moequant` | `Optional[MoEQuantConfig]` | `None` | Enables [MoEQuant](#moequantconfig-and-ebssconfig) expert-affinity capture, self-sampled calibration, or both. |
| `gsq` | `Optional[GSQConfig]` | `None` | Optional GSQConfig/dict for opt-in Gumbel-Softmax refinement of scalar GPTQ export; see GSQConfig constraints below. |
| `gsq_training` | `Optional[GSQTrainingConfig]` | `None` | Optional GSQTrainingConfig/dict selecting the staged dense-Llama/Qwen3 block-training recipe; mutually exclusive with enabled `gsq`. |
| `mock_quantization` | `bool` | `False` | Skip heavy quantization computations for fast loading/structure validation. Not a quality or accuracy mode. |
| `hessian` | `Optional[HessianConfig]` | `HessianConfig()` | HessianConfig/dict/None; None creates default chunking/staging configuration. |

#### Activation ordering

Ordinary GPTQ defaults to `desc_act=False, act_group_aware=True`. Explicit `desc_act=True` with no explicit group-aware setting automatically disables group awareness with a warning. Explicitly enabling both raises. A `group_size <= 0` — one group spanning the whole input — likewise disables `act_group_aware` with a warning even when it was set explicitly, since the flag only permutes channels inside a quantization group; older revisions rejected that combination at quantization time. Non-GPTQ descendants default group awareness to False. This is different from constructing `BaseQuantizeConfig()` directly.

#### GPTAQConfig

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `alpha` | `float` | `0.25` | Finite, nonnegative error-correction coefficient. |
| `device` | `Union[str, torch.device]` | `'auto'` | Full-precision reference path placement; nonempty string (default auto) or torch.device. |

#### FOEMConfig

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `alpha` | `float` | `0` | Finite, nonnegative error-correction coefficient. |
| `beta` | `float` | `0.2` | Finite, nonnegative FOEM correction coefficient. `alpha=beta=0` reduces to GPTQ. `beta=0` with `alpha>0` is GPTAQ-style correction. |
| `device` | `Union[str, torch.device]` | `'auto'` | Full-precision reference path placement; nonempty string (default auto) or torch.device. |

Legacy GPTAQ booleans normalize as False → None and True → `GPTAQConfig`, preserving valid `meta.gptaq_alpha` and `meta.gptaq_memory_device` from 5.4.x checkpoints. Boolean FOEM follows the same on/off contract. In per-module `dynamic` rules, `gptaq` and `foem` also accept `True` to use their default config or `False` to disable that stage for the matching module. Config objects and dictionaries remain the preferred API for setting individual fields. [Per-module config resolution](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/looper/gptq_processor.py)

The `alpha` and `beta` constructors accept integers and floats and normalize them to floats. They reject booleans, negative numbers, NaN, and infinity with `ValueError`. The same numeric validation applies to `MSEConfig.norm` and to a non-`None` Hessian sink cap. See the [config implementation](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/config.py).

GPTAQ/FOEM native capture is forward-only and keeps source modules dense. The run requests capture when a top-level or dynamic GPTAQ or FOEM setting has positive `alpha`. FOEM's `beta` correction also applies to the first column of each subsequent quantization block. [Native capture config](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/config.py) · [Block-boundary correction](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/docs/fp8-save-offload.md)

#### G2PTQConfig

Set `GPTQConfig(g2ptq=G2PTQConfig(...))` or pass a dictionary with the fields below. `g2ptq=True` uses the defaults. `False` or `None` disables the solver. Enabled G2PTQ is incompatible with GPTAQ, FOEM, JointQ, and enabled per-linear or staged GSQ.

| Field | Default | Meaning and normalization |
| --- | --- | --- |
| `alpha_mse` | `0.01` | Finite, nonnegative trust-region budget for the block-output MSE objective. |
| `alpha_kl` | `0.05` | Finite, nonnegative trust-region budget for modules using the KL objective. |
| `num_groups` | `4` | Positive integer count of output-channel groups, with one Hessian per group. The solver uses one group if the count does not divide a module's output width. |
| `kl_last_block` | `True` | Uses KL on the final Transformer block when the model can project its output to logits, and on a separately quantized output head. Set `False` to use MSE for both. |
| `seed` | `0` | Nonnegative integer seed for block-refresh Fisher noise and KL label sampling. The replay derives draws from this seed and the layer index, independently of the global PyTorch RNG. |

Enable `g2ptq` on the run config before using `dynamic` rules to change its settings for matched modules. Within a subset, modules with different effective objectives or seeds replay separately. Set `"g2ptq": False` in a rule to use plain GPTQ for those modules. The run-level settings, including `seed`, are saved in `meta.g2ptq`. [Config implementation](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/config.py).

#### JointQConfig

Set `GPTQConfig(jointq=JointQConfig(...))` to refine a calibrated symmetric integer GPTQ solution at 2–8 bits. `jointq=True` uses the defaults. A `dynamic` rule can set a config object, dictionary, or `True` to enable it for matching modules, or `False` or `None` to disable it. Each module's effective config is validated after overrides. The run-level settings round-trip through `meta.jointq`. See [JointQ fields and defaults](JointQ#configuration) and [supported combinations](JointQ#compatibility-and-solve-cost).

#### MoEQuantConfig and EBSSConfig

`GPTQConfig` and `AWQConfig` accept a `MoEQuantConfig` object, dictionary, or boolean in the run-level `moequant` field. `True` selects `MoEQuantConfig()`, which enables AGQ only and is valid for GPTQ. `False` and `None` disable MoEQuant. Import `MoEQuantConfig` and `EBSSConfig` from `gptqmodel` or `gptqmodel.quantization`.

| `MoEQuantConfig` field | Default | Meaning |
| --- | --- | --- |
| `agq` | `True` | Affinity-Guided Quantization for routed GPTQ experts. Requires a boolean. Use `False` with AWQ. |
| `ebss` | `None` | Expert-Balanced Self-Sampling. Accepts an `EBSSConfig`, dictionary, or boolean. `True` uses the defaults below. `False` disables self-sampling. |

| `EBSSConfig` field | Default | Meaning |
| --- | --- | --- |
| `num_sentences` | `128` | Positive integer number of calibration sequences to generate. |
| `seq_len` | `512` | Positive integer token count per generated sequence. The search checks this against the model config's `max_position_embeddings` when it exposes a positive integer limit. |
| `width` | `4` | Positive integer beam width. |
| `temperature` | `1.2` | Finite positive divisor for the expert-imbalance term in the beam score. |
| `seed` | `0` | Nonnegative integer seed for sampling the initial token of each sequence. |

Enable at least one technique. The `moequant` key is rejected inside `dynamic`. GPTQ rejects enabled MoEQuant with `gptaq`, `foem`, `g2ptq`, enabled `gsq` or `gsq_training`, `mock_quantization`, or a W4A `activation` stream. AWQ requires EBSS with `agq=False` and rejects enabled `gsq` or `gsq_training`. The saved checkpoint's `meta.moequant` records the normalized settings. See [MoE calibration recipes](Multimodal-and-MoE-Models#calibrate-with-moequant) and [the config implementation](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/config.py).

#### HessianConfig

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `chunk_size` | `Optional[int]` | `None` | Maximum staged rows per Hessian chunk. Requires a positive integer when set and rejects booleans. |
| `sink_row_cap_median_multiple` | `Optional[float]` | `4.0` | Finite, nonnegative Hessian row-norm cap in GPTQ, GPTAQ, and FOEM for `desc_act=True` and `act_group_aware=False`. The threshold is `min(p99.9, multiple × median)` from the whole batch's row norms. `0` or `None` disables it. GPTAQ and FOEM apply the same row factors to paired native activations. Serialized with Hessian settings. |
| `chunk_bytes` | `Optional[int]` | `None` | Staging budget in bytes. Requires a positive integer when set and rejects booleans and strings. |
| `staging_dtype` | `Union[str, torch.dtype]` | `torch.float32` | Hessian staging dtype: float32, float16, or bfloat16, as a torch dtype or lowercased string. BF16 inputs are never narrowed to FP16 staging: retain BF16 if supported on the target, otherwise use FP32 to avoid range overflow. |
| `dedup_shared_inputs` | `bool` | `True` | Collect statistics once for compatible explicit model-tree `:in=<tag>` groups and copy to peers in GPTQ, ADMM-Q, GPTAQ, FOEM, JointQ, QQQ, and VPTQ. Set `False` to collect independently. MACaQ and eligible EXL3 captures deduplicate without a `HessianConfig` switch. QQQ GSQ and already-shared EXL3 aliases are excluded. |

#### MSEConfig

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `norm` | `float` | `0.0` | Finite, nonnegative exponent applied to absolute reconstruction errors. Search is active when `norm > 0`. |
| `grid_budget` | `Optional[Union[int, str]]` | `None` | Candidate-chunk workspace target for GPTQ, ADMM-Q, OSTQuant, QQQ, and RTN. Nonnegative byte int, numeric string, or K/M/G postfix string with optional B. None selects the device default. |
| `clip_grid_budget` | `Optional[Union[int, str]]` | `None` | AWQ clip-grid per-scratch-buffer target, using the same units/defaults as grid_budget. Not a process-wide memory cap. |

GPTAQ and FOEM device validation only requires a nonempty string or `torch.device`; it does not resolve `auto` at config construction. FOEM's documented special cases are alpha=beta=0 (GPTQ), alpha>0/beta=0 (GPTAQ), alpha=0/beta>0 (FOEM), and both positive (combined).

Config construction rejects non-default MSE fields outside the chosen method, including in `dynamic` rules. GPTQ, ADMM-Q, OSTQuant, QQQ, and RTN accept `norm` and `grid_budget`. AWQ accepts `clip_grid_budget` model-wide and in matching `dynamic` rules. For AWQ, an omitted budget in a dictionary rule inherits the model-wide value. An explicit zero overrides it. Recipes without either search, such as GGUF and BitsAndBytes, reject non-default MSE fields. Loading an older checkpoint warns and drops an affected `mse` entry in full when it contains unsupported fields.

In the shared Torch shrink grid used by GPTQ, ADMM-Q, OSTQuant, QQQ, and RTN, candidate scoring normalizes residuals per row before applying `norm`. This reduces underflow that can make small-magnitude rows keep their original range at high exponents. See [quantizer parameter selection](GPTQ#3-quantizer-parameter-selection-and-the-shrink-grid).

MSE budgets are binary units: `"256M"` is 256 MiB, `"1GB"` is 1 GiB, and digit-only strings are bytes. Negative integers, booleans, fractional-unit strings and unsupported units raise. None selects **16 MiB on CPU, 256 MiB on other devices**. Zero requests single-candidate chunking (and one-token AWQ product tiles). Budgets size individual chunks/buffers; they cannot cap total memory or make a minimum candidate smaller than its required workspace. `bool(MSEConfig)` tests `norm > 0`.

AWQ further caps the resolved clip budget when the active allocator has a finite `max_split_size_mb`: the cap is `max(1 MiB, split_limit - 2 MiB)`. This leaves rounded scratch segments splittable and reusable across projections. It only changes clip-search chunk sizes; no split limit means no additional cap. See [AWQ scratch sizing](AWQ#configuration-reference).

#### GSQConfig

Optional Gumbel-Softmax refinement of an existing scalar grid, accepted on `GPTQConfig`, `AWQConfig`, `RTNConfig`, `QQQConfig`, and `ParoConfig` as a `GSQConfig`, a dictionary, or `None`. Per-method format/bit constraints are validated on the owning config; see [GSQ](GSQ).

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `enabled` | `bool` | `False` | Master switch; must be bool. |
| `steps` | `int` | `100` | Refinement steps per layer; integer >= 1. |
| `candidates` | `int` | `33` | Hard-code candidates per row chunk; integer >= 2. |
| `seed` | `int` | `7` | Refinement RNG seed; integer >= 0. |
| `learning_rate` | `float` | `0.1` | Candidate optimizer rate; finite positive. |
| `temperature_start` | `float` | `1.0` | Initial Gumbel-Softmax temperature; finite positive. |
| `temperature_end` | `float` | `0.1` | Final temperature; finite positive. |
| `max_candidate_bytes` | `int` | `64 * 1024**2` | Candidate-bank byte budget per output-row chunk; integer >= 1. Not a total-memory cap. |
| `learn_scales` | `bool` | `False` | Tune stored scales where the method permits; rejected by QQQ and Paro. |
| `modules` | `Optional[Tuple[str, ...]]` | `None` | Nonempty sequence of PCRE regexes restricting refinement to matching module full names; each must compile. |

#### GSQTrainingConfig

Opt-in staged dense-Llama block training, accepted on `GPTQConfig` (initializer `gptq`/`rtn`) and `AWQConfig` (initializer `awq`). Dictionary input is normalized; on `AWQConfig` a missing `initializer` defaults to `awq`. Full staged-path requirements are on [GSQ](GSQ).

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `enabled` | `bool` | `False` | Master switch; must be bool. |
| `initializer` | `str` | `'gptq'` | `gptq`, `rtn`, or `awq`; must match the owning config's method. |
| `optimizer` | `str` | `'lion'` | `lion` or `adamw`. |
| `seed` | `int` | `7` | Training RNG seed; integer >= 0. |
| `epochs` | `int` | `20` | Reconstruction epochs per stage; integer >= 1. |
| `batch_size` | `int` | `64` | Documents per training batch; integer >= 1. |
| `microbatch_size` | `int` | `2` | Microbatch documents; integer >= 1 and <= `batch_size`. |
| `qk_steps` | `int` | `2000` | Update steps for the Q/K stage; integer >= 1. |
| `damp_percent` | `float` | `0.01` | Staged Hessian damping fraction; finite nonnegative. Renamed `qk_damp_percent` by `training_kwargs()`. |
| `assignment_lr` | `float` | `1e-4` | Assignment learning rate; finite positive. |
| `scale_lr` | `float` | `5e-5` | Scale learning rate; finite positive. |
| `weight_decay` | `float` | `1.0` | Optimizer weight decay; finite nonnegative. |
| `betas` | `tuple[float, float]` | `(0.9, 0.95)` | Two optimizer moments, each in [0, 1). |
| `temperature` | `tuple[float, float]` | `(2.0, 0.05)` | (start, end) sampling-temperature endpoints; both positive. |
| `multiplier` | `tuple[float, float]` | `(100.0, 500.0)` | (start, end) logit-scale multiplier endpoints; both positive. |
| `warmup_steps` | `int` | `0` | LR warmup steps; integer >= 0. |
| `min_lr` | `float` | `0.1` | Final LR fraction; finite, <= 1. |
| `decay` | `str` | `'cosine'` | LR decay: `cosine`, `linear`, or `constant`. |
| `restore_best` | `bool \| None` | `None` | `None` auto-selects the best held-out validation epoch when validation batches exist (else the last epoch); `True` requires validation batches every stage; `False` always exports the last epoch. |

### ADMMQConfig

Use `ADMMQConfig(...)` from `gptqmodel` or `gptqmodel.quantization`, or select it through `QuantizeConfig(method="admmq", ...)`. It extends `GPTQConfig` and requires calibration. The default is symmetric 4-bit with `group_size=128`, `desc_act=False`, and `act_group_aware=False`. The config accepts 3–8 bits. GPT-QModel rejects 2 bits in the run config, in `dynamic` overrides, and when loading older ADMM-Q checkpoints. Requested 5-, 6-, or 7-bit layers automatically select `FORMAT.GPTQ_P` when the requested format is GPTQ or GPTQ_V2. Verify bit-width and layout support in the selected backend. See the [quantize, save, and reload example](GPTQ#enable-admm-q).

| Field | Resolved default | Effect |
| --- | --- | --- |
| `damp_percent` | `0.01` | Applies Hessian damping once. Keep `damp_auto_increment=0`. |
| `mse` | `MSEConfig(norm=2.0)` at 3 bits, `MSEConfig(norm=0.0)` at 4–8 bits | Omit the field or pass `None` to resolve the primary grid from the run's `bits`. Use `mse=0` to start with amax or set a positive `norm` to start with an MSE shrink grid. Grid fitting uses the configured `grid_budget`. |
| `grid_search` | `"fallback"` | `"fallback"` retries the other standard grid after RTN fallback or a numerical failure. `"always"` evaluates both standard starts and selects the lower final objective. `"off"` uses only the primary grid. The alternate is available when `mse.norm` is `0.0` or `2.0`. |
| `max_iter` | `300` | Caps the number of ADMM iterations. |
| `rho` | `0.1` | Initial ADMM penalty before any per-layer override from `adaptive_penalty`. |
| `rho_update` | `1.1` | Penalty growth multiplier before any per-layer override from `adaptive_penalty`. Must be greater than 1. |
| `update_iter` | `3` | Iterations between penalty updates and reconstruction-error samples. |
| `switch_iter` | `30` | Earliest completed iteration eligible for early stopping. |
| `early_stop_tol` | `1e-6` | Early-stop threshold for the relative squared change in the discrete iterate. |
| `adaptive_penalty` | `True` | Compute the preconditioned Hessian's condition number from its float64 eigenvalues. Above `5e4`, use `rho=0.05`, or `rho=0.01` above `3e5`. Both use `rho_update=1.05`. Set `False` to use the configured `rho` and `rho_update` at every layer. |
| `stagnation_window` | `4` | Number of reconstruction-error samples compared for stagnation. |
| `stagnation_tol` | `1e-3` | Relative improvement below which the error is treated as stagnant. |
| `refresh_on_stagnation` | `True` | Allows one grid-refit attempt per solve start. |
| `refresh_accept_rel` | `0.0` | Requires a strict projection-error improvement beyond this relative margin. Valid in `[0, 1)`. |
| `pairswap_mode` | `"always"` | Also accepts `"off"` and `"auto"`. Auto uses the same float64 condition number and runs PairSwap when it exceeds `pairswap_condition_threshold`. |
| `pairswap_rounds` | `5` | PairSwap rounds. Zero skips refinement. |
| `pairswap_pairs` | `64` | Candidate disjoint column pairs scored per batch. |
| `pairswap_batch` | `64` | Maximum batches per round. |
| `pairswap_seed` | `0` | Seed for candidate-pair sampling. |
| `pairswap_condition_threshold` | `5e4` | Condition-number threshold for `pairswap_mode="auto"`. |

Use `dynamic` rules to adjust solver settings such as `adaptive_penalty` and `grid_search` for matched modules. A rule that changes `bits` inherits the run's resolved `mse` unless it also sets `mse`. The same compatibility restrictions apply to those rules. ADMM-Q rejects activation streams and enabled `gptaq`, `foem`, `g2ptq`, `gsq`, `gsq_training`, `mock_quantization`, `static_groups`, and `act_group_aware`. Set `desc_act=True` for classic activation ordering. The writer stores run-level solver settings under `meta` and keeps the GPTQ inference family. Restoring an older supported checkpoint uses the defaults for omitted settings, including `adaptive_penalty=True` and `grid_search="fallback"`. [Config implementation](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/config.py) · [Solver implementation](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/admmq.py)

### OstQuantConfig

Use `OstQuantConfig(...)` from `gptqmodel` or `QuantizeConfig(method="ostquant", ...)`. The config extends `GPTQConfig`, defaults to `FORMAT.GPTQ` and `desc_act=False`, and requires symmetric weight quantization and calibration. Setting `desc_act=True` raises `ValueError` because reordering columns by activation magnitude would make the GPTQ solve use a different grid from OSTQuant training. For the paper's W4A16 recipe, set `bits=4` and use the default per-channel weight grid (`group_size=-1`). An explicit grouped grid is supported with a warning. It can match or underperform plain GPTQ.

| Field | Default | Behavior |
| --- | --- | --- |
| `ost_steps` | `150` | Number of transformation optimization steps. `0` fuses the initialized transforms. |
| `ost_learning_rate` | `0.01689753172873217` | Initial learning rate for orthogonal transforms. |
| `ost_scaling_learning_rate` | `0.0017898822675917248` | Initial learning rate for the diagonal scaling parameters. |
| `ost_kl_top` | `1000` | Number of teacher classes for the KL-Top distillation loss. |
| `ost_batch_size` | `8` | Calibration rows contributing to one transform optimizer step. |
| `ost_micro_batch_size` | `1` | Maximum calibration rows per transform forward/backward pass and in the post-fusion logit check. |
| `ost_teacher_cache` | `"auto"` | Reuse the frozen teacher's top-k logits for repeated calibration rows. `"auto"` uses host memory within budget. `"cpu"` and `"device"` select host memory and the training device, respectively. `"none"` disables caching. |
| `ost_teacher_cache_max_mb` | `2048` | Positive integer in MiB. Bounds the cache in `"auto"` mode. For explicit placement, exceeding the estimate threshold logs a warning and keeps the requested placement. |
| `ost_seed` | `42` | Seed for initialization and calibration batch order. |
| `ost_womi` | `True` | Enables Weight Outlier Minimization Initialization. |
| `ost_neutrality_tol` | `0.01` | Base relative logit error tolerance for the post-fusion check. The effective limit is the base value for FP16 and FP32 weight storage and eight times the base value for BF16 (`0.08` by default). |
| `ost_stage_fused_checkpoint` | `False` | Boolean, used only during quantization. After fusion, write a temporary safetensors checkpoint so the GPTQ loop can materialize layers on demand. |

Both `ost_learning_rate` and `ost_scaling_learning_rate` must be finite and positive. With `ost_steps=1`, the optimizer uses the initial rates. With two or more steps, cosine decay reaches zero on the final step. The optimizer then leaves the rotations, diagonal scales and their moment estimates unchanged. [OSTQuant optimizer](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/ost/optim.py)

The two OSTQuant batch fields are available in the 7.15.0 main-branch source. Both require positive integers, and `ost_micro_batch_size` must be at most `ost_batch_size`. OSTQuant regroups the rows from the prepared calibration batches independently of `CalibrationConfig.batch_size` and accumulates token-weighted gradients before each optimizer step. The saved `meta.ost` records both fields.

Teacher caching applies only during transform training with single-row micro-batches and fixed RoPE. The two cache settings are run-time options for calibration. See [teacher cache behavior](Rotation-Smoothing-and-Norm-Tuning#ostquant-before-gptq).

A positive `mse.norm` enables the same shrink-grid search during transform training and the final GPTQ solve. The default `0.0` disables it in both stages. `mse.grid_budget` sets the workspace target for both stages. When the budget is set explicitly, `meta.mse` stores both `norm` and `grid_budget` in the saved quantization config. [MSEConfig fields](#mseconfig)

Transform training needs the whole model resident on one device and rejects a lazy input checkpoint shell even when fused checkpoint staging is enabled. The config disables `offload_to_disk` and rejects P2P, activation quantization, separate rotations and preprocessors, smoothing, and competing GPTQ refinements. It rejects `act_group_aware=True`, including on the default per-channel grid. Fresh runs also reject `dynamic` overrides. The checkpoint publishes `quant_method="gptq"` and records OSTQuant provenance under `meta.ost`. See the [OSTQuant recipe](Rotation-Smoothing-and-Norm-Tuning#ostquant-before-gptq) and [configuration source](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/config.py).

### RTNConfig and legacy WeightOnlyConfig

#### RTNConfig fields

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `method` | `METHOD` | `METHOD.GPTQ` | Algorithm family, normalized to METHOD. Concrete classes validate their allowed family; the factory may repair incompatible family hints. |
| `format` | `FORMAT` | `FORMAT.GPTQ` | Authoritative serialized layout. Usually a FORMAT value; GGUF, FP8, and BitsAndBytes instead expose a subtype string and resolve their family separately. |
| `gsq` | `Optional[GSQConfig]` | `None` | Optional GSQConfig/dict; scalar GPTQ or AWQ export formats only, AWQ-family formats require `bits` 4. |

`RTNConfig` uses a weight-only lifecycle and GPTQ-family packing by default; it has no Hessian/damping fields. Config-level export choices are GPTQ, GPTQ_V2, GPTQ_P, GEMM, GEMV, GEMV_FAST and LLM_AWQ. `export_quant_method()` determines the output family from the layout, so AWQ-shaped RTN exports advertise the AWQ family.

#### Legacy WeightOnlyConfig fields

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `method` | `WeightOnlyMethod` | `WeightOnlyMethod.RTN` | WeightOnlyMethod enum/string. Normalized lowercase. See factory support caveat for nvfp4. |
| `smooth` | `Optional[SmoothMethod]` | `None` | Optional SmoothMethod/string/dict. In PreProcessorConfig this is a legacy alias for smoother; in Fallback/WeightOnlyConfig it configures that flow only. |

`WeightOnlyConfig` is a legacy dispatch descriptor, not an inherited field on the concrete configs. `QuantizeConfig(weight_only=...)` routes to RTN, GGUF, or BitsAndBytes and transfers smoothing. The factory rejects FP8 and NVFP4 weight-only dispatch even though the enum retains those names.

### SINQConfig

Use `SINQConfig()` or `QuantizeConfig(method="sinq")` for Sinkhorn normalization with a uniform grid or an NF3/NF4 codebook. The method and format are both `sinq`. Defaults are `bits=4`, `group_size=64`, `sinkhorn_iters=16`, `kurtosis_threshold=10.0`, `gate_scope="group"`, `tiling_mode="1d"`, and `codebook="uniform"`. `codebook="nf3"` requires `bits=3`. `codebook="nf4"` requires `bits=4`.

The default `awq=False` is calibration-free. Set `awq=True` and supply `CalibrationConfig.dataset` to run [A-SINQ](SINQ#a-sinq-with-calibration) with either tiling mode. With `awq=True`, `SINQConfig` disables `offload_to_disk` because the calibration pre-pass requires materialized dense weights. `awq_samples=16` caps the number of prepared calibration batches and accepts a positive integer. `awq_grid=20` sets the number of scale candidates generated per target and accepts an integer of at least `2`.

The default `awq_search="two-stage"` ranks scale candidates with an activation-weighted quantization-step proxy and fully scores the best `awq_topk=4` with SINQ's affine fit. `awq_topk` requires a positive integer and is capped at the grid size during search. Plain SINQ is also scored as a baseline. Set `awq_search="full"` to evaluate every grid candidate. Two-stage ranking applies to 1D uniform SINQ. 2D tiling and NF3/NF4 use the full grid. All A-SINQ controls are run-level settings and, when `awq=True`, are saved at the top level and under `meta.weight_only`.

`tiling_mode="1d"` fits one tile across all output rows for each input group. Set `tiling_mode="2d"` for square `group_size` tiles, including partial tiles at the edges. With `group_size=-1`, the full input width sets the tile size. Set `codebook` and `tiling_mode` on the run-level config.

On the plain SINQ path, when a module fails the kurtosis gate, `gate_scope="group"` lets individual tiles in the selected geometry qualify for Sinkhorn. With `gate_scope="module"`, all tiles in that module use the selected codebook without Sinkhorn. `kurtosis_threshold=None` applies Sinkhorn to every plain SINQ tile with either scope.

The config fixes `sym=False` and `desc_act=False` and requires `pack_dtype=torch.int32`. It disables inherited RTN smoothing, GSQ, and MSE search, and rejects rotation and activation quantization. It validates the supplied `mse` before replacing it with `MSEConfig(norm=0.0)`. Nonfinite values such as `mse=float("nan")` raise `ValueError`. Per-module rules can override group size and select supported bit widths with the uniform grid. Two-bit is experimental. Set the Sinkhorn controls on the run-level config. See [SINQ configuration and runtime limits](SINQ#configuration).

### AWQConfig

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `method` | `METHOD` | `METHOD.AWQ` | Algorithm family, normalized to METHOD. Concrete classes validate their allowed family; the factory may repair incompatible family hints. |
| `format` | `FORMAT` | `FORMAT.GEMM` | Authoritative serialized layout. Usually a FORMAT value; GGUF, FP8, and BitsAndBytes instead expose a subtype string and resolve their family separately. |
| `scale_search_chunked_activations` | `bool` | `True` | Stream/chunk AWQ reference and reconstruction activations to reduce peak scale-search memory; saved in meta. |
| `moequant` | `Optional[MoEQuantConfig]` | `None` | Enables [EBSS](#moequantconfig-and-ebssconfig) when `agq=False`. |
| `modules_to_not_convert` | `Optional[List[str]]` | `None` | AutoAWQ/HF-compatible exclusions, folded into authoritative `-:` dynamic rules during construction, checkpoint loading, and later assignment of this field. |
| `gsq` | `Optional[GSQConfig]` | `None` | Optional GSQConfig/dict; 4-bit GEMM/GEMV/GEMV_FAST/LLM_AWQ only, non-GEMM also requires `group_size` in -1, 32, 64, 128. |
| `gsq_training` | `Optional[GSQTrainingConfig]` | `None` | Optional GSQTrainingConfig/dict; staged training requires `initializer` `awq` and 4-bit GEMM export. Mutually exclusive with enabled `gsq`. |

AWQ defaults to `desc_act=False`. Valid config exports are GEMM, GEMV, GEMV_FAST, MARLIN, BITBLAS and LLM_AWQ. Unsupported recognized formats are repaired to GEMM. Export records `zero_point: true` for stored zero points, `sym` for the quantization policy, and `version` as an alias for `format`. GEMV_FAST and LLM_AWQ packing are forced to int16 by the model quantization entry point. A saved GEMV_FAST config that omits `pack_dtype` also loads as int16. Fresh MARLIN-format quantization raises at the model quantization entry point. The config accepts MARLIN for legacy checkpoints.

For example, `AWQConfig(modules_to_not_convert=["mlp.down"])` leaves the bundled Llama decoder's down projections dense during quantization and reload. Plain producer names match complete module-path components and their descendants. For example, `visual` matches `model.visual` and its children. A trailing dot is ignored. Explicit regex syntax is retained in the dynamic rules, and llm-compressor's `re:` prefix is removed before matching. Derived exclusions win over positive dynamic rules.

Reassigning `config.modules_to_not_convert` rebuilds the rules derived from its previous value. On model save, the writer resolves the current `-:` rules to concrete dense module names for vLLM and SGLang. With config-only serialization, an unresolved regex rule causes the compatibility field to be omitted so vLLM can detect dense layers from tensor dtypes. The original `dynamic` rules remain available to GPT-QModel. See [checkpoint interoperability](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/docs/checkpoint-interop.md).

Global and dynamic AWQ widths may be 2, 3, 4, or 8. Per-module widths now drive scale/clip search, pseudo-quantization, refinement, and packing consistently. Non-4-bit GEMM modules use `AwqTorchLinear`; explicitly select `FORMAT.GEMM` and `BACKEND.AWQ_TORCH` for mixed-width quantization and reload, since the native GEMM/GEMV kernels require INT4. This does not relax the 4-bit `gsq`/`gsq_training` config constraints. See [AWQ](AWQ#mixed-width-modules) and [format-aware RCO](GSQ#format-aware-allocation-for-awq-exl3-and-gguf).

### QQQConfig

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `method` | `METHOD` | `METHOD.QQQ` | Algorithm family, normalized to METHOD. Concrete classes validate their allowed family; the factory may repair incompatible family hints. |
| `format` | `FORMAT` | `FORMAT.QQQ` | Authoritative serialized layout. Usually a FORMAT value; GGUF, FP8, and BitsAndBytes instead expose a subtype string and resolve their family separately. |

Inherits all GPTQConfig fields and sets method/format to QQQ. `damp_percent=None` resolves to **0.05**, and `damp_auto_increment=None` resolves to **0.001**. QQQ uses the same numerical recovery policy as GPTQ. Set `damp_auto_increment=0` to try only the initial damping. Explicit serialized damping values take precedence over defaults. See [QQQ Hessian recovery](QQQ#quantizer-api-and-results).

QQQ normalizes `desc_act=True` to `False` with `group_size=-1`, including when loading old per-channel checkpoints. Grouped configurations reject `desc_act=True`. Dynamic rules use the effective group size. QQQ's packed runtime has contiguous group scales and no GPTQ `g_idx` buffer. `to_dict()` additionally writes `wbits` for vLLM's QQQ loader. Both config construction and dynamic overrides require 4-bit weights. The inherited `gsq` field is accepted only with `FORMAT.QQQ` export and `learn_scales=False`. QQQ packing rejects staged `gsq_training`.

### LLVQConfig

Import `LLVQConfig` and `CodeBookSearchConfig` from `gptqmodel` or `gptqmodel.quantization`. The method and format both serialize as `"llvq"`. LLVQ fixes `bits=2`, `group_size=-1`, `desc_act=False`, and `sym=True`. Pass `codebook_search=CodeBookSearchConfig(preset=...)` to select `"fast"`, `"balanced"` (default), or `"all_shells"`. Use `dynamic` for whole-projection exclusions. [LLVQ configuration and defaults](LLVQ#configuration)

### TetraConfig

Use `TetraConfig` from `gptqmodel.quantization` or `QuantizeConfig(method="tetra")`. The format fixes `bits=2`, `group_size=-1`, `desc_act=False`, and `sym=True`. The defaults are `search_effort="balanced"`, `rotation_seed=1234`, `percdamp=0.01`, and `damp_auto_increment=0.0`. `rotation_seed` requires an integer and rejects booleans. Set these options globally and use `dynamic` rules for exclusions. See [Tetra](Tetra#configuration) for the search choices and a calibrated workflow.

Selected projections require a positive input width whose odd factor is at most 255. The odd factor is the width divided by the largest power of two that divides it. Quantization and both Tetra backends validate this bound before allocating the dense small rotation matrix. Exclude incompatible projections with `dynamic` rules. [Tetra width limits](Tetra#configuration)

### TWLAConfig

Use `TWLAConfig` from `gptqmodel` or `QuantizeConfig(method="twla")`. TWLA requires `bits=2`, `sym=False`, and `desc_act=False`. Each packed input width must be divisible by 16 and factor into two integers at most 1,024 each, even with `kotms=False`. The default `group_size` is `128`. Use a positive multiple of `16` or `-1` for one group per output row. Set `act_bits` to `2`, `4`, `6`, or `8` to quantize activations, or leave it at `16` to preserve the model dtype. `ila_amp=True` needs `act_bits=16` and disables `offload_to_disk`. See the [TWLA configuration](TWLA#configuration) for mixed-precision search defaults.

The KOTMS rotation search runs for up to `kotms_iters=100` steps. KOTMS tracks improvement every step and checks for early stopping every second step. At each check it stops if at least `kotms_patience=5` consecutive steps have passed without improving the best recorded objective by more than `kotms_tol=1e-3`. Set `kotms_tol=0` to run the full schedule. [TWLA configuration](TWLA#configuration)

### VPTQConfig

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `method` | `METHOD` | `METHOD.VPTQ` | Algorithm family, normalized to METHOD. Concrete classes validate their allowed family; the factory may repair incompatible family hints. |
| `format` | `FORMAT` | `FORMAT.VPTQ` | Authoritative serialized layout. Usually a FORMAT value; GGUF, FP8, and BitsAndBytes instead expose a subtype string and resolve their family separately. |
| `bits` | `int` | `2` | Nominal label derived as ceil((log2(main centroids) + log2(residual centroids, if enabled)) / main vector length), clamped to 1..8. User input is ignored if different; defaults derive 2. |
| `vector_lens` | `Union[List[int], Tuple[int, int]]` | `[-1, 8]` | [outlier-vector length, main-vector length], normalized to integer list. Main length > 0; outlier length -1 (disabled) or > 0. |
| `num_centroids` | `Union[List[int], Tuple[int, int]]` | `[-1, 4096]` | [outlier, main] codebook sizes, normalized to integer list. -1 disables a codebook; other entries must be positive powers of two. Main needs >= 2. |
| `num_res_centroids` | `Union[List[int], Tuple[int, int]]` | `[-1, 16]` | [outlier, main] residual codebook sizes. Outlier must be -1. Main is -1 or a power of two >= 2; combined main/residual index width <= 32. |
| `npercent` | `float` | `0.0` | Finite nonnegative percentage of input channels assigned to outlier codebook; >0 requires enabled outlier vector length and >=2 outlier centroids. |
| `group_size` | `int` | `-1` | Input channels per codebook; -1 lets group_num decide. Cannot set both group_size and group_num. This is not ordinary scalar-quantization group scaling. |
| `group_num` | `int` | `-1` | Number of main codebooks; -1 or positive. Cannot be set together with a non--1 group_size. |
| `kmeans_mode` | `str` | `'hessian'` | Weighted k-means selector: empty string for uniform weighting or hessian. |
| `kmeans_iters` | `int` | `100` | Positive maximum k-means iterations. |
| `kmeans_tol` | `float` | `1e-05` | K-means convergence tolerance, strictly between 0 and 1. |
| `kmeans_seed` | `int` | `0` | K-means random seed. Like `group_num`, `kmeans_iters`, and `block_size`, it requires an integer rather than a float or boolean. |
| `enable_norm` | `bool` | `False` | Enable per-channel min/max normalization before vector quantization. |
| `norm_dim` | `int` | `0` | Normalization dimension, 0 or 1. |
| `enable_perm` | `bool` | `False` | Permute input channels by descending Hessian diagonal before VPTQ quantization. |
| `block_size` | `int` | `128` | Positive VPTQ error-propagation block size. |
| `percdamp` | `float` | `0.01` | VPTQ Hessian damping fraction in [0, 1). Separate from inherited GPTQ damp_percent. |

VPTQ inherits GPTQConfig but derives nominal `bits` from vector/codebook settings rather than treating bits as a scalar packing width. For default main codebooks, `(log2(4096)+log2(16))/8 = 2` nominal bits per weight, excluding centroid/metadata overhead. Input channels form codebook groups; vectors run along the output-feature dimension.

Outlier residual codebooks are unsupported. `npercent` has no upper-bound check here. Nonempty dynamic override dictionaries are rejected (configure codebooks globally); use documented negative rules with empty dictionaries to exclude modules, not arbitrary per-layer codebook changes. Packed main+residual index widths must total <=32. `kmeans_tol` is strictly (0,1), while `percdamp` allows zero and excludes one.

### ParoConfig

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `method` | `METHOD` | `METHOD.PARO` | Algorithm family, normalized to METHOD. Concrete classes validate their allowed family; the factory may repair incompatible family hints. |
| `format` | `FORMAT` | `FORMAT.PARO` | Authoritative serialized layout. Usually a FORMAT value; GGUF, FP8, and BitsAndBytes instead expose a subtype string and resolve their family separately. |
| `krot` | `int` | `8` | Number of Paro Givens-rotation stages; int-coerced and required positive. Passed to quantized-layer construction and saved at top level. |
| `opt_rotation_epochs` | `int` | `10` | Rotation optimization epochs; int-coerced, nonnegative. |
| `opt_finetune_epochs` | `int` | `10` | Weight/quantizer fine-tuning epochs; int-coerced, nonnegative. |
| `opt_train_samples` | `int` | `2048` | Optimization training-sample budget; int-coerced, positive. |
| `opt_validation_samples` | `int` | `64` | Validation-sample budget for selecting the best state; int-coerced, positive. |
| `opt_batch_size` | `int` | `64` | Module-scope optimization minibatch size in activation rows; int-coerced, positive. Grouped runners use captured layer batches and multiply stage learning rates by `max(1, opt_batch_size / 64)`. |
| `opt_rotation_lr` | `float` | `0.05` | Rotation learning rate; float-coerced, positive. |
| `opt_weight_lr` | `float` | `1e-05` | Weight learning rate; float-coerced, positive. |
| `opt_quantizer_lr` | `float` | `1e-06` | Quantizer learning rate; float-coerced, positive. |
| `opt_pair_ratio` | `float` | `0.5` | Fraction of channels paired in a rotation stage; float-coerced in (0, 0.5]. |
| `opt_seed` | `int` | `0` | Optimization RNG seed, int-coerced. |
| `opt_optimizer` | `str` | `'adamw'` | Lowercased optimizer selector: adamw, adam, or sgd. |
| `opt_weight_decay` | `float` | `0.01` | Nonnegative float optimizer weight decay. |
| `opt_betas` | `Tuple[float, float]` | `(0.9, 0.95)` | Two float Adam/AdamW moments, each in [0, 1); accepts a 2-item list/tuple and normalizes to tuple. |
| `opt_eps` | `float` | `1e-10` | Positive float Adam/AdamW epsilon. |
| `opt_amsgrad` | `bool` | `False` | Adam/AdamW AMSGrad switch; requires an actual bool. |
| `opt_sgd_momentum` | `float` | `0.0` | Nonnegative float SGD momentum; must be positive with Nesterov. |
| `opt_sgd_dampening` | `float` | `0.0` | Nonnegative float SGD dampening; must be zero with Nesterov. |
| `opt_sgd_nesterov` | `bool` | `False` | SGD Nesterov toggle; requires an actual bool, momentum > 0 and dampening == 0. |
| `opt_fused_rotation` | `bool` | `True` | Fused rotation optimization toggle; requires an actual bool. |
| `opt_gradient_checkpointing` | `Optional[bool]` | `None` | None resolves to True only for opt_scope=layer, otherwise False. Explicit values must be bool, not strings. |
| `opt_stage_cudagraph` | `bool` | `True` | Stage CUDA-graph optimization toggle; requires an actual bool. |
| `opt_amp` | `Optional[bool]` | `None` | AMP policy for the `module`, `compute_block`, and `layer` scopes. `None` enables AMP on NVIDIA CUDA and leaves it off on ROCm. `True` requests AMP on PyTorch `cuda` devices, including ROCm. `False` disables it. |
| `opt_best_state_dtype` | `Union[str, torch.dtype]` | `'fp32'` | Best-state snapshot dtype, canonical fp16/bf16/fp32. Also accepts float16/bfloat16/float32 strings and matching torch.dtype; None becomes fp32. |
| `opt_train_on_noisy_inputs` | `bool` | `False` | Use quantization-noisy optimization inputs; requires an actual bool. |
| `opt_scope` | `str` | `'module'` | Lowercased optimization scope: module, compute_block, or layer. |
| `opt_stage_impl` | `str` | `'fast'` | Lowercased stage implementation: fast or reference. |
| `opt_pair_impl` | `str` | `'fast'` | Lowercased channel-pair implementation: fast or reference. |
| `opt_quantizer_impl` | `str` | `'reference'` | Lowercased quantizer implementation: fast or reference. |
| `opt_channel_scale_clamp_min` | `float` | `PARO_OPT_SCALE_CLAMP_MIN_DEFAULT` | Positive float channel-scale lower bound, strictly less than the upper bound. Constant default resolves to 0.01. |
| `opt_channel_scale_clamp_max` | `float` | `PARO_OPT_SCALE_CLAMP_MAX_DEFAULT` | Positive float channel-scale upper bound, strictly greater than the lower bound. Constant default resolves to 100.0. |
| `gsq` | `Optional[GSQConfig]` | `None` | Optional GSQConfig/dict; requires `bits` 4, `opt_scope` `module`, and `opt_train_on_noisy_inputs` `False`. |

Paro's algorithm token is `METHOD.PARO = "paro"`; its checkpoint format is `FORMAT.PARO = "paro"`. Legacy `"paroquant"` method/format metadata still loads and normalizes to Paro, but newly saved configs publish `"paro"`. `format` is repaired to PARO. Optimizer floats must be finite before their field-specific bounds apply, including learning rates, pair ratio, optimizer coefficients, and channel-scale clamps. Bool-annotated fields are validated by the base hook before Paro's later normalization, so even `opt_gradient_checkpointing="false"` raises `TypeError`. Use `False` instead. Channel-scale clamp defaults are `1e-2` and `1e2`. Optimizer controls are stored under meta; `krot` is top-level and passed to layer constructors. See [Paro migration](ParoQuant#overview) for renamed backends and settings.

### FP8Config

Load-only checkpoint descriptor. `GPTQModel.load()` normally reads this metadata from the checkpoint; `quantize()` does not accept FP8 as a target.

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `bits` | `int` | `8` | Must normalize to 8; other widths raise. |
| `method` | `METHOD` | `METHOD.FP8` | Algorithm family, normalized to METHOD. Concrete classes validate their allowed family; the factory may repair incompatible family hints. |
| `format` | `Optional[str]` | `'float8_e4m3fn'` | Authoritative serialized layout. Usually a FORMAT value; GGUF, FP8, and BitsAndBytes instead expose a subtype string and resolve their family separately. |
| `group_size` | `int` | `-1` | Forced to -1; use weight_scale_method and weight_block_size to choose FP8 scaling granularity. |
| `desc_act` | `Optional[bool]` | `False` | Fixed False by FP8 normalization. |
| `sym` | `bool` | `True` | Forced True; this field does not select an asymmetric FP8 path. |
| `weight_scale_method` | `str` | `'tensor'` | FP8 scaling granularity: tensor, row, or block. block requires weight_block_size; a block size is forbidden with other methods. |
| `weight_block_size` | `Optional[Union[List[int], Tuple[int, int]]]` | `None` | Optional 2-item positive integer [rows, cols] list/tuple, stored as list. Through the factory, specifying this without a scaling method infers block. |
| `weight_scale_semantics` | `str` | `'multiplier'` | Multiply the decoded FP8 values by the stored scale. Explicit `inverse` divides by the scale for legacy checkpoints. |

FP8 forces `group_size=-1`, `desc_act=False`, `sym=True` and requires bits=8. Config construction checks that the installed Torch provides the selected float8 dtype. Hardware-native arithmetic support is a separate backend requirement. The factory infers block scaling when a block size is given without a scaling method; **direct** `FP8Config(weight_block_size=[...])` retains its declared method `tensor` and therefore requires explicitly setting `weight_scale_method="block"`.

### NVFP4Config

Use `QuantizeConfig(method="nvfp4", ...)` for calibrated weight-only NVFP4 export. The method and format both serialize as `nvfp4`. The config normalizes to `sym=True` and `desc_act=False`, rejects `desc_act=True` and `lm_head=True`, and fixes `bits=4`.

| Field | Default | Meaning and validation |
| --- | --- | --- |
| `block_size` | `16` | Fixed E4M3 scale block width. |
| `group_size` | `16` | Set `16` or `-1`. Both resolve to the same fixed block width. |
| `scale_selector` | `"schur_replay"` | Score scales by replaying the block. Use `"max"` for max-based scale selection with the same sequential weight solve. |
| `half_window` | `4` | E4M3 candidate window half-width around the Schur Replay proposal. Accepts integers from 0 through 32. Boolean, floating-point, and string values raise `ValueError`. |
| `iterations` | `3` | Fixed-code proposal iterations for Schur Replay, at least 1. |
| `damp_percent` | `0.01` | Hessian damping relative to the mean diagonal. Must be finite and nonnegative. |

See the [NVFP4 recipe](FP8-and-NVFP4#nvfp4-weight-only-quantization) and the [configuration source](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/config.py).

### BitsAndBytesConfig

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `bits` | `int` | `4` | Must normalize to 4 or 8, with a matching format subtype. |
| `method` | `METHOD` | `METHOD.BITSANDBYTES` | Algorithm family, normalized to METHOD. Concrete classes validate their allowed family; the factory may repair incompatible family hints. |
| `format` | `Optional[str]` | `None` | Authoritative serialized layout. Usually a FORMAT value; GGUF, FP8, and BitsAndBytes instead expose a subtype string and resolve their family separately. |
| `group_size` | `int` | `-1` | Forced to -1; block_size controls BitsAndBytes block quantization. |
| `desc_act` | `Optional[bool]` | `False` | Fixed False by BitsAndBytes normalization. |
| `sym` | `bool` | `True` | Forced True; the fp4, nf4 or int8 subtype defines the encoding. |
| `block_size` | `int` | `64` | BitsAndBytes block-quantization size; allowed values are listed below. |
| `compress_statistics` | `bool` | `True` | BitsAndBytes nested/double statistics quantization toggle; direct construction requires an actual bool. Factory/checkpoint normalization still bool-coerces it. |

BitsAndBytes forces `group_size=-1`, `desc_act=False`, `sym=True`. Four-bit formats are `fp4` (default) and `nf4`; eight-bit format is `int8`. Block sizes are exactly 32, 64, 128, 256, 512, 1024, 2048 or 4096. `bnb_quant_type`, `bnb_block_size` and `bnb_compress_statistics` are compatibility properties/JSON aliases; they are not additional dataclass fields. Execution/packing needs the bitsandbytes implementation except for portable consumers such as the MLX packed-checkpoint path.

### MacaqConfig

`MacaqConfig` selects calibrated `METHOD.MACAQ` and defaults to native `FORMAT.MXFP4_MACAQ`. With `rotation="none"` and `pre_mode="none"` in the base settings and every non-excluded dynamic override, it selects `FORMAT.MXFP4`; an explicit format cannot override that choice. Both save `method="macaq"`, distinguishing them from GGUF MXFP4. It fixes `bits=4`, `group_size=block_size=32`, `desc_act=False`, and `sym=True`; `lm_head=True` raises. It does not use the weight-only lifecycle. The factory also resolves `method="macaq"` or `format="mxfp4_macaq"` to this class.

| Field | Default | Validation / behavior |
| --- | --- | --- |
| `had_block` | `32` | Power of two, at least 32 |
| `rotation` | `"hadamard"` | Per-layer `hadamard` or `none`; legacy `null` becomes `hadamard`, without model-wide rotation |
| `do_flip`, `fast_flip`, `compile_flip` | `True`, `True`, `True` | Greedy refinement, active-set sweep, eligible compiled sweep |
| `n_flip_iters` | `256` | Nonnegative |
| `ridge` | `1.0` | Finite and nonnegative |
| `pre_mode`, `pre_alpha` | `"balance"`, `0.75` | Mode `none`/`balance`; exponent in `[0,1]` |
| `exp_screen`, `exp_offsets` | `True`, `(1, 0, -1)` | Nonempty offsets; strings/sequences normalize to integer tuples |
| `rounding` | `"reference"` | E2M1 midpoint rule. Use `"rne"` for OCP round-to-nearest-even on weights and Torch/Triton W4A4 activations. |
| `activation_precision` | `"w4a4"` | `w4a4` or `w4a16` |

These fields may be overridden dynamically; other MACaQ dynamic keys raise. Exclusions remain supported. MACaQ requires `bits=4` and `block_size=32`. The group size defaults to 32; the shared `group_size=-1` sentinel also normalizes to 32. See [MACaQ](MACaQ) for all defaults, native backend gates, calibration, save/reload, and packed tensor state.

MACaQ checkpoint JSON uses `macaq_rotation` for the per-layer `rotation` setting and leaves the shared model-wide `rotation` field `null`. `MacaqConfig` loading and the `QuantizeConfig` factory consume that key on round trip. The Python constructor and `dynamic` override name remain `rotation`; a saved `macaq_rotation="none"` preserves the disabled transform.

### NF12Config

NF12 is a calibration-free, lossless encoding of BF16 weights using the tiled layout. Casting non-BF16 source weights to BF16 can be lossy; this is not a promise of identical backend arithmetic. See [NF12](NF12) for usage, storage overhead, geometry, native dependencies, and validation.

| Field | Default | Contract |
| --- | --- | --- |
| `bits` | `12` | Only supported width |
| `method` / `format` | `METHOD.NF12` / `FORMAT.NF12` | Both serialize as `"nf12"` |
| `group_size` / `desc_act` / `sym` | `-1` / `False` / `True` | Forced during normalization |
| `exp_base` | `None` | Per-matrix minimum-escape search, or a global integer in `[0, 120]` |

`uses_weight_only_lifecycle()` returns `True`. Dynamic `exp_base` overrides are rejected; dynamic bits/group size must remain compatible with 12/-1. Direct packing rejects smoothing. `QuantizeConfig(method="nf12", bits=12)` selects this class; `NF12Config()` supplies its own 12-bit default. `BACKEND.NF12` is the execution selector and serializes as `"nf12"`. The earlier AD-suffixed APIs/backend string are not compatibility aliases; see the [NF12 upgrade notes](NF12#quantize-save-and-reload).

### CPTCConfig

`CPTCConfig` selects [trellis coding](CPTC), with calibration-free direct packing by default. Import it from `gptqmodel` or use the compatibility factory with `QuantizeConfig(method="cptc", bits=4)`.

| Field | Default | Contract |
| --- | --- | --- |
| `method` / `format` | `METHOD.CPTC` / `FORMAT.CPTC` | Both serialize as `"cptc"` |
| `bits` | `4` | Integer rates from 1 to 6 |
| `trellis_depth` | `16` | Integer from `bits` to 16 |
| `table_q` | `6` | Integer from `bits` to 6. The stored table contains `2**table_q` entries. |
| `codebook` | `CPTCodebookConfig(format="fitted_bf16")` | Also accepts `{"format": ...}`. Use `"e2m5"` for FP32 block scales or `"instream_log8"` for parity-encoded scales. [Storage layouts](CPTC#encoding-and-checkpoint-layout) |
| `block_size` | `128` | 128 or 256 values |
| `yaqa` | `False` | Enable [two-sided YAQA calibration](CPTC#optional-yaqa-calibration). When enabled, provide `CalibrationConfig.dataset`. |
| `yaqa_seed` | `0` | Unsigned 32-bit integer. Seeds teacher token sampling and per-projection Hadamard signs. |
| `group_size` / `desc_act` / `sym` | `-1` / `False` / `True` | Required values |

Dynamic rules may set `bits` within the global depth and table limits or skip projections. Set the format, codebook, trellis geometry, and YAQA options globally. The checkpoint config emits `codebook.format` and also records `yaqa` and `yaqa_seed` when YAQA is enabled. CPTC rejects smoothing.

### FTQConfig

`FTQConfig(bits=4, fine_delta_mode="canonical")` selects calibration-free [Flexible Trellis Quantization](FTQ). Both `method` and `format` serialize as `"ftq"`. Set `bits` from 1 to 8 in increments of 0.125. Keep the required defaults `group_size=-1`, `desc_act=False` and `sym=True`. Only `bits` can vary by projection.

The default `fine_delta_mode="canonical"` selects the fine step from the FTQ rate table. The other accepted value, `"legacy"`, selects the older power-of-two step. Saved configs record the mode. Loading an FTQ config without this field selects `"legacy"`.

### FITQConfig

Import `FITQConfig` from `gptqmodel` or use `QuantizeConfig(method="fitq", bits=3)`. FITQ uses a calibration dataset and requires input and output widths divisible by 16. See [FITQ](FITQ) for the complete workflow and the default beam width for each code rate.

| Field | Default | Contract |
| --- | --- | --- |
| `method` / `format` | `METHOD.FITQ` / `FORMAT.FITQ` | Both use `"fitq"`. |
| `bits` | `3` | One of 2, 2.5, 3, 3.5, 4, 5, or 6. The only field accepted in a per-module override. |
| `group_size` / `desc_act` / `sym` | `-1` / `False` / `True` | Required settings for centered 16 × 16 trellis tiles. |
| `keep` | `None` | Use the code’s default beam width or specify an integer from 1 through 2048. |
| `rotation_seed` | `0x46495451` | Integer seed for the Hadamard rotation signs. |
| `scale_grid` | `(1.0,)` | Nonempty sequence of positive finite multipliers applied to the rotated row RMS. |
| `scale_search` | `"two-stage"` | Rank eligible grids with a reduced-beam search, or set `"full"` to fully score every valid candidate. See [FITQ scale search](FITQ#code-rates-and-encoder-settings). |
| `scale_topk` | `4` | Positive integer. Number of candidates shortlisted for full scoring when the two-stage search runs. |
| `refit_scales` | `False` | Try a closed-form row-scale update for the selected codes and keep it when it improves the Hessian-weighted error. Skipped when the calibration-coverage fallback triggers. |
| `max_weight_relative_error` | `0.3` | Positive finite run-level limit on squared weight reconstruction error divided by the squared source weight norm. FITQ rejects a layer if its final ratio is non-finite or exceeds the limit. |
| `percdamp` / `damp_auto_increment` | `0.01` / `0.0025` | Initial Hessian damping in `[0, 1)` and a nonnegative retry increment. |

### TTBlockfloatConfig

Import `TTBlockfloatConfig` from `gptqmodel` or `gptqmodel.quantization`. This config describes an inference/export checkpoint. Use the [dedicated converter](Tenstorrent#create-a-native-block-float-checkpoint), which requires calibration data.

| Field | Default / constraint |
| --- | --- |
| `method` | `METHOD.TT_BLOCKFLOAT` = `tt-blockfloat` |
| `format` | `FORMAT.TT_BLOCKFLOAT` = `tt_blockfloat` |
| `bits` | `4`; choices `4`, `8` |
| `block` / `group_size` | `16`; any other `block` is rejected and `group_size` is normalized to 16 |
| `embed_bits` | `8`; choices `4`, `8` |
| `desc_act` / `sym` | Forced `False` / `True` |

The block-float loader supplies `pack_dtype=torch.uint8` and preserves mixed-width `bits_per_layer` metadata. The generic base packing default remains `torch.int32`; it is not the block-float payload's dtype. See [Tenstorrent](Tenstorrent) for the codes/exponents layout and portable execution limits.

The standalone [ttbfp helper](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel_ext/ttbfp/README.md) has CPU support for `bf8_b`, `bf4_b`, and `bf2_b` through its own Makefile/Python binding. That is a separate support surface from this model config (4/8-bit decoder weights), package JIT extensions, and TTNN/XLA execution. A helper dtype is not an additional accepted `bits` value here.

### EXL3Config

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `bits` | `int \| float` | `3` | Integer 1–8 with `3inst`, `mcg`, or `mul1`. Additional rates are 1.5, 2.5, or 3.5 with `mul1`. Use 2.5, 3, or 3.5 with `q4nx`, and 2.5, 3, 3.5, or 4 with `r4nx`. |
| `method` | `METHOD` | `METHOD.EXL3` | Algorithm family, normalized to METHOD. Concrete classes validate their allowed family; the factory may repair incompatible family hints. |
| `format` | `FORMAT` | `FORMAT.EXL3` | Authoritative serialized layout. Usually a FORMAT value; GGUF, FP8, and BitsAndBytes instead expose a subtype string and resolve their family separately. |
| `group_size` | `int` | `-1` | Validated as a finite integer and then forced to -1; not a GPTQ-style group-size tuning knob. |
| `desc_act` | `Optional[bool]` | `False` | Fixed False by EXL3 normalization. |
| `sym` | `bool` | `True` | Forced True by EXL3 normalization. |
| `head_bits` | `Optional[int \| float]` | `None` | Setting an output-head rate implies head quantization when `lm_head` is omitted. The rate follows the effective codebook, including a matching `dynamic` rule. |
| `lm_head` | `Optional[bool]` | `None` | With `None`, a supplied `head_bits` enables an eligible untied head. Tied heads warn and stay shared. `False` opts out. `True` raises `NotImplementedError` on a tied head. [EXL3 output-head selection](EXL3#per-module-overrides-and-the-language-model-head) |
| `out_scales` | `Optional[str]` | `'auto'` | On CUDA/HIP with usable capture, `'auto'` enables output-channel scaling when the highest-energy ~2% of input channels account for less than 15% of the Hessian diagonal's energy. `'always'` and `'never'` request explicit policies. `'true'` and `'false'` alias those policies, and `'none'` aliases `'auto'`. Python `None` is preserved and passes the automatic request to the quantizer. [EXL3Config reference](EXL3#exl3config-reference) |
| `codebook` | `str` | `'mcg'` | `mcg`, `mul1`, `3inst`, `q4nx`, or `r4nx`, case/whitespace normalized. |
| `tensor_storage` | `Optional[Dict[str, Any]]` | `None` | Optional EXL3 tensor storage descriptor dictionary, built by the writer for saved models. |
| `calibration` | `Optional[Dict[str, int]]` | `None` | Optional EXL3 calibration metadata dictionary; keys become strings and values ints. |
| `module_include` | `Optional[List[str]]` | `None` | Retired. Accepted when loading an older config with a warning, omitted on save, and rejected at quantization setup when non-`None`. Express allowlists with [`dynamic` exclusion rules](EXL3#per-module-overrides-and-the-language-model-head). |

EXL3 inherits `PreProcessorConfig` and implements a separate post-init. It shares serialization normalization with the base and forces whole-row, symmetric quantization with `desc_act=False`. It validates rates against the selected codebook, including a rule's codebook override for dynamic `bits` and `head_bits`. Numeric strings such as `"2.5"` are accepted when the rate/codebook pair is supported. `runtime_bits` preserves the normalized rate as an integer or half-bit float. See [EXL3 trellis widths](EXL3#trellis-widths-and-mixed-model-wide-bitrate) for hardware and runtime support.

The inherited `fallback` defaults to `Fallback(strategy=FallbackStrategy.RTN, threshold="0.5%")`. EXL3 uses its uncalibrated trellis grid for zero-token projections and projections below the resolved threshold. `fallback=None` disables the threshold for projections with positive coverage. See the [EXL3 calibration lifecycle](EXL3).

EXL3 export strips execution-only offload paths, placement and worker policies, and lifecycle metadata while preserving method and calibration provenance. See [durable capture and projection checkpoints](EXL3#durable-capture-recovery-and-projection-checkpoints) for current resume options and [retired EXL3 metadata switches](EXL3#retired-exl3-metadata-switches) for keys that warn on load and are dropped on save.

### GGUFConfig and structured bits

#### GGUFConfig fields

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `bits` | `Union[int, str, GGUFBits]` | `4` | Weight precision; normalization and method-specific restrictions are described below. Kernel validation can be narrower than configuration parsing. |
| `format` | `Optional[str]` | `None` | Authoritative serialized layout. Usually a FORMAT value; GGUF, FP8, and BitsAndBytes instead expose a subtype string and resolve their family separately. |
| `shape_fallback` | `bool` | `True` | For incompatible row widths, use llama.cpp's [block-size fallback](GGUF#block-size-fallback-for-unaligned-rows) when available. Set to `False` for preflight rejection of incompatible widths. Saved in the checkpoint config. |
| `method` | `METHOD` | `METHOD.GGUF` | Fixed GGUF, init=False: not a direct GGUFConfig constructor argument. |
| `group_size` | `int` | `-1` | Fixed -1, init=False. Block geometry belongs to the chosen GGUF subtype. |
| `desc_act` | `Optional[bool]` | `False` | Fixed False, init=False: not a GGUF constructor argument. |
| `sym` | `bool` | `True` | Fixed True, init=False. This marker does not override the subtype's scale/minimum or codebook semantics. |
| `_gguf_bits` | `GGUFBits` | `computed; init=False` | Internal computed GGUFBits runtime specification; not accepted in __init__ and excluded from repr/equality. |

GGUF's method/group_size/desc_act/sym fields are `init=False`; direct constructors must not pass them. The factory filters them out. Public `bits` is an integer and `format` a subtype such as `q_0`, `q_k_m`, `iq_xxs`, `mxfp4` or `nvfp4`; `runtime_bits` holds the combined GGUFBits object. A full alias in `bits` and an explicit incompatible subtype raise rather than silently changing one. There is no seven-bit GGUF config.

#### GGUFBits fields

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `bits` | `int` | `required` | Positive integer logical width. from_string additionally enforces a registered alias; raw component construction validates components, not membership in the alias table. |
| `version` | `str` | `required` | GGUFBits encoding family: q, iq, tq, mxfp, or nvfp. |
| `variant` | `str` | `required` | GGUFBits subtype component: empty string, 0, 1, k, xxs, xs, s, m, or nl. |
| `quality` | `Optional[str]` | `None` | Optional GGUF quality tag: None, xs, s, m, l, or g128. |

`QuantBits` is an alias of `GGUFBits`, not a second class. `GGUFBits.from_string()` / `.from_alias()` parse registered names with strip/lower and hyphen-to-underscore normalization; `.to_string()` / `.serialize()` produce the full alias and `.to_public_format()` removes width except for width-in-name formats. `BaseComplexBits` supplies integer/index/float conversion, width/name properties, width-based arithmetic and ordering; equality between complex specifications compares the full alias, while equality to an integer compares width. Do not treat two same-width GGUF encodings as identical storage.

#### Every registered GGUF bits alias

| Full alias | Width | Public format | Approximate BPW used by config logging |
| --- | --- | --- | --- |
| `q1_0` | 1 | `q_0` | 1.125 |
| `q1_0_g128` | 1 | `q_0_g128` | 1.125 |
| `q2_0` | 2 | `q_0` | 2.25 |
| `q4_0` | 4 | `q_0` | 4.5 |
| `q4_1` | 4 | `q_1` | 5.0 |
| `q5_0` | 5 | `q_0` | 5.5 |
| `q5_1` | 5 | `q_1` | 6.0 |
| `q8_0` | 8 | `q_0` | 8.5 |
| `q8_1` | 8 | `q_1` | 9.0 |
| `q2_k` | 2 | `q_k` | 2.625 |
| `q2_k_s` | 2 | `q_k_s` | 2.625 |
| `q2_k_m` | 2 | `q_k_m` | 2.625 |
| `q3_k` | 3 | `q_k` | 3.4375 |
| `q3_k_s` | 3 | `q_k_s` | 3.4375 |
| `q3_k_m` | 3 | `q_k_m` | 3.4375 |
| `q3_k_l` | 3 | `q_k_l` | 3.4375 |
| `q4_k` | 4 | `q_k` | 4.5 |
| `q4_k_s` | 4 | `q_k_s` | 4.5 |
| `q4_k_m` | 4 | `q_k_m` | 4.5 |
| `q5_k` | 5 | `q_k` | 5.5 |
| `q5_k_s` | 5 | `q_k_s` | 5.5 |
| `q5_k_m` | 5 | `q_k_m` | 5.5 |
| `q6_k` | 6 | `q_k` | 6.0 |
| `q8_k` | 8 | `q_k` | 9.125 |
| `iq1_s` | 1 | `iq_s` | 1.5625 |
| `iq1_m` | 1 | `iq_m` | 1.75 |
| `iq2_xxs` | 2 | `iq_xxs` | 2.0625 |
| `iq2_xs` | 2 | `iq_xs` | 2.3125 |
| `iq2_s` | 2 | `iq_s` | 2.5625 |
| `iq3_xxs` | 3 | `iq_xxs` | 3.0625 |
| `iq3_s` | 3 | `iq_s` | 3.4375 |
| `iq4_nl` | 4 | `iq_nl` | 4.5 |
| `iq4_xs` | 4 | `iq_xs` | 4.25 |
| `tq1_0` | 1 | `tq_0` | 1.6875 |
| `tq2_0` | 2 | `tq_0` | 2.0625 |
| `mxfp4` | 4 | `mxfp4` | 4.25 |
| `nvfp4` | 4 | `nvfp4` | 4.5 |

Default aliases by integer width are 1→q1_0, 2→q2_0, 3→q3_k, 4→q4_0, 5→q5_k_m, 6→q6_k, 8→q8_0. Alias recognition is a config capability, not a guarantee that every GGUF backend implements that subtype; consult [GGUF](GGUF).

A full GGUF alias in `format` or protocol `export.variant` must agree with `bits`. See [GGUF subtype resolution](GGUF#method-checkpoint-family-and-public-subtype) for valid pairs and errors.

#### Generic bits and FP8 format strings

Bit-width validation happens when constructing or loading configs and normalizing per-module `dynamic` overrides, before packing or kernel selection. Numeric strings and integral floats such as `"4.0"` and `4.0` are accepted. Booleans, non-finite values and unsupported widths raise. EXL3 validates the rate against its codebook.

| Method | Supported config widths |
| --- | --- |
| GPTQ / RTN | 2, 3, 4, 5, 6, 7, 8 |
| AWQ | 2, 3, 4, 8 |
| QQQ / Paro | 4 |
| FP8 | 8 |
| NF12 | 12 |
| CPTC | 1–6, subject to `trellis_depth` and `table_q` |
| FTQ | 1–8 in steps of 0.125 |
| FITQ | 2, 2.5, 3, 3.5, 4, 5, 6 |
| BitsAndBytes | 4, 8 |
| EXL3 | Integers 1–8 with `3inst`, `mcg`, or `mul1`. Additional rates are 1.5, 2.5, and 3.5 with `mul1`. Q4NX supports 2.5, 3, and 3.5. R4NX supports 2.5, 3, 3.5, and 4. |
| GGUF | 1, 2, 3, 4, 5, 6, 8; subtype compatibility also applies |
| VPTQ | Nominal label 1 through 8, derived from vector/codebook settings |

This is the `METHOD_SUPPORTED_BITS` config contract, not a guarantee that every kernel supports each width. GPTQ 5/6/7 automatically changes the entire checkpoint family to `gptq_p`, including when only a positive dynamic rule uses one of those widths. Explicit `gptq_p` supports 2..8, but kernels require int32 words and planar alignment. `GGUFBits.bits` itself must be a positive Python integer (not bool or float); alias parsing also requires a registered encoding.

| Accepted FP8 aliases | Canonical format |
| --- | --- |
| e4m3, float8_e4m3, float8_e4m3fn | float8_e4m3fn |
| e5m2, float8_e5m2 | float8_e5m2 |
| e4m3fnuz, float8_e4m3fnuz | float8_e4m3fnuz |
| e5m2fnuz, float8_e5m2fnuz | float8_e5m2fnuz |
| e8m0, e8m0fnu, float8_e8m0, float8_e8m0fnu | float8_e8m0fnu |

None, empty string, or the `fp8` family token defaults to float8_e4m3fn. BitsAndBytes similarly accepts a family token/empty string and selects fp4 or int8 from bits. FP8/BitsAndBytes family resolution uses the method as well as subtype strings; do not coerce these public subtype strings through `FORMAT(...)`.

### Fallback and smoothing

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `strategy` | `FallbackStrategy` | `FallbackStrategy.RTN` | Fallback center/range rule; normalized to FallbackStrategy when nested in BaseQuantizeConfig. |
| `threshold` | `int \| float \| str` | `'0.5%'` | Trigger below this captured-token count or calibration percentage string. Standalone dict normalization without a threshold also uses 0.5%; module override dictionaries inherit the enclosing threshold. |
| `smooth` | `Optional[SmoothMethod]` | `None` | Optional SmoothMethod/string/dict. In PreProcessorConfig this is a legacy alias for smoother; in Fallback/WeightOnlyConfig it configures that flow only. |

`fallback=None` disables the configured coverage threshold and ordinary GPTQ's NaN-to-mock retry. Scalar strings/numbers are thresholds and select RTN; dictionaries normalize strategy and smoothing. `Fallback()` and standalone `fallback={}` both use `"0.5%"`. This is a strict low-coverage trigger: fewer captured module-forward tokens than the absolute count, or the percentage relative to calibration. It is useful when expert routing underexposes modules.

`Fallback.threshold` accepts finite nonnegative counts (numbers or numeric strings) and percentage strings such as `"0.5%"`. `True` triggers for zero observed tokens only. Use `0`, `"0"`, `"0%"`, `None`, `False`, or `""` to disable the threshold. Negative and non-finite values and malformed strings raise at construction, including when supplied in config or per-module fallback dictionaries.

Ordinary GPTQ and QQQ separately force RTN for zero captured samples, even with `fallback=None`, a zero/false threshold, or another configured strategy. QQQ also returns directly through its selected fallback after an inverse-Hessian failure when the coverage threshold permits it. GPTAQ and FOEM honor the same absolute or percentage threshold for positive coverage, with percentages based on the full calibration token count and guard zero samples or a missing Hessian separately. They use the shared RTN helper when Hessian inversion exhausts its damping/floor attempts, not ordinary GPTQ's NaN retry. See [GPTQ fallback behavior](GPTQ#insufficient-calibration-fallback) and [QQQ solver behavior](QQQ#quantizer-api-and-results).

AWQ applies the effective strategy below to its own packed grid when it falls back to plain quantization. A module’s `dynamic` fallback can override the strategy. See [AWQ fallback semantics](AWQ#loss-and-fallback-semantics).

In the Torch Paro processor, the threshold is checked against each module's captured token count before optimizer sampling. A below-threshold module uses identity rotations and RTN, not the configured fallback strategy; in grouped scopes it is excluded from optimization without excluding the rest of the group. See [Paro low-coverage fallback](ParoQuant#low-coverage-fallback).

Tetra and FITQ check the run-level `Fallback.threshold` against each projection's captured token count. A projection below the threshold keeps its weight rotation and method-specific encoder, with each block encoded independently. Only the threshold controls this path. See [Tetra low-coverage fallback](Tetra#low-coverage-fallback) and [FITQ low-coverage fallback](FITQ#low-coverage-fallback).

| FallbackStrategy | Center / range rule |
| --- | --- |
| RTN / rtn | Quantizer min/max round-to-nearest |
| MIDPOINT / midpoint | Center (min+max)/2, range max-min |
| MEAN / mean | Mean center, range 2*max(abs(w-mean)) |
| MEDIAN / median | Median center, range 2*max(abs(w-median)) |
| STDCLIP / stdclip | Mean center with standard-deviation clipping |

Fallback dictionaries accept `strategy`, `threshold`, and `smooth`, plus the legacy aliases `smooth_method`/`clip_method` and knobs `smooth_percentile`, `smooth_mad_k`, `smooth_mse_steps`, `smooth_mse_maxshrink`, `smooth_outlier_pct`, `smooth_rms_k`, `smooth_log_mu`, and `smooth_axis`. Unknown keys raise `TypeError`. `Fallback(smooth={...})` parses and validates the descriptor at construction. Smoothing remains opt-in for fallback and whole-model RTN.

Smoother values in `dynamic` rules are also validated at config construction. This covers `fallback` (including its nested `smooth`), `preprocessors`, `smoother`, and `smooth` when the method accepts those keys. Invalid values raise an error that identifies the rule pattern and key.

Calibrated GPTQ, QQQ, AWQ, ParoQuant, VPTQ, MACaQ, and EXL3 reject an active top-level smoother, whether set through `smoother`, the legacy `smooth` alias, or a `SmootherConfig` entry in `preprocessors`. Use `Fallback(smooth=...)` for GPTQ or QQQ fallback only; the other calibrated methods reject that setting too. Per-module `dynamic` rules are checked for unsupported `smoother`, `smooth`, and `fallback.smooth` overrides.

Weight-only recipes reject `Fallback(smooth=...)`, including in `dynamic`. Put supported smoothers at the top level or in a module rule for RTN, GGUF, or BitsAndBytes. CPTC, NF12, TT block-float, and FP8 reject both top-level and fallback smoothers. GGUF and BitsAndBytes reject `SmoothMSE` during packing if the block meets its `group_size_threshold`; use a supported clipping smoother such as `SmoothMAD` instead.

Older checkpoints can still load. GPT-QModel warns when it drops previously recorded but unapplied smoother settings, keeps the tensors unchanged, and writes the corrected config on save. See [smoother applicability](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/docs/smoother-applicability.md).

#### Every Smooth method

All methods inherit `name` and `group_size_threshold` from `SmoothMethod`. Concrete constructors supply `name` and validate parameter ranges. When called directly, constructors reject booleans and other incorrect numeric types with `TypeError`; non-finite or out-of-range numbers raise `ValueError`. Method dictionaries require `type` or its legacy alias `name` and reject keys outside that method's schema. A missing method name raises `ValueError`, and unknown keys raise `TypeError`. The parser converts supplied fields to their expected types and uses the dataclass defaults for omitted fields. The string `"none"` or dictionary `{"type": "none"}` disables smoothing. Serialized descriptors use `type` and `group_size_threshold`.

A `smoother` wrapper dictionary accepts only `smooth`. A preprocessor dictionary with `code="smoother"` accepts `code` and `smooth`, with method fields inside the `smooth` value.

#### SmoothMethod

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `name` | `str` | `required` | Smoother name identifying the algorithm in serialized descriptors. |
| `group_size_threshold` | `int` | `128` (`0` for `SmoothMSE`) | Nonnegative integer. Apply smoothing only when the effective quantization group size reaches this threshold. |

#### SmoothPercentile

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `percentile` | `float` | `99.0` | Magnitude-clipping percentile on the 0–100 scale; valid values satisfy `1 < percentile <= 100`. Use `99`, not `0.99`. |

```python
def __init__(self, percentile: float = 99.0, group_size_threshold: int = 128):
    ...
```

#### SmoothPercentileAsymmetric

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `low` | `float` | `0.5` | Lower raw-weight percentile on a 0–100 scale. Use `0` to disable the lower clip, or a value in `[0.1, high)`. |
| `high` | `float` | `99.5` | Upper raw-weight percentile on a 0–100 scale. Must be greater than `1` and `low`, and at most `100`. |

```python
def __init__(self, low: float = 0.5, high: float = 99.5, group_size_threshold: int = 128):
    ...
```

#### SmoothMAD

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `k` | `float` | `2.75` | Positive MAD clipping multiplier. The smoother keeps any weight that would move by more than half a quantization step. |

```python
def __init__(self, k: float = 2.75, group_size_threshold: int = 128):
    ...
```

#### SmoothMSE

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `steps` | `int` | `32` | Shrink-search step count; must be an integer of at least 1. |
| `maxshrink` | `float` | `0.8` | Smallest range multiplier; requires `0 < maxshrink <= 1`. |

The dedicated search in RTN and the GPTQ/QQQ fallbacks scores saliency-weighted squared reconstruction error. Low-sample GPTQ/QQQ fallbacks preserve the Hessian diagonal when calibration supplied input-channel energy. GPTQ prefers the live diagonal over an older finalized Hessian. RTN and fallbacks without usable activation statistics use per-element weight magnitude plus the row's mean magnitude. See [smoother behavior](Rotation-Smoothing-and-Norm-Tuning#fallback_smoothpy-numerical-contract).

```python
def __init__(self, steps: int = 32, maxshrink: float = 0.8, group_size_threshold: int = 0):
    ...
```

`SmoothMSE()`, `"mse"`, and `{"type": "mse"}` all default to `group_size_threshold=0`. An explicit `None` in a dictionary also selects that default. An explicit integer, including a threshold saved in checkpoint JSON, takes precedence.

The search scores both `maxshrink` (clamped to at least `0.001` internally) and the full range at multiplier `1.0`. It keeps the full range on a tie with that baseline and selects a narrower range only when it reduces the measured reconstruction error. See [smoother behavior](Rotation-Smoothing-and-Norm-Tuning#fallback_smoothpy-numerical-contract).

#### SmoothOutlier

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `pct` | `float` | `1.0` | Percentage of highest-magnitude values treated as outliers; requires `0 <= pct < 100`. |

```python
def __init__(self, pct: float = 1.0, group_size_threshold: int = 128):
    ...
```

#### SmoothSoftNorm

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `k` | `float` | `3.0` | Positive normalized RMS/z-score bound. |

```python
def __init__(self, k: float = 3.0, group_size_threshold: int = 128):
    ...
```

#### SmoothLog

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `percentile` | `float` | `99.0` | Log-magnitude clipping percentile; requires `1 < percentile <= 100`. |
| `mu` | `float` | `8.0` | Positive log companding strength for clipping and inversion. |

```python
def __init__(self, percentile: float = 99.0, mu: float = 8.0, group_size_threshold: int = 128):
    ...
```

#### SmoothRowCol

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `axis` | `str` | `'row'` | RMS normalization direction; stripped and lowercased, then must be `"row"` or `"col"`. |

```python
def __init__(self, axis: str = "row", group_size_threshold: int = 128):
    ...
```

`SmoothMAD()` and its dictionary/string forms use **k=2.75** by default. `percentile_asymmetric` is accepted as an alias for `percentile_asym`. Percentile clips magnitudes; asymmetric percentile clips raw tails; MAD clips around the median; MSE searches a shrink range; Outlier clips highest magnitudes; SoftNorm clips normalized deviations; Log clips companded magnitudes and inverts the threshold; RowCol normalizes by row/column RMS and carries the scale through quantization. These settings are not interchangeable with the MSEConfig quantizer objective/workspace controls.

### NormConfig and embedding targeting

#### NormConfig fields

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `teacher` | `Any` | `None` | Required unquantized reference model path/HF id or loaded module for normalization distillation; None raises. |
| `types` | `Tuple[NormType, ...]` | `(NormType.RMSNORM,)` | Normalization families to tune. Accepts one string/NormType or an iterable, deduplicates in order to a nonempty tuple; None selects RMSNorm. |
| `steps` | `int` | `400` | Positive normalization-tuning step count. |
| `lr` | `float` | `0.001` | Finite positive normalization-tuning learning rate. |
| `reg` | `float` | `0.001` | Finite nonnegative L2 pull toward each checkpoint parameter, relative to its mean absolute effective value. |
| `seed` | `int` | `0` | Normalization-tuning RNG seed. |
| `skip` | `str` or `Tuple[str, ...]` | `()` | Tagged module-name suffixes to exclude. Accepts a single suffix string or a sequence. An empty string becomes `()`. |

NormConfig is a `requantize(norm=...)` argument, not a BaseQuantizeConfig field. It distills next-token distributions from an unquantized teacher while training only eligible model-tree `:norm` modules plus `pre_lm_head_norm_module`; packed quantized tensors are not modified. RMSNorm includes mean-free gain normalization and Gemma-style `1 + weight`; LayerNorm includes mean-centered normalization with optional bias. Pass a teacher explicitly; `NormConfig()` alone raises.

#### QuantizeEmbedConfig fields

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `embed_quant_mode` | `QuantizeEmbed` | `QuantizeEmbed.OUTPUT` | Selects input, output, or both. The config normalizes exact strings `"input"`, `"output"`, and `"both"` to the enum; other values raise `ValueError`. |
| `embed_only` | `bool` | `True` | `True` limits the operation to embeddings; `False` also permits the rest of the model. Non-booleans such as `"False"` and `1` raise `TypeError`. |

`QuantizeEmbedConfig` belongs to the `quantize()` and `requantize()` argument `embed_quant_config`, not the factory field table. That argument takes a `QuantizeEmbed` enum or a `QuantizeEmbedConfig`, not a bare string. An existing config is revalidated on entry, so invalid edits fail before layer replay. The legacy `embed_quant_mode` argument still takes an enum and cannot be supplied alongside `embed_quant_config`. Embedding-only flows can disable disk offload. See [embedding config validation](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/docs/embedding-quantization-config.md) and [Quantization Lifecycle](Quantization-Lifecycle).

Choosing a mode does not make it legal on every entry point. A fresh `quantize()` rejects input/both modes and tied output heads before calibration. Use `requantize()` on a loaded quantized checkpoint for input or both; an untied output remains eligible during fresh quantization. See the [endpoint support matrix](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/docs/embed-endpoint-quantize.md).

### MoE routing

#### MoEConfig

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `routing` | `BaseMoERouting` | `required` | Required BaseMoERouting instance; a tagged dictionary is normalized only when supplied through BaseQuantizeConfig.moe. |

#### ExpertsRoutingOverride

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `num_experts_per_tok` | `Union[int, str]` | `MOE_ALL_EXPERTS` | Positive int/numeric string or all (trimmed, lowercase). all resolves to expert count; a larger integer is clamped to available experts. |

#### ExpertsRoutingBypass

| Field | Declared type | Declared default | Meaning and normalization |
| --- | --- | --- | --- |
| `batch_size` | `Optional[int]` | `None` | Number of expert modules per bypass batch in qualifying subsets. None leaves execution unchunked. Requires a positive int; positive digit strings such as `"2"` are stripped/coerced. Zero, negatives, bools, floats, and invalid strings raise at construction and are revalidated by the staged consumer. |

`BaseMoERouting` is an empty marker dataclass. `MoEConfig.to_dict()` writes `{"routing": {"class": "ExpertsRoutingOverride" or "ExpertsRoutingBypass", ...}}`; dictionary parsing requires that class tag. Override changes effective top-k; bypass forwards the full calibration data to each expert and can batch modules to reduce memory. These controls affect calibration, not the final model's intended inference routing policy.

`ExpertsRoutingBypass` raises `ValueError` before calibration when the model definition does not declare `moe_lifecycle_hooks`; it no longer silently falls back to sparse routing with a warning. PhiMoE now declares the gate/up/down lifecycle hooks, and its top-k override uses a compatible router forward when the requested value differs from native top-2. See [MoE routing and lifecycle support](Multimodal-and-MoE-Models#moe-configuration-and-examples).

### AdapterConfig / Lora

There is **no `AdapterConfig` class or export in this source revision**. The `adapter` field accepts the runtime `Lora` object or a data-only dictionary with `name="lora"`. Do not import an invented `AdapterConfig`; use:

```python
from gptqmodel.adapter.adapter import Lora

# Source signature:
# def __init__(self, rank: int, path: str = None, lora_A: torch.Tensor = None, lora_B: torch.Tensor = None):
adapter = Lora(rank=16, path="./eora")
```

| Parameter | Default | Meaning |
| --- | --- | --- |
| rank: int | required | Adapter rank; loading can resolve an unspecified rank from saved PEFT config. |
| path: str | None | Adapter directory/repository, not a .safetensors filename. Paths are stripped; path-like values become filesystem strings. Remote loading has separate pin/integrity validation. |
| lora_A: torch.Tensor | None | Optional preloaded first projection. |
| lora_B: torch.Tensor | None | Optional preloaded second projection. |

`normalize_adapter()` accepts Adapter instances or a dictionary, requires a registered name (currently only `lora`), and rejects non-tensor supplied projection values. `Lora.to_dict()` emits name, path, and rank. The adapter adds `(x @ lora_A) @ lora_B` with the configured scale. The projections follow the input device, with their dtype fixed at dense attachment or at the first eager quantized forward. EoRA is saved as PEFT-style `adapter_config.json` and `adapter_model.safetensors`, with dynamic adapter rank patterns handled separately by the writer. See [EoRA runtime loading](EoRA#runtime-loading).

### Enum reference

#### METHOD

| Member | Serialized value |
| --- | --- |
| `METHOD.GPTQ` | `gptq` |
| `METHOD.ADMMQ` | `admmq` |
| `METHOD.OSTQUANT` | `ostquant` |
| `METHOD.GGUF` | `gguf` |
| `METHOD.FP8` | `fp8` |
| `METHOD.NVFP4` | `nvfp4` |
| `METHOD.MACAQ` | `macaq` |
| `METHOD.NF12` | `nf12` |
| `METHOD.CPTC` | `cptc` |
| `METHOD.FTQ` | `ftq` |
| `METHOD.FITQ` | `fitq` |
| `METHOD.TT_BLOCKFLOAT` | `tt-blockfloat` |
| `METHOD.BITSANDBYTES` | `bitsandbytes` |
| `METHOD.QQQ` | `qqq` |
| `METHOD.AWQ` | `awq` |
| `METHOD.EXL3` | `exl3` |
| `METHOD.PARO` | `paro` |
| `METHOD.VPTQ` | `vptq` |
| `METHOD.LLVQ` | `llvq` |

#### FORMAT

| Member | Serialized value |
| --- | --- |
| `FORMAT.GPTQ` | `gptq` |
| `FORMAT.GPTQ_V2` | `gptq_v2` |
| `FORMAT.GPTQ_P` | `gptq_p` |
| `FORMAT.GGUF` | `gguf` |
| `FORMAT.FP8` | `fp8` |
| `FORMAT.NVFP4` | `nvfp4` |
| `FORMAT.MXFP4_MACAQ` | `mxfp4_macaq` |
| `FORMAT.MXFP4` | `mxfp4` (MACaQ with both transforms disabled; retain `method="macaq"`) |
| `FORMAT.NF12` | `nf12` |
| `FORMAT.CPTC` | `cptc` |
| `FORMAT.FTQ` | `ftq` |
| `FORMAT.FITQ` | `fitq` |
| `FORMAT.TT_BLOCKFLOAT` | `tt_blockfloat` |
| `FORMAT.BITSANDBYTES` | `bitsandbytes` |
| `FORMAT.MARLIN` | `marlin` |
| `FORMAT.BITBLAS` | `bitblas` |
| `FORMAT.QQQ` | `qqq` |
| `FORMAT.EXL3` | `exl3` |
| `FORMAT.VPTQ` | `vptq` |
| `FORMAT.LLVQ` | `llvq` |
| `FORMAT.GEMM` | `gemm` |
| `FORMAT.GEMV` | `gemv` |
| `FORMAT.GEMV_FAST` | `gemv_fast` |
| `FORMAT.LLM_AWQ` | `llm-awq` |
| `FORMAT.PARO` | `paro` |

#### WeightOnlyMethod

| Member | Serialized value |
| --- | --- |
| `WeightOnlyMethod.RTN` | `rtn` |
| `WeightOnlyMethod.GGUF` | `gguf` |
| `WeightOnlyMethod.FP8` (rejected for export) | `fp8` |
| `WeightOnlyMethod.BITSANDBYTES` | `bitsandbytes` |
| `WeightOnlyMethod.NVFP4` | `nvfp4` |

#### VramStrategy

| Member | Serialized value |
| --- | --- |
| `VramStrategy.EXCLUSIVE` | `exclusive` |
| `VramStrategy.BALANCED` | `balanced` |

#### NormType

| Member | Serialized value |
| --- | --- |
| `NormType.RMSNORM` | `rmsnorm` |
| `NormType.LAYERNORM` | `layernorm` |

#### GcMode

| Member | Serialized value |
| --- | --- |
| `GcMode.INTERVAL` | `interval` |
| `GcMode.ON_STAGE_END` | `on_stage_end` |

#### QuantizeEmbed

| Member | Serialized value |
| --- | --- |
| `QuantizeEmbed.INPUT` | `input` |
| `QuantizeEmbed.OUTPUT` | `output` |
| `QuantizeEmbed.BOTH` | `both` |

#### PreProcessorCode

| Member | Serialized value |
| --- | --- |
| `PreProcessorCode.SMOOTHER` | `smoother` |
| `PreProcessorCode.AUTO_MODULE_DECODER` | `auto_module_decoder` |
| `PreProcessorCode.TENSOR_PARALLEL_PADDER` | `tensor_parallel_padder` |

FallbackStrategy is listed with its behavior above. Norm type strings are validated as enum values rather than generally lowercased; supply rmsnorm/layernorm exactly. `PreProcessorCode` values identify passes, not quantization algorithms.

### Serialization and checkpoint loading

When loading a native GPTQ checkpoint (`gptq`, `gptq_v2`, or `gptq_p`), dynamic rules can match either the released module name or its live name. For an aliased owner, the first rule in the checkpoint's normalized order wins across both spellings. A re-save records the effective rules under canonical module paths. [Checkpoint rule resolution](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/models/loader.py)

Canonical `method` wins over deprecated `quant_method` during JSON import, independently of mapping order. The HF-facing alias describes the export family: RTN exported as AWQ can retain `method="gptq"` while emitting `quant_method="awq"`. Packed GGUF safetensors now emit `quant_method="gptqmodel_gguf"` while retaining internal `method="gguf"`, preventing Transformers from treating them as standalone `.gguf` files. See [packing interoperability](Packing-Formats-and-Compatibility#hugging-face-optimum-and-autogptq-interoperability).

ADMM-Q checkpoints use `method="admmq"` and `quant_method="gptq"`. GPT-QModel uses the canonical method to restore `ADMMQConfig` and its solver fields from `meta`. The exported alias identifies the GPTQ packed-weight family.

FP8 checkpoint metadata uses `method="fp8"` / `quant_method="fp8"`. On load, the private legacy `gptqmodel_fp8` alias also resolves to `METHOD.FP8`; it is not emitted when serializing metadata. See [FP8 loading](FP8-and-NVFP4#load-and-select-a-backend).

Partial fallback dictionaries inherit the enclosing fallback threshold when used as module overrides; standalone dictionaries use `Fallback`'s `"0.5%"` default instead of drifting to `"1%"`. A strategy-only override therefore does not change expert coverage thresholds.

Typed dynamic values (`Fallback`, `MSEConfig`, smoothing descriptors, enums, and `torch.dtype`) serialize recursively to JSON-safe dictionaries, lists and scalar names. `from_quant_config(payload)`, `QuantizeConfig(**payload)`, and concrete constructors such as `GPTQConfig(**cfg.to_dict())` restore supported calibration/runtime fields stored under `meta`; explicit top-level settings win over their metadata copies.

The local-directory reader `from_pretrained` looks for `quantize_config.json`, then the legacy `quant_config.json`, then the `quantization_config` object in `config.json`. Model loading resolves remote artifacts before using this reader.

When a sidecar and the embedded config disagree on exclusions, the loader warns and honors exclusions from both. It compares the normalized `-:` rules, including rules derived from AWQ's `modules_to_not_convert` and the interop key `ignore`. The selected sidecar supplies positive overrides and other quantization settings. Keep both copies of the quantization metadata in sync when editing a checkpoint. [Checkpoint exclusion reconciliation](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/config.py)

Source signatures:

```python
def save_pretrained(self, save_dir: str, **kwargs):
    ...

@classmethod
def from_quant_config(cls, quantize_cfg, format: str = None):
    ...

@classmethod
def from_pretrained(cls, save_dir: str, **kwargs):
    ...

def to_dict(self):
    ...
```

```python
import copy
import json
from pathlib import Path
from gptqmodel.quantization import QuantizeConfig

Path("./config-only").mkdir(exist_ok=True)
qcfg.save_pretrained("./config-only")
restored = QuantizeConfig.from_pretrained("./config-only")
payload = copy.deepcopy(qcfg).to_dict()
print(json.dumps(payload, indent=2))
```

`save_pretrained()` on the config writes JSON only, not model weights, and does not create the directory itself. The model writer writes both the standalone config and `config.json.quantization_config`, plus provenance and weights.

| Item | Serialized behavior |
| --- | --- |
| Method/format | Both method + quant_method and format + checkpoint_format are emitted. Canonical code fields are method and format. |
| Common top-level | bits, dynamic, group_size, desc_act, lm_head, activation, pack_dtype name, rotation. None and empty dictionaries are omitted. GPTQ, RTN, QQQ, and AWQ serialize `sym`. |
| Metadata | Starts from a shallow copy of meta; adds fallback, offload, telemetry, pack_impl, GC/finalization/forward-parallel, true_sequential and placement strategy settings; MoE when enabled. Hooks add method-specific data. |
| GPTQ | meta contains scalar mse.norm, mock_quantization, act_group_aware, hessian, preprocessors, independent GPTAQ/FOEM settings, damping, static_groups and true_sequential. The model writer adds quantizer provenance. `gsq` and `gsq_training` are emitted at top level when set. |
| AWQ | Adds `zero_point: true`, `version`, `format`, and `meta.scale_search_chunked_activations`. `gsq` and `gsq_training` are emitted at top level when set. |
| RTN | Adds sym and meta.weight_only with smoothing descriptor. |
| Paro | Adds zero_point and krot at top level; all opt_* fields go under meta. |
| VPTQ | Adds codebook, vector, grouping, k-means, norm, permutation, block and damping settings at top level. |
| FP8 (load-only) | Records subtype and scale method/block size/semantics when serialized. |
| BitsAndBytes | Adds subtype, block_size and compress_statistics. |
| EXL3 | Adds exact `bits` and `head_bits` rates, `out_scales`, `codebook`, `tensor_storage` and calibration when present. Whole rates serialize as integers and half rates as floats. |
| GGUF | Omits group_size, desc_act, pack_dtype and GPTQ-specific offload/fallback/packing/placement metadata; retains subtype and bits. |
| Dynamic adapter entries | Removed from dynamic during to_dict(); serialized separately as rank patterns by adapter saving. |

`from_quant_config()` lowercases JSON keys, recognizes field synonyms, ignores unknown parameters with a log message, restores selected meta controls when not explicitly top-level, selects a concrete class and normalizes it. Manual `format=` conflicts with any serialized format/checkpoint_format rather than silently overriding it. `backend="llm-awq"` forces AWQ/LLM_AWQ/int16 detection. BITBLAS and BitsAndBytes force desc_act=False in this reader. Missing sym defaults to True with a warning except for selected fixed-format families.

The checkpoint reader also repairs older metadata by removing AWQ's `desc_act=True`, QQQ's `gptaq` and `act_group_aware=True`, and method-incompatible [MSE components](#mseconfig). It warns about what it removes. Supported components such as AWQ's `mse.clip_grid_budget` survive cleanup, including inside `dynamic` rules, and the next save records the cleaned config.

When loading checkpoint JSON, `from_quant_config()` uses a legacy alias only when its canonical field is absent, regardless of key order. For example, `{"bits": 4, "wbits": 8}` loads as four-bit. The same rule applies to these top-level fields.

| Canonical field | Legacy keys |
| --- | --- |
| `bits` | `w_bit`, `wbits` |
| `group_size` | `q_group_size` |
| `method` | `quant_method` |
| `format` | `version`, `checkpoint_format`, `bnb_quant_type` |
| `sym` | `zero_point` (negated) |
| `block_size` | `bnb_block_size` |
| `compress_statistics` | `bnb_compress_statistics` |

Constructor kwargs also give `method` precedence over `quant_method`. Keep compatibility keys consistent with the stored tensor layout. [Checkpoint config normalization](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/config.py)

#### Round-trip caveats

This is a checkpoint/inference descriptor, **not a lossless dump of every constructor field**:

* Ordinary GPTQ stores the scalar MSE exponent in `meta.mse`. Reapply its workspace budgets in a new calibration job. ADMM-Q stores the full MSE configuration there.
* `to_dict()` serializes a deep copy of `dynamic`: adapter entries are removed, bits and typed values are converted, and the live config is unchanged.
* GPTQ and its QQQ/VPTQ derivatives emit the preprocessing parent metadata. ParoConfig still has a separate metadata hook; do not assume every method persists the same preprocessing fields.
* GPTAQ and FOEM serialize independently, including either alone or both together. `static_groups` and damping are also written by config-only serialization and restored on factory/reader reload. Base serialization now explicitly writes `meta.true_sequential`, so `true_sequential=False` survives `to_dict()` and JSON save/reload instead of silently reverting to the default `True`; no model-weight save is needed to retain this calibration-order setting.
* Local `offload_to_disk_path` scratch locations are not added to generated checkpoint metadata. A new run chooses its own path. User meta keys can be overwritten by generated runtime/provenance keys.
* device, compute_device_filter, calibration_data_device and adapter are not ordinary top-level fields in the base to_dict payload. An adapter manifest is managed by its dedicated save path.
* EXL3 shares enum/dataclass serialization normalization, so dictionary telemetry/MSE and string `auto_dtype_cast` survive save/reload/re-save. Its execution-only offload, placement and worker settings are still not a portable calibration-job description.

### Implementation internals

`QuantizeConfigMeta` owns factory compatibility and dispatch. `_resolve_quantize_config_class`, `_prepare_target_quantize_config_kwargs`, and `_filter_quantize_config_payload_for_target_cls` prepare concrete objects. `resolve_quant_format` separates public subtypes from family identifiers. `clone_weight_only_config_for_module` deep-copies RTN/GGUF/FP8/BitsAndBytes/NF12 configs and applies that module's rule; GPTQ processor cloning handles calibration-specific overrides. `calculate_bits_per_weight()` logs an estimate rather than returning measured model size; GGUF/EXL3 override its estimate. NF12 escape-table overhead must also be counted when measuring actual storage.

### Pitfalls and edge cases

* A bare factory is **not** equivalent to bare BaseQuantizeConfig: the former produces GPTQConfig with different activation-ordering defaults.
* Constructor compatibility aliases are narrower than JSON compatibility aliases. Prefer canonical kwargs on concrete dataclasses.
* New quantization cannot target FORMAT.MARLIN despite its presence in supported-format lists for legacy loading.
* GPTQ_P requires planar-aware kernels; changing a JSON format label is not tensor conversion.
* Enums/subtypes indicate parser capabilities, not an exhaustive promise of GPU/ROCm/MLX hardware support. Read the backend and method pages before selecting non-default packing.
* Prefer concrete config classes when you want to validate an explicit set of constructor keywords.

### Source files

* `gptqmodel/quantization/config.py` — all dataclasses, enums, normalization, dynamic rules and JSON serialization.
* `gptqmodel/quantization/gsq_training_config.py` — `GSQTrainingConfig` fields and validation (see [GSQ](GSQ)).
* `gptqmodel/quantization/__init__.py` — public configuration exports.
* `gptqmodel/adapter/adapter.py` — Adapter/Lora, descriptor normalization and runtime application.
* `gptqmodel/models/base.py` — quantize/requantize, embedding argument normalization and MARLIN export rejection.
* `gptqmodel/models/loader.py` — device/rotation/family loading.
* `gptqmodel/models/writer.py` — checkpoint/provenance and adapter serialization.
* `gptqmodel/looper/gptq_processor.py` — module-specific calibration configuration.
* `gptqmodel/looper/weight_only_looper.py`, `gptqmodel/looper/stage_layer.py` — embedding and weight-only lifecycle.
* `gptqmodel/utils/packing.py`, `gptqmodel/utils/importer.py` — pack implementation and kernel feasibility.

### See also

* [Packing Formats and Compatibility](Packing-Formats-and-Compatibility)
* [Quantization Lifecycle](Quantization-Lifecycle)
* [GPTQ](GPTQ), [AWQ](AWQ), [GGUF](GGUF), [FP8 and NVFP4](FP8-and-NVFP4), [BitsAndBytes](BitsAndBytes)
* [EXL3](EXL3), [QQQ](QQQ), [VPTQ](VPTQ), [Paro](ParoQuant), [EoRA](EoRA)
* [Rotation, Smoothing and Norm Tuning](Rotation-Smoothing-and-Norm-Tuning)
* [Memory Offload and Multi-GPU](Memory-Offload-and-Multi-GPU)
* [Kernel Backends Reference](Kernel-Backends-Reference)
