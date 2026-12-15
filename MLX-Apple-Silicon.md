# MLX (Apple Silicon) 🍎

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

<a id="mlx-apple-silicon"></a>

Run and quantize supported models with Apple’s native MLX stack. This page is for Mac users choosing a first workflow, and for developers who need to understand how an existing packed checkpoint becomes an MLX executable layer.

## 🧭 Choose and understand

Start with the kind of artifact you have, rather than a kernel name. If you are still choosing a quantization approach, visit [Choosing a Method and Dtype](Choosing-a-Method-and-Dtype); if you already have a checkpoint, keep its method and layout metadata intact.

| Route | Choose this when | Consider another path when |
| --- | --- | --- |
| Native MLX-LM model quantization | You have a supported dense model and want an MLX directory using GPTQ or AWQ. | You need a full-model route for another algorithm; weight-level primitives do not supply that lifecycle. |
| Existing checkpoint → MLX inference | You have a supported packed GPTQ/AWQ or another explicitly supported layout and want generation on Apple Silicon. | Its qtype, dimensions, or model architecture are not supported by the converter/runtime. |
| MLX acceleration inside a Torch quantization run | You want supported processors to accelerate eligible weight work or Hessian factorization. | You expect that acceleration to export an MLX-LM model automatically. |
| Native weight-level APIs | You are implementing a processor or studying one layer’s packing and math. | You want a ready-to-run complete model quantizer. |

**Before you begin:** use Apple Silicon with the optional MLX dependencies, verify that MLX-LM supports the model, and budget memory for the dense source plus calibration/workspace. Hardware availability alone does not establish support for every method or packed layout.

| Reading level | Start here |
| --- | --- |
| Choose / understand | The route table above and [checkpoint versus runtime concepts](#concepts-method-checkpoint-runtime-and-tensor-layout) |
| Use it | [Requirements](#requirements-and-installation), [native model quantization](#quantize-a-model-directly-in-mlx), or [load an existing checkpoint](#loading-existing-checkpoints-for-mlx-inference) |
| Go deeper | [Weight-level APIs](#native-weight-level-quantization-apis), [exact transcoding](#packed-layouts-and-exact-transcoding), and [dtype/validation contracts](#benchmarks-and-numerical-validation) |

The high-level `quantize_mlx` method accepts **GPTQ or AWQ**. GPTAQ and RTN are separate choices at the lower-level/processor layer; their presence in the native API inventory does not broaden that high-level argument. See [QuantizeConfig](QuantizeConfig-Reference) for the GPTQ/GPTAQ/RTN distinction.

Guide source: [mlx_native.py](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/quantization/mlx_native.py), [mlx.py](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/utils/mlx.py).

### Overview

The contracts below describe [source revision 8f4b00546](https://github.com/ModelCloud/GPTQModel/tree/8f4b00546773beb12ff56ceed4c25ca5de0917af). Installed MLX-LM behavior and supported architectures can also vary by dependency version.

GPT-QModel's MLX support has three separate entry points:

| Workflow | Entry point | Result |
| --- | --- | --- |
| Quantize a dense MLX-LM model without loading a Torch model | `GPTQModel.quantize_mlx(...)` | Saved MLX-LM checkpoint; supports `method="gptq"` or `"awq"` |
| Load an existing GPT-QModel checkpoint for MLX inference | `GPTQModel.load(..., backend="mlx")` | Converts supported packed layers into an MLX model and uses MLX-LM generation |
| Use individual native quantization primitives | Functions in `gptqmodel/quantization/mlx_*.py` | Weight-level pseudo-quantized tensors, checkpoint payloads, optimization results, or processor bridges, depending on the function |

The third row is not an extended method list for the first row. In particular, `quantize_mlx(method="exl3")`, `method="rtn"`, `method="fp8"`, `method="qqq"`, and `method="paro"` are not accepted by the high-level native MLX-LM factory in this source tree. The existence of a native weight primitive does not imply a complete model calibration/export interface for that method.

## 🚀 Use it

### Requirements and installation

The `mlx` optional dependency group in `pyproject.toml` declares:

| Dependency | Requirement |
| --- | --- |
| MLX | `mlx>=0.32.4` |
| MLX-LM | `mlx_lm>=0.32.2` |
| NumPy | `numpy>=2.4.6` on Python 3.11 and `numpy>=2.5.4` on Python 3.12 and later |

```bash
pip install 'gptqmodel[mlx]' --no-build-isolation
```

The native compute kernels use `mx.fast.metal_kernel` and target Apple Silicon/Metal. The standalone EXL3 encoder and Paro processor availability probes explicitly require `sys.platform == "darwin"`, `platform.machine() == "arm64"`, and an importable `mlx.core`. The utility conversion module separately sets `MLX_AVAILABLE=False` if its MLX/MLX-LM runtime imports fail.

The native `GPTQModel.quantize_mlx(..., method="gptq")` workflow uses the MLX CPU stream for its inverse-Cholesky factorization. The [Torch MPS Hessian path](#metal-hessian-factorization-in-torch-quantization) uses a separate Metal implementation.

For Torch AWQ quantization, set `device="mps"` in `AWQConfig`. The AWQ scale search automatically uses the CPU for FP64 operations while replaying candidates on MPS. [AWQ setup](AWQ#-before-you-start)

### Quantize a model directly in MLX

Use `GPTQModel.quantize_mlx` for the supported high-level GPTQ/AWQ route. Replace the model placeholder below with a dense model directory or real Hub ID supported by MLX-LM. The example uses the loader’s default calibration-data route; customize it with representative tokenized data for your workload.

```python
from gptqmodel import GPTQModel

output = GPTQModel.quantize_mlx(
    "organization/dense-model",
    "./model-mlx-gptq",
    method="gptq",
    bits=4,
    group_size=64,
    num_samples=128,
    sequence_length=512,
    batch_size=8,
    damp_percent=0.01,
)
```

| Option | Default and behavior |
| --- | --- |
| `method` | `"gptq"`; lowercased and restricted to `gptq`/`awq` |
| `bits`, `group_size` | `4`, `64`; native GPTQ supports bits `2, 4, 8` and groups `32, 64, 128` |
| `num_samples`, `sequence_length` | `128`, `512`; passed to MLX-LM `load_data` when custom data is absent |
| `calibration_data` | `None`; otherwise supply a nonempty rank-2 token array, not text strings or a Python prompt list |
| `trust_remote_code` | `False`; when true, the installed MLX-LM `load` must explicitly expose this parameter or the wrapper raises `ValueError` |
| `seed` | `123`; seeds `mx.random` |
| `**kwargs` | Passed to `gptq_quantize_model_mlx` or MLX-LM `awq_quantize`; they are not a `QuantizeConfig` object or arbitrary loading options |
| Return | The `output_path` after `mlx_lm.utils.save` completes |

The loader uses `lazy=True, return_config=True`. For a Hub ID, saving resolves the cached `config.json` with `hf_hub_download(..., local_files_only=True)` to locate the source artifact directory. The source must therefore have been materialized in the local Hub cache by loading; this final lookup is not an independent network download.

<details>
<summary>📖 High-level API signatures</summary>

```python
@staticmethod
def quantize_mlx(model_id_or_path: str, output_path: str, method: str = "gptq", **kwargs):
    ...
```

Native implementation signature:

```python
def quantize_mlx(
    model_id_or_path: str,
    output_path: str,
    method: str = "gptq",
    bits: int = 4,
    group_size: int = 64,
    num_samples: int = 128,
    sequence_length: int = 512,
    trust_remote_code: bool = False,
    calibration_data=None,
    seed: int = 123,
    **kwargs,
):
    ...
```

</details>

### Loading existing checkpoints for MLX inference

```python
from gptqmodel import GPTQModel

model = GPTQModel.load("organization/quantized-model", backend="mlx")
text = model.generate(prompt="Explain groupwise quantization.", max_tokens=128)
```

This is the **GPT-QModel checkpoint conversion route**, not the direct native MLX-LM quantization route. To consume the latter's saved artifact, use MLX-LM:

```python
from mlx_lm import load, generate

model, tokenizer = load("./model-mlx-gptq")
text = generate(model, tokenizer, prompt="Explain groupwise quantization.")
```

For quantized checkpoints on Apple Silicon, `BACKEND.AUTO` checks the resolved model dtype when deciding whether to select MLX. For example, the GPTQ Marlin MLX checkpoint holder accepts FP16 and AUTO continues general backend selection for a BF16 request. [MLX auto-selection](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/models/loader.py)

#### Checkpoint holders versus executing kernels

`gptqmodel/nn_modules/qlinear/mlx.py` contains **Torch checkpoint holders** and conversion validators, not the final MLX `nn.Module` implementations. Their `forward` raises an error requiring conversion before inference. The common validator requires Darwin ARM64, importable MLX/MLX-LM, and `mx.metal.is_available()`.

The holders declare MPS as their Torch-side device, sharding support, and inference-only execution without adapters. Checkpoint dtype and feature-padding declarations vary by holder. The executable MLX modules have their own activation dtype rules.

| Holder class in `qlinear/mlx.py` | Source format / method | Bits | Declared group sizes | Feature alignment `(input, output)` |
| --- | --- | --- | --- | --- |
| `MlxQuantLinear` | GPTQ / GPTQ_V2 / GPTQ_P | `2,3,4,5,6,7,8` | `-1,16,32,64,128,256,512,1024` | `(32,32)` |
| `GPTQMarlinMlxQuantLinear` | GPTQ Marlin | `4,8` | `-1,32,64,128` | `(32,32)` |
| `GPTQBitBLASMlxQuantLinear` | GPTQ BitBLAS | `2,4,8` | `-1,32,64,128` | `(32,32)` |
| `AwqMlxQuantLinear` | AWQ GEMM | `2,3,4,5,6,7,8` | `-1,16,32,64,128` | `(8,8)` |
| `AWQMarlinMlxQuantLinear` | AWQ Marlin | `4,8` | `-1,32,64,128` | `(8,8)` |
| `AWQBitBLASMlxQuantLinear` | AWQ BitBLAS | `2,3,4,5,6,7,8` | `-1,32,64,128` | `(16,16)` |
| `AwqGemvMlxQuantLinear` | AWQ GEMV | `4` | `-1,64,128` | `(32,64)` |
| `AwqGemvFastMlxQuantLinear`, `LLMAwqMlxQuantLinear` | AWQ GEMV_FAST / LLM_AWQ | `4` | `-1,16,32,64,128` | `(64,8)` |
| `ParoMlxQuantLinear` | Paro | `4` | `-1,16,32,64,128` | `(32,8)` |
| `QQQMlxQuantLinear` | QQQ | `4` source bits | `-1,128` | `(64,64)` |
| `GGUFMlxQuantLinear` | Supported GGUF types below | `1,2,4,5,6,8` | Format/block dependent | `(32,8)` plus full source blocks |
| `BitsAndBytesMlxQuantLinear` | BNB NF4/FP4/INT8 | `4,8` | Format dependent | `(1,1)` |
| `FITQMlxQuantLinear` | FITQ | `2,2.5,3,3.5,4,5,6` | `-1` | `(16,16)` |
| `LLVQMlxQuantLinear` | LLVQ | `2` | `-1` | `(1,1)` |
| `TetraMlxQuantLinear` | Tetra | `2` | `-1` | `(1,1)` |
| `CPTCMlxQuantLinear` | CPTC direct packing and YAQA | `1`–`6` | `-1` | `(1,1)` |
| `NVFP4MlxQuantLinear` | Weight-only NVFP4 | `4` | Fixed 16-value scale blocks | `(16,1)` |
| `SINQMlxQuantLinear` | Uniform 1D SINQ | `2,3,4,8` | `-1,8,16,32,64,128,256,512,1024` | `(32,32)` |
| `TWLAMlxQuantLinear` | TWLA | `2` | `-1,16,32,64,128,256,512,1024` | `(16,1)` |

The table is a **registry declaration**, not the entire compatibility test. The repackers have additional constraints, notably native affine `_pack_rows` requires input width divisible by 32. Group-16 requires 32-input alignment even where a class declares a weaker generic alignment. Requested whole-row `-1` must map to a supported effective group or an input width >=128 divisible by 128. Shapes, source class, zero layout, `g_idx`, scale dtype, and runtime metadata are validated too.

GPTQ holders require `desc_act=False` and monotonically grouped `g_idx == arange(in_features)//group_size`; nontrivial activation-order permutations are not silently discarded. GPTQ/GPTQ_V2 require normalized raw-zero v2 state (`REQUIRES_FORMAT_V2=True`); GPTQ_P is explicitly accepted with raw zero codes despite legacy metadata. The Marlin holder repairs legacy zero-minus-one storage before MLX packing. The MLX GPTQ Marlin holder is symmetric-only. AWQ GEMM also declares `desc_act=False`; several AWQ-specific source holders permit both metadata values. Paro and QQQ require symmetric source layouts.

#### Conversion lifecycle and fallback

The `BACKEND.MLX` loader runs its internal conversion under `mx.stream(mx.cpu)` and restores the prior stream afterward. `_packed_mlx_weights` validates each supported source layer, transcodes checkpoint weights, creates the MLX-LM architecture from config, quantizes matching leaf modules, installs custom runtime wrappers, and loads transferred arrays. If packed layer names do not match the architecture's `to_quantized` modules, it returns `None` so the loader can take the appropriate fallback.

FP8 checkpoints are not supported by `BACKEND.MLX`. Use the [Torch FP8 backend](FP8-and-NVFP4#load-and-select-a-backend) for compatible FP8 checkpoints.

Supported conversion format values are `GPTQ`, `GPTQ_V2`, `GPTQ_P`, `GEMM`, `GEMV`, `GEMV_FAST`, `LLM_AWQ`, `MARLIN`, `BITBLAS`, `PARO`, `QQQ`, `GGUF`, `BITSANDBYTES`, `EXL3`, `MXFP4_MACAQ`, `MXFP4`, `NF12`, and `FITQ`. Each holder validates its own bit rate and group size. EXL3, NF12, and FITQ bypass the ordinary integer-bit gate on the top-level `bits` value.

The conversion wrapper checks each nonempty dynamic rule's effective `bits` value, using the base value if the rule omits `bits`. It accepts 2 through 8 integer bits at this step. Empty rule dictionaries skip the check.

| Conversion case | Behavior |
| --- | --- |
| Transferable packed source | Preserves supported checkpoint semantics through a method-specific transcode; logs transfer without requantization. This is not a statement that every method retains the original bit width; grouped QQQ and seven-bit affine sources change storage width as described below. |
| Untransferable ordinary GPTQ/AWQ | Legacy fallback dequantizes source layers, casts to FP16, builds an MLX-LM model, and calls `quantize_model`; this is **requantization**, not a bit-exact transcode |
| Legacy fallback group `-1` or `16` | Changes the config's group size to 64 before requantization |
| Special formats without transferable state | Paro, QQQ, GGUF, BNB, EXL3, MACaQ, NF12, FITQ, GEMV, GEMV_FAST, LLM_AWQ, Marlin, and BitBLAS raise a load error |
| Custom-runtime marker | `_gptqmodel_group16_runtime` or `_gptqmodel_custom_mlx_runtime` tells `models/loader.py` to retain the constructed runtime model directly |
| Ordinary native runtime | Loader uses a temporary MLX-LM save/config/tokenizer directory and reloads it with `mlx_lm.load` |

Do not assume every returned runtime can be serialized and reloaded by stock MLX-LM. The custom markers exist precisely because the ordinary loader only reconstructs native quantized layers. The generic fallback also consumes/empties parts of the source model during conversion; it is not an API for retaining two independently usable model copies.

### Transformers 5 RoPE configuration

Packed MLX transfer and the generic conversion path normalize a copied model config before building MLX modules or writing the temporary `config.json`. Transformers 5 `rope_parameters.rope_theta` becomes top-level `rope_theta`; non-default scaling fields become `rope_scaling`, while the original nested mapping remains available. The same translation applies inside `text_config`. This avoids silently changing positional encoding when mlx-lm reads only the flat keys.

Qwen3 and `gemma4_text` configs retain `rope_parameters` because their mlx-lm `ModelArgs` consume it directly. For `gemma3_text` and `gemma3n_text`, the `full_attention` mapping supplies global `rope_theta`/`rope_scaling`, while `sliding_attention.rope_theta` becomes `rope_local_base_freq`. Different local/global bases therefore no longer require rejection. Additional layer types or local scaling fields that mlx-lm's local-base-only representation cannot express still raise `ValueError` rather than being discarded.

For other architectures, identical per-layer-type rotary mappings can collapse to the flat representation; differing mappings still raise `ValueError`. Missing global `rope_theta` in a nonempty mapping logs a warning; set the needed bases explicitly rather than relying on mlx-lm defaults. The same rules apply within `text_config`. See [RoPE normalization](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/utils/mlx_rope.py) and the [runtime guide](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/docs/mlx-runtime.md#rope-configuration-transformers-5).

<!-- workflow:start -->
## Workflow at a glance

![MLX artifacts versus runtimes. Native model quantization and packed-checkpoint conversion are separate routes.](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/mlx-apple-silicon.svg)

**Reading the diagram:** Alternative routes. Failed transfer may requantize ordinary GPTQ/AWQ or reject special formats. A custom converted runtime is not automatically a stock MLX-LM reloadable export.

<details>
<summary>Text version of the workflow</summary>

- **Native MLX-LM quantization:** Load in MLX-LM → Calibration tokens → GPTQ or supported AWQ → Save MLX-LM artifact.
- **Packed checkpoint transfer:** Saved quantized model → Validate source state → Transcode packed state → Construct MLX runtime.

</details>

[Open full-size SVG](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/mlx-apple-silicon.svg)
<!-- workflow:end -->

## 🔬 Go deeper

The sections below separate full-model workflows, per-weight primitives, checkpoint holders, and executable modules. A lossless layout conversion preserves codes and metadata; requantizing onto a new grid can change values.

### Native GPTQ model algorithm

```python
def gptq_quantize_model_mlx(
    model,
    data,
    bits: int = 4,
    group_size: int = 64,
    fallback_bits: int = 6,
    fallback_group_size: int = 64,
    batch_size: int = 8,
    damp_percent: float = 0.01,
):
    ...

def inverse_hessian_mlx(hessian, damp_percent: float = 0.01):
    ...

def gptq_quantize_weight_mlx(
    weight, inverse_hessian, bits: int = 4, group_size: int = 64
):
    ...
```

The model path wraps exact `nn.Linear` and MLX-LM `SwitchLinear` leaf types with Hessian catchers. Only widths admitting a supported group size are caught. `_effective_group_size` tries `128, 64, 32`, taking the largest size no greater than requested that divides the width. Every caught layer must receive calibration activations; otherwise quantization raises rather than silently using an empty Hessian.

Hessian accumulation flattens tokens and accumulates FP32 covariance. `_hessian_partial_mlx` and `_accurate_matmul_mlx` split values into BF16-high and FP32-residual components to correct reduced-precision GPU matmul input arithmetic. Damping uses the maximum of `damp_percent * mean(diagonal)`, `max(diagonal) * 1e-6`, and `1e-12`; `damp_percent` must be strictly between zero and one. The CPU-stream Cholesky/inverse/upper-Cholesky sequence returns the factor needed by the group update.

The weight primitive accepts rank-2 or rank-3 weights, flattens output prefixes, and performs a fused Metal dispatch per group. It returns `(packed_weight, scales, biases)` in native MLX affine layout. Error feedback updates the remaining columns. Quantized layer scale dtype is restored to the original layer dtype using `set_dtype`.

Remaining leaf modules with `to_quantized` use the **fallback** bits/group size, defaulting to 6-bit/64. Widths with no eligible group are marked `False` in the returned quantization config; per-layer group reductions are explicitly recorded. Thus a “4-bit” native GPTQ run may deliberately include 6-bit fallback modules and unquantized modules. This path is not equivalent to selecting every Torch GPTQ option such as activation ordering or static groups.

#### Native AWQ model algorithm

```python
GPTQModel.quantize_mlx(
    "organization/dense-model",
    "./model-mlx-awq",
    method="awq",
    bits=4,
    group_size=64,
)
```

AWQ delegates to MLX-LM: it looks up `AWQ_MODEL_CONFIGS[config["model_type"]]`, rejects unsupported model types, distributes calibration with `dist_split(..., mx.distributed.init())`, calls `awq_quantize`, and runs `update_config`. The supported model table and AWQ keyword defaults belong to the installed MLX-LM version, not GPT-QModel's Torch AWQ processor. See [AWQ](AWQ).

### Concepts: method, checkpoint, runtime, and tensor layout

| Concept | Meaning in this backend |
| --- | --- |
| Native MLX-LM affine storage | Packed uint32 codes, scales, and **additive biases**. Reconstruction is `code * scale + bias`; this is not a GPTQ packed-zero tensor. |
| GPTQ/AWQ checkpoint conversion | Reads method-specific packed words, zero points, scale dtype, activation-order metadata, and layout. A same-bit conversion need not mean dequantize/requantize. |
| Pseudo-quantization | Returns floating values reconstructed from discrete codes. Those values are useful to calibration and error accounting but are not by themselves a packed inference checkpoint. |
| EXL3 weight orientation | Quantization pipeline uses `[input_features, output_features]`, unlike most weight primitives' `[output_features, input_features]`. |
| Native/custom runtime | Some converted layers require project MLX modules that MLX-LM's ordinary `QuantizedLinear` loader cannot reconstruct. Runtime construction and portable checkpoint serialization are different promises. |
| GGUF | Quantized byte payloads have their own scale and block conventions; they are not integer-affine aliases. |

See [Packing Formats and Compatibility](Packing-Formats-and-Compatibility) before interchanging files between GPT-QModel, Transformers, MLX-LM, and GGUF consumers.

### Automatic MLX acceleration inside Torch workflows

Several ordinary Torch quantization/packing paths can select MLX internally. This does **not** select the MLX inference backend, extend the high-level `quantize_mlx(method=...)` list, or mean the entire quantization loop runs in MLX. Their availability probes require Darwin ARM64 and importable `mlx.core`; unlike checkpoint-holder validation, these probes do not explicitly call `mx.metal.is_available()`.

| Calling path | Minimum weight elements | Additional selection conditions in this revision |
| --- | ---: | --- |
| `quantization/rtn.py` | `256 * 1024` | Rank-2 CPU/MPS weight, no smoothing, integer bits `2..8`, positive group size or `-1`. |
| `quantization/foem.py` | `256 * 1024` | CPU/MPS weight and same-device inverse factor; FOEM config with `alpha=0`, `beta` in `[0,1]`; no activation order, static groups, or MSE search; integer bits `2..8`; group `16,32,64,128` dividing width and equal to `blocksize`. |
| `quantization/qqq.py` | `4_194_304` | CPU/MPS weight and same-device non-`None` inverse factor; debug disabled; `blocksize=128`; group `-1` or width-dividing `128`; no static groups or MSE search; symmetric quantizer with matching group metadata and maximum code `7` for whole-row or `15` for grouped operation. |
| `nn_modules/qlinear/gguf.py` packing | `2 * 1024 * 1024` | Counts the contiguous FP32 CPU matrix after optional smoothing and input padding; otherwise uses the existing non-MLX GGUF packer. |
| `nn_modules/qlinear/bitsandbytes.py` four-bit packing | `4 * 1024 * 1024` | Four-bit branch; matrix has been converted to its configured compute dtype. |
| `nn_modules/qlinear/bitsandbytes.py` INT8 packing | `8 * 1024 * 1024` | INT8 branch; source matrix has been converted to FP16. |
| `looper/paro_processor.py` optimization | No element threshold in this branch | Nonempty captured inputs, CPU/MPS weight, module optimization scope, `opt_stage_impl="fast"`, and gradient checkpointing disabled. |

The [Metal block update](#metal-gptq-block-update) and [weight grid fit](#metal-weight-grid-fitting) have separate dispatch conditions. The [native weight-level APIs](#native-weight-level-quantization-apis) can be called directly with MLX arrays.

#### JIT linear algebra in Torch workflows

On Apple Silicon with `mlx.core` installed and Torch MPS available, GPT-QModel automatically uses the MLX linear algebra paths for eligible calls. These include reduced QR in Tetra and OST, reduced SVD in EoRA and LeapQuant, Cholesky in GSQ and EXL3 diagnostics, and inverse or pseudoinverse in Tenstorrent block-float quantization. The shared dense triangular solve can also select Metal for eligible FP32 MPS inputs. [Torch dispatcher](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/utils/metal_linalg.py) · [Triangular solve dispatch](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/utils/triangular.py)

The `gptqmodel_torch.linalg` package provides a `*_supported()` predicate for each operation. The predicates check the supported devices, dtypes, and shapes. Metal kernels compile on first use. Cholesky uses MLX's CPU stream for factorization and diagonal checks. Integrated calls fall back to the corresponding Torch operation when MLX is unavailable, a predicate rejects the input, the MLX call fails with `RuntimeError` or `ValueError`, or `torch.compile` is tracing. `eigh` uses Torch for all inputs. [Linear algebra operations](https://github.com/ModelCloud/GPTQModel/tree/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel_torch/linalg)

The dense `solve` dispatcher can use the fused `solve_ex` kernel for `left=True` with contiguous FP32 MPS operands that do not require gradients. It accepts 64 × 64 systems with 1–8 right-hand sides and matching batch dimensions containing at most 16 systems. See the source measurements for this and other JIT operations on M5 Ultra. [Solve predicate](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel_torch/linalg/solve.py) · [Metal linear algebra benchmarks](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/docs/metal-linalg.md)

Set `kernel={"metal_linalg": False}` in the quantization config to use Torch for both integrated dense linear algebra and Hessian factorization. This single [KernelConfig](QuantizeConfig-Reference#kernel-policy) field defaults to `True` and replaces both `GPTQMODEL_DISABLE_METAL_LINALG` and `GPTQMODEL_DISABLE_MLX_LINALG`. [Dense dispatch switches](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel_torch/linalg/_bridge.py) · [Hessian dispatch switch](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/utils/mlx_linalg.py)

The [packed NFX linear algebra helpers](NF28-and-NF57#run-linear-algebra-on-packed-matrices) select their execution path independently of these switches. They run eligible NF12 and NF28 norms, Cholesky factorizations, solves, and inverses with Metal decode.

Dense linear algebra and packed NFX share the Torch–MLX transfer code. It copies CPU inputs into MLX-owned memory. For MPS inputs, it imports through DLPack, checks the resulting dtype, and rebuilds the array from the raw host buffer if DLPack changes the dtype. The rebuilt array preserves the original shape. When using the bridge directly, keep the MLX view returned by `to_mx()` alive until all GPU operations that read it have synchronized. Releasing the view early can stall the next `mx.synchronize()`. Dense linear algebra copies results destined for CPU back into Torch-owned buffers and uses zero-copy DLPack for eligible Metal results returning to MPS. Copying across the CPU boundary prevents allocator corruption that could surface during MPS Cholesky or interpreter shutdown. [Shared Torch–MLX bridge](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel_torch/mlx_bridge.py) · [PR #8014](https://github.com/ModelCloud/GPTQModel/pull/8014)

For several inputs, use `arrays, backing = to_mx_many(tensors)` from `gptqmodel_torch.mlx_bridge`. The bridge synchronizes MPS once if any input is on MPS. `arrays` follows input order, so repeated references to the same tensor share one MLX array. Keep both `arrays` and `backing` alive until MLX finishes reading the inputs. `backing` holds one contiguous Torch tensor per distinct input object. On return to Torch, the bridge skips redundant dtype conversions and device transfers.

GPTQ block updates, inverse Hessian factors, SealKV encoding and replay, the standalone EXL3 encoder, and Paro optimization use the same bridge for Metal kernel outputs. When returning results to MPS, Torch imports the Metal buffers through DLPack without staging them on the CPU. CPU destinations receive independent copies. [Output transfer implementation](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel_torch/mlx_bridge.py)

FP64 transfers also copy directly from the raw host buffer, preserving both shape and precision. FP64 arrays are evaluated on the MLX CPU stream. The general dense Cholesky dispatcher uses Torch for FP64 inputs. [FP64 transfer and round-trip test](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/tests/test_nfx_mlx_transfer.py) · [Cholesky predicate](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel_torch/linalg/cholesky.py) · [PR #8060](https://github.com/ModelCloud/GPTQModel/pull/8060)

Packed NF28 linear algebra and the MLX NF28 projection share a word-wise Metal decoder. The packed vector norm keeps a DLPack view for compatible MPS results and copies CPU results into Torch-owned memory. Packed Cholesky decodes the full FP32 matrix once on Metal before handing it to Torch for factorization. The shared bridge runs without NumPy. [NF28 Metal decoder](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel_nfx/_metal_nf28.py) · [Packed vector norm](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel_nfx/fused_norm.py) · [Packed Cholesky](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel_nfx/fused_cholesky.py)

If you already hold both representations, call the [packed norm autotuner](NF28-and-NF57#run-linear-algebra-on-packed-matrices) to compare the dense and packed paths on your host.

#### CPTC YAQA FP64 Cholesky

[CPTC YAQA](CPTC#optional-yaqa-calibration) automatically computes the lower Cholesky factor of an eligible damped Hessian sketch on MLX's CPU stream. The matrix must be square, CPU-resident, and FP64, with at least 2048 rows. This path requires `mlx.core` and a Torch MPS device. Setting `metal_linalg=False` disables it. [Dispatch predicate](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel_torch/linalg/fp64_cholesky.py) · [PR #8073](https://github.com/ModelCloud/GPTQModel/pull/8073)

The solver keeps the factorization in FP64 and limits each direct MLX Cholesky call to blocks at most 1536 rows wide. YAQA uses `torch.linalg.cholesky` when the input is ineligible, the MLX call raises `RuntimeError` or `ValueError`, or the factor contains non-finite values. [YAQA dispatch](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/quantization/cptc_yaqa.py)

YAQA's block feedback also uses MLX's CPU stream for eligible batched FP64 triangular solves. The factor and right-hand side must be CPU tensors shaped `[batch, n, n]` and `[batch, n, k]`. The automatic path requires `8 <= n <= 16`, at least 16 batch entries, at least 640 right-hand-side columns, and at least 98,304 right-hand-side elements. It supports left solves with a non-unit diagonal. The same MLX and Torch MPS requirements and disable switches apply. The integrated dispatcher falls back to Torch for other shapes or when MLX fails. [Triangular solve predicate](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel_torch/linalg/solve_triangular.py) · [Torch fallback](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/utils/metal_linalg.py)

#### Metal Hessian factorization in Torch quantization

With `mlx.core` installed, Torch quantization on Apple Silicon can automatically use Metal for the inverse-Cholesky step. The solver computes a Cholesky factor of the damped Hessian with its rows and columns reversed, then uses a Metal triangular inverse with FP32 accumulation. This yields the upper factor `U` used for error compensation, where `U.T @ U` is the inverse of the damped Hessian. [Metal linear algebra](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/utils/mlx_linalg.py)

Metal requires a square, exactly symmetric FP32 Hessian with a side length divisible by 32. The minimum side length is 1024 on Torch MPS and 768 on CPU. CPU Hessians qualify when Torch MPS is available. The solver stages the damped Hessian to MPS and returns the inverse factor to CPU. The 768-row minimum covers Qwen3-MoE expert Hessians. [Dispatch gate](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/utils/mlx_linalg.py) · [Host Hessian benchmarks](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/docs/mlx-runtime.md#host-hessians)

The solver uses the MLX Cholesky implementation for eligible staged or MPS Hessians through 1536 rows. For larger eligible Hessians, it uses Torch for Cholesky and Metal for the triangular inverse. [Cholesky dispatch](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/utils/mlx_linalg.py) · [Cholesky shape limits](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel_torch/linalg/cholesky.py)

GPTQ, QQQ, Tetra, and FITQ use the shared solver. NVFP4, VPTQ's inverse helper, and the in-axis Tenstorrent block-float solver also check the same shape requirements before selecting Metal. Full VPTQ calibration uses FP64 Hessians. [Shared solver](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/quantization/gptq.py) · [NVFP4 solver](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/quantization/nvfp4.py) · [VPTQ solver](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/quantization/vptq.py) · [Block-float solver](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/utils/tt_blockfloat_quant.py)

The Metal triangular inverse uses 64-wide diagonal blocks when the factor size is divisible by 64 and 32-wide blocks for other eligible sizes. At recursion levels 512 rows wide or narrower, the solver batches the blocks at each level into one pair of FP32 matrix multiplications and one assembly. The batched kernels keep each block's accumulation order. In the upstream M5 Ultra benchmark, the 4096-row triangular inverse went from 190 to 31 Metal launches and from about 5.5 ms to 4.2 ms. [Triangular inverse implementation](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/utils/mlx_linalg.py) · [Hessian factorization benchmark](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/docs/mlx-runtime.md#speed)

Above the batched levels, each recursion step assembles its inverse blocks in one Metal dispatch. From 4096 rows, the solver evaluates the two halves before computing their cross term so it can release the intermediate blocks. The final assembly writes the inverse with both axes reversed. The Torch MPS Cholesky factor also passes to Metal without a full-size copy, using its contiguous transpose and kernels that read it in the original orientation. [Metal inverse implementation](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/utils/mlx_linalg.py)

The inverse factor is copied back into Torch-owned memory. The upstream benchmark measured the inverse's memory changes and the zero-copy MPS-to-MLX handoff on wide GPTQ layers. [Metal Hessian memory benchmark](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/docs/mlx-runtime.md#memory)

| Hessian | Metal peak before → after | Torch live peak before → after |
| --- | ---: | ---: |
| 4096 × 4096 | 198 MB → 145 MB | 256 MB → 192 MB |
| 8192 × 8192 | 843 MB → 578 MB | 1024 MB → 768 MB |

Hessians that fail the dispatch gate, including those with a side length that is not a multiple of 32, fall back to Torch. Set `kernel={"metal_linalg": False}` before quantization to force Torch factorization on CPU or MPS. [Dispatch gate and tile alignment](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/utils/mlx_linalg.py)

The Metal FP32 matrix multiply used by the triangular inverse stages aligned operand tiles with 16-byte vector loads. The kernel keeps the accumulator order. In the upstream comparison with scalar loads, square products at sizes 1024 through 4096 ran 1.2–1.5× as fast with bit-identical results. [Metal matmul implementation](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/utils/mlx_linalg.py)

#### macOS CPU Hessian factorization

On macOS, the Torch CPU factorization computes the lower Cholesky factor of an FP64 matrix and transposes it when the side length is at least 1024. This gives quantizers the upper factor while avoiding a crash in Apple Accelerate's upper Cholesky routine. The workaround applies automatically to eligible CPU calls in the shared GPTQ, QQQ, Tetra, and FITQ solver and in the NVFP4, VPTQ, and Tenstorrent block-float solvers. [Torch Cholesky helper](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/utils/torch_linalg.py)

#### Metal GPTQ block update

Torch GPTQ automatically uses the row-parallel Metal block update when `mlx.core` and MPS are available, the working weights are FP32 on MPS, and the inverse-Hessian factor is available. It requires the standard affine quantizer with the full integer code range and a positive dynamic group size. The group size must divide the block size or be a multiple of it. CPU weights, static groups, restricted code ranges, QQQ grids, and mock quantization use their existing paths.

For Torch GPTQ quantization on Apple Silicon, set `device="mps"` in `GPTQConfig`. The worker pool treats `mps` and `mps:0` as the same device, so forwarding and quantization select the same worker. [MPS worker dispatch](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/docs/gptq-metal-block-update.md)

Each launch processes a segment of the block, with one threadgroup per output row. Blocks up to 128 columns wide and divisible by four use a single SIMD group per row. Each lane handles four consecutive columns, and register shuffles broadcast the current column's error without a barrier in the per-column loop. Other block widths use the threadgroup kernel with one barrier per column. The kernel emits the per-weight loss terms directly, and Torch sums the loss over the same block shape as the eager loop. Set `kernel={"mlx_gptq_block": False}` to use the eager block loop for GPTQ and GPTAQ. [Metal kernel selection](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/quantization/mlx_gptq_block.py) · [GPTQ dispatch](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/quantization/gptq.py)

In the source benchmark on an M5 Ultra, a single 4096 × 4096 INT4 layer took 65.2 ms with the Metal block update and 355.3 ms with the eager loop. The benchmark used 64 calibration rows and a group and block size of 128, with timings reported as medians of five runs. [Metal block update and benchmark](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/docs/gptq-metal-block-update.md)

A separate 4096 × 4096 layer benchmark reports 45.6 ms with the previous Metal kernel and 42.8 ms with the single-SIMD-group variant, with bit-identical results. [Single-SIMD-group benchmark](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/docs/gptq-metal-block-update.md#the-barrier-free-variant)

Torch GPTAQ uses the same kernel and adds the activation correction inside the block. It also requires a dynamic group size of 16, 32, 64, or 128 that divides the projection's input width and equals the block size (128 by default). Tensor-parallel padding or an enabled MSE shrink search selects the eager block loop. Torch still applies the trailing correction and restores the original column order before packing when activation ordering is enabled. [GPTAQ dispatch](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/quantization/gptaq.py)

The source GPTAQ benchmark reports 83.9 ms with the Metal block update and 559.3 ms with the eager loop for a 4096 × 4096 INT4 layer. It used 64 calibration rows, group size 128, and `alpha=0.25`, with matching reconstructed weights and `avg_loss`. [GPTAQ benchmark](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/docs/gptq-metal-block-update.md#gptaq)

The block kernel fits the per-channel affine grid itself when the block size is a multiple of the dynamic group size and the segment contains one complete group. It fits from the weights as they entered the block, before applying the in-block updates. Groups that span blocks, a truncated final group, and fits with MSE shrink enabled keep the caller's fit. In the source benchmark, fusing the fit reduced a 4096 × 4096 GPTQ layer from 65.8 ms to 47.8 ms with 128 calibration rows and INT4 group size 128. Reconstructed weights and `avg_loss` matched bit for bit. [Fused fit and benchmarks](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/docs/gptq-metal-block-update.md#fitting-the-group-grid-inside-the-block-kernel)

After a Metal block, GPTQ accumulates the propagated error directly into the trailing weights with `torch.addmm(..., out=trailing_weight)`. The Metal GPTAQ path folds its activation correction into the error product before applying it. In the source's M5 Ultra benchmark for a 4096 × 4096 layer, GPTQ went from 42.4 ms to 40.4 ms and GPTAQ from 65.9 ms to 62.1 ms. Reconstructed weights and `avg_loss` matched bit for bit. [Trailing propagation and benchmark](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/docs/gptq-metal-block-update.md#the-trailing-propagation-accumulates-in-place)

#### Metal weight grid fitting

With `mlx.core` and Torch MPS available, `Quantizer.find_params()` can fit per-channel weight scales, zero points, and optional finite code bounds in one Metal dispatch. The fit requires a positive maximum integer code and a two-dimensional FP32 weight group on MPS with at least 262,144 elements and at most 1024 columns. Torch receives the fitted scales, zero points, and any code bounds as DLPack views on MPS, avoiding a CPU copy. Other fits, including activation fits, use Torch. [Metal grid fit](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/quantization/mlx_grid_fit.py) · [Grid-fit dispatch](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/quantization/quantizer.py)

When `mse.norm > 0`, the quantizer automatically uses the Torch shrink search. Set `kernel={"mlx_grid_fit": False}` to disable the separate Metal dispatch in `find_params()`. The fit inside the block kernel is controlled by `KernelConfig.mlx_gptq_block`. On an M5 Ultra, the source benchmark reports 0.251 ms for the separate Metal fit of one 4096 × 128 weight group and 0.760 ms for the eager fit. [Grid-fit benchmark](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/docs/gptq-grid-fit-metal.md)

### Native weight-level quantization APIs

These APIs operate on MLX arrays and are opt-in building blocks. Unless noted, a weight uses `[out_features, in_features]`. Caller-owned calibration, activation ordering, smoothing, packer selection, and model serialization are not implicitly supplied.

#### RTN, GPTAQ, FOEM, and QQQ

The functions in `mlx_gptaq.py` are reference implementations for direct tests and benchmarks. In `GPTQModel.quantize()`, eligible Apple Silicon layers use the row-parallel [Metal block update](#metal-gptq-block-update) with cross-group propagation in Torch. The reference functions propagate between groups in MLX and can produce small numerical differences across groups. [Reference implementation](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/quantization/mlx_gptaq.py)

Symmetric fitting in these implementations always mirrors the maximum absolute endpoint around zero, including all-nonnegative groups. This keeps fitted ranges consistent with fixed midpoint zero points and repairs excessive positive clipping; method options and packed layouts are unchanged. See [GPTQ range fitting](GPTQ#3-quantizer-parameter-selection-and-the-shrink-grid) and [QQQ weight quantization](QQQ#whole-row-and-grouped-weight-quantization).

```python
def quantize_rtn_weight_mlx(weight, *, bits=4, group_size=128, sym=True):
    ...

def gptaq_correction_mlx(delta_covariance, inverse_hessian, *, alpha=0.25):
    ...

def gptaq_quantize_weight_mlx(
    weight, inverse_hessian, correction, *, bits=4, group_size=128, sym=True,
):
    ...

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

def qqq_quantize_weight_mlx(weight, inverse_hessian, *, group_size=128):
    ...

def qqq_quantize_weight_mlx_with_loss(
    weight, inverse_hessian, *, group_size=128
):
    ...
```

| Module/API | Supported contract | Outputs and important limits |
| --- | --- | --- |
| `mlx_rtn.py` / `quantize_rtn_weight_mlx` | Nonempty rank-2; bits `2..8`; positive group size or `-1` for one group per row; partial final group supported | `(dequantized_weight, scales, zeros, group_indices)`; scales/zeros FP32, indices int32. Input FP16/BF16/FP32 dtype is preserved in pseudo-weight output. No smoothing. |
| `mlx_gptaq.py` / reference correction | Square FP32 delta covariance and matching upper inverse-Hessian factor; finite alpha, default `0.25` | Strict-upper activation correction via accurate FP32 matmuls. |
| `mlx_gptaq.py` / quantization | FP16/BF16/FP32 rank-2 weight; FP32 matching Hessian/correction; bits `2..8`, group `16,32,64,128` dividing width; bool `sym` | FP32 `(pseudo_weight, scales, zeros)`; dynamic groups, MSE search and activation order disabled, `blocksize=group_size`. |
| `mlx_foem.py` | Same bit/group/weight/factor contracts; finite inputs, positive factor diagonal; `beta` in `[0,1]` | Alpha-zero FOEM only. FP32 `(pseudo_weight, scales, zeros)`; optional fourth per-weight residual tensor for loss accounting. No MSE search or activation-order permutation. |
| `mlx_qqq.py` | Four-bit QQQ; `group_size=-1` or `128`; group 128 must divide width; FP32 matching factor | `(pseudo_weight, scales, zeros, extra_scales)`; `with_loss` adds aggregate `sum(error**2)/2`. Inputs already preordered; not yet a QQQ inference layout. |

MLX RTN restricts integer codes before reconstruction so replay weights stay within the finite range of the output dtype. The helper defaults `value_limit=None` to that dtype's finite maximum. Supply a tighter `value_limit` when an FP32 working copy will be cast to a narrower replay dtype. The RTN processor passes the source replay limit automatically. The Metal helper floors fitted scales at `2**-24` before reconstruction, preserving a representable positive scale for tiny groups. [MLX RTN helper](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/quantization/mlx_rtn.py) · [RTN processor](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/quantization/rtn.py)

QQQ per-channel (`-1`) uses fixed row scales and signed codes `[-7,7]`, returning no extra scale. Group-128 uses dynamic unsigned codes `[0,15]` with zero point 8 and returns original-weight int8 row scales (`max_abs/127`, with zero-row handling). Activation ordering and MSE search are caller responsibilities. See [QQQ](QQQ).

Alpha-zero MLX FOEM applies its `beta` correction at group boundaries as well as inside each group: after the trailing Hessian update, the first column of the next group is pulled toward the original raw-weight column. This matches the Torch block-boundary rule without changing the helper's eligibility or output schema.

The Metal QQQ update uses one SIMD group for each 128-column weight group, with four columns per lane and shuffle-based error broadcasts. A shorter trailing group in the whole-row mode uses a threadgroup update. [QQQ Metal solver](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/quantization/mlx_qqq.py)

#### Bitsandbytes payloads

```python
def quantize_4bit_weight_mlx(weight, *, quant_type="nf4", block_size=64, compress_statistics=False):
    ...

def quantize_int8_weight_mlx(weight):
    ...
```

`mlx_bitsandbytes.py` accepts finite rank-2 FP16/BF16/FP32 weights. Four-bit types are `nf4` and `fp4`; accepted block sizes are `32,64,128,256,512,1024,2048,4096`. Two flattened codes are stored per byte, **first code in the high nibble**; an odd final value pads with the code for zero. This order differs from several integer-affine and GGUF nibble layouts.

Uncompressed output is `(packed_uint8, FP32_block_absmax)`. With `compress_statistics=True`, the second value is a dict containing `absmax` (8-bit nested codes), `nested_absmax`, `offset`, and `nested_code`. Nested scale blocks use 256 values. The implementation includes a special all-subnormal FP32 packing/nested-scale path to avoid Metal flush-to-zero changing checkpoint bytes.

Int8 returns `(int8_row_codes, FP32_row_absmax)` using row normalization to 127 and ties-to-even. These are quantized weight payloads; the function does not itself install a full bitsandbytes module or model export. See [BitsAndBytes](BitsAndBytes).

#### GGUF block-byte packing

```python
def gguf_quantize_weight_mlx(weight, qtype: str):
    ...
```

`mlx_gguf.py` uppercases the qtype and returns a uint8 matrix `[rows, input_width / block_size * bytes_per_block]`. Inputs must be rank-2 FP16/BF16/FP32 with nonzero rows and width divisible by the selected block size. This packs weight bytes, **not** a complete `.gguf` file with model metadata/tokenizer/container headers.

| Accepted qtype(s) | Values per block | Bytes per block |
| --- | ---: | ---: |
| `Q1_0`, `Q1_0_G128` | 128 | 18 |
| `Q2_0` | 64 | 18 |
| `Q4_0` | 32 | 18 |
| `Q4_K`, `Q4_K_S`, `Q4_K_M` | 256 | 144 |
| `Q5_K`, `Q5_K_S`, `Q5_K_M` | 256 | 176 |
| `Q6_K` | 256 | 210 |
| `TQ1_0` | 256 | 54 |
| `TQ2_0` | 256 | 66 |
| `MXFP4` | 32 | 17 |
| `NVFP4` | 64 | 36 |
| `Q8_0` | 32 | 34 |

At this weight-level entry point, `_S`/`_M` K aliases select the same block kernel; they do not independently implement a model-wide mixed-precision policy. `Q1_0` stores mean-absolute FP16 scale and sign bits. `Q2_0` uses ternary values inside a two-bit code layout. `TQ1_0` packs base-3 symbols, while `TQ2_0` stores two-bit ternary symbols. Ternary kernels choose a parallel launch at 65,536 blocks. FP4 scale encoding differs between MXFP4 and NVFP4. Do not substitute one format's bytes for another merely because nominal bits are similar. See [GGUF](GGUF).

<a id="native-paroquant-path"></a>
### Native Paro path

The path is split into rotation, pseudo-quantization, checkpoint packing, and module-scope optimization. These functions are not aliases for the native MLX-LM AWQ algorithm.

The Metal weight rotation and fused activation rotation alternate between two buffers so each Givens stage needs one threadgroup barrier. The optimization preserves stage order and arithmetic. [Weight rotation](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/quantization/mlx_paro_rotation.py) · [Activation rotation](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/nn_modules/qlinear/mlx_paro.py)

```python
def paro_rotate_mlx(
    weight,
    pairs,
    theta,
    *,
    group_size: int = 128,
    channel_scales=None,
    inverse: bool = False,
):
    ...

def paro_quantize_weight_mlx(
    weight,
    scales,
    *,
    bits: int = 4,
    group_size: int = 128,
    sym: bool = True,
    zero_point_float=None,
):
    ...

def paro_pack_weight_mlx(weight, scales, *, group_size: int):
    ...
```

| Module | Contract |
| --- | --- |
| `mlx_paro_rotation.py` | Weight rank >=2, FP16/BF16/FP32; grouped Givens rotations; group `16,32,64,128` dividing input width. Integer `pairs` is `[rotations,input_features]`, each group a complete permutation of local channel indices; `theta` is `[rotations,input_features/2]`. Optional positive finite channel scales multiply before forward rotation and divide after inverse rotation. Output always FP32. |
| `mlx_paro_quant.py` | Rank-2 weight; bits `2..8`; positive even group dividing width, or `-1` for full row. FP32 scales/optional asymmetric zero parameters shaped `[out,groups]` or `[out*groups,1]`. Symmetric mode forbids zero parameters; asymmetric requires them. Scales clamp to `[1e-5,1e5]`; ties-to-even; output preserves input weight dtype. |
| `mlx_paro.py` | Packs **symmetric four-bit exported transformed weights** into Paro's AWQ-compatible qweight/qzeros/scales. Output width divisible by 32. Groups `16,32,64,128` or full input width, even and dividing width. Weight/scales share FP16/BF16/FP32 dtype. Forms the scaled zero offset and affine code expression in FP32 before ties-to-even rounding, matching Torch AWQ even near rounding thresholds or FP16 offset overflow. FP32 scales are still stored as FP16. Finite positive stored scales and codes in `[0,15]` are required. |
| `mlx_paro_optimize.py` | MLX-autodiff module reconstruction with rotation stage, then weight/quantizer fine-tuning, smooth-L1 loss, STE round/clamp, validation-best snapshots and cosine learning-rate decay to 1/20 of base LR. Supports `adamw`, `adam`, `sgd`; snapshot dtypes `fp16`,`bf16`,`fp32`. |

The optimizer has no defaults for its optimization controls. `bias` is a required positional argument but may be `None`:

```python
def optimize_paro_linear_mlx(
    weight,
    bias,
    inputs,
    pairs,
    theta_mask,
    *,
    bits: int,
    group_size: int,
    symmetric: bool,
    train_rows: int,
    val_rows: int,
    batch_size: int,
    rotation_epochs: int,
    finetune_epochs: int,
    rotation_lr: float,
    weight_lr: float,
    quantizer_lr: float,
    optimizer_name: str,
    optimizer_weight_decay: float,
    optimizer_betas,
    optimizer_eps: float,
    optimizer_amsgrad: bool,
    sgd_momentum: float,
    sgd_dampening: float,
    sgd_nesterov: bool,
    best_state_dtype: str,
    scale_clamp_min: float,
    scale_clamp_max: float,
):
    ...
```

The optimizer initializes zero theta and unit channel scales, subsamples evenly when calibration exceeds the requested train+validation rows, and masks selected angles to zero after updates. It returns eight values: pseudo-weight in the original domain, transformed pack weight, quantizer scales, quantizer zeros, theta, runtime reciprocal channel scales, train loss, validation loss. `optimize_paro_linear_mlx_to_torch` copies CPU weights, biases, and calibration rows into MLX and uses DLPack for their MPS counterparts. It returns the result tensors on the weight device in the Torch processor's `ParoOptimizationResult` with `used_identity=False`.

The optimizer's asymmetric grid fit mirrors the Torch reference: include zero in each group's range, round and clamp the zero point to `[0, 2**bits - 1]`, then refit the scale against both sides and clamp it to `[1e-5, 1e5]`. Positive-only and negative-only groups therefore keep a representable zero-inclusive grid instead of clipping under the old minimum/scale fit. This optimizer branch does not change the symmetric-only Paro export restriction. The shared Torch source packer also clones a compatible working weight when inference-mode-loaded storage lacks a version counter, avoiding the slicing failure during packing. See the [MLX optimizer](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/quantization/mlx_paro_optimize.py) and [source packer](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/nn_modules/qlinear/__init__.py).

The packer serializes AWQ lane order `[0,2,4,6,1,3,5,7]` and zero point 8. Rotations and runtime channel scales remain essential metadata; the qweight alone is insufficient. See [Paro](ParoQuant).

### Native EXL3 path

Apple Silicon supports inference from existing EXL3 checkpoints. Building an EXL3 checkpoint through `GPTQModel.quantize()` requires CUDA or HIP. The encoder and Torch bridge in `mlx_exl3_pipeline.py` are reference implementations for direct weight-level tests and benchmarks. Their quantization orientation is `[input_features, output_features]`, and stage matrices generally require FP32. [Quantization device gate](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/models/base.py) · [Standalone EXL3 encoder](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/quantization/mlx_exl3_pipeline.py)

```python
def exl3_quantize_weight_mlx(
    weight,
    hessian,
    input_signs,
    output_signs,
    *,
    sample_count: int,
    bits: int,
    codebook: str = "3inst",
    force_output_scales=None,
    sigma_reg: float = 0.025,
    workspace_bytes: int = 256 << 20,
):
    ...
```

Both weight dimensions must be divisible by 128; Hessian is `[input,input]`; input/output signs are FP32 `[input,1]` and `[1,output]`. Bits are integers `1..8`; pipeline codebooks are exactly `3inst`, `mcg`, `mul1`. The default pipeline codebook **differs** from several low-level helpers' `mcg` default.

The pipeline returns `(reconstructed_weight, proxy_error, packed_trellis, input_scales_fp16, output_scales_fp16, fallback, global_scale, apply_output_scales)`. Reconstruction is FP32. Before casting the stored scales to FP16, the pipeline computes relative error in the original weight coordinates with FP64 accumulation on the host. The calibrated path divides Hessian-weighted reconstruction error by Hessian-weighted reference energy. Fallback divides unweighted squared error by squared weight norm. Negative or non-finite energies, or a nonzero source weight with zero measured reference energy, raise `ValueError`. [MLX pipeline](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/quantization/mlx_exl3_pipeline.py)

#### Stage-by-stage implementation

| Source module | Key API and defaults | Algorithm/contract |
| --- | --- | --- |
| `mlx_exl3_pipeline.py` | `exl3_quantize_weight_mlx`, `exl3_quantize_weight_mlx_to_torch`, `exl3_mlx_quantization_available` | Orchestrates all stages. The Torch bridge generates deterministic signs with CPU Torch generators seeded `seed` and `seed+1`. It uses DLPack for MPS inputs and outputs. Torch results include `suh`, `svh`, `trellis`, and codebook markers for `mcg`/`mul1`. |
| `mlx_exl3_hessian.py` | `exl3_finalize_hessian_mlx(..., sample_count, sigma_reg=0.025, input_scales=None, block_size=16)` | Normalizes the capture by sample count and applies the signed order-128 Hadamard transform. The calibrated projection pipeline supplies input scales, so both Hessian axes are weighted by the unit-RMS signed scales in host FP64. Damping for the transform uses the mean of that scaled diagonal. The function returns the fallback flag, transformed Hessian, LDLQ factor, and regularized diagonal. Fallback applies for a zero sample count or mean captured or scaled diagonal below `1e-20`. |
| `mlx_exl3_block_ldl.py` | `exl3_block_ldl_mlx(hessian, *, block_size=16)` | CPU-stream Cholesky and diagonal-block triangular inverses, followed by fused Metal block-column normalization. Writes exact identity diagonal blocks. Finalization removes the scalar diagonal before LDLQ. Non-positive-definite input raises `ValueError`. |
| `mlx_exl3_rms.py` | `exl3_block_rms_mlx(matrix, *, axis)` | FP32 RMS with parallel 32-value block reductions. Axis 0 gives `[1,columns]` and axis 1 gives `[rows,1]`. Non-finite inputs propagate into the result and raise `ValueError`. |
| `mlx_exl3_regularize.py` | `exl3_output_regularize_mlx`, `exl3_input_regularize_mlx`, `exl3_regularize_transforms_mlx(..., force_output_scales=None, hessian_diagonal=None, fallback=False)` | For calibrated input, sums the largest `max(1, input_width // 50)` Hessian diagonal entries and divides by total diagonal energy. With `force_output_scales=None`, a share below `0.15` enables output scaling. Live output channels use a minimum normalized RMS of `0.1` when scaling is enabled. Regularization uses the force setting for a missing or near-empty capture. If the reference output RMS is at most `1e-30` and a force setting is supplied, the function enables output scales. |
| `mlx_exl3_hadamard.py` | `exl3_hadamard_128_mlx(matrix, *, axis)` | Normalized orthonormal/self-inverse order-128 transform along row/column blocks; finite FP32 rank-2 input; transformed dimension divisible by 128. |
| `mlx_exl3_gss.py` | `exl3_sample_global_scale_tiles_mlx(..., width=3)`, `exl3_global_scale_search_mlx(..., bits, codebook="mcg", width=3, workspace_bytes=256<<20)` | Wrapped-diagonal tile sampling; golden-section search on `[0.1,1.9]` until interval <= `0.01`, returning selected scale and mean of final two FP32 errors. |
| `mlx_exl3_tiles.py` | `exl3_to_tensor_core_tiles_mlx`, `exl3_from_tensor_core_tiles_mlx` | Exact 16x16 tensor-core lane permutation; matrix to `[input/16,output/16,256]` and back; both matrix dimensions divisible by 16. |
| `mlx_exl3.py` | `exl3_quantize_tiles_mlx(..., bits, codebook="mcg", workspace_bytes=256<<20)` | Two-pass tail-biting Viterbi search on 256-value tiles; input FP32 is cast to FP16 for specified search arithmetic. Returns FP32 decoded values and int16 state bit patterns. |
| `mlx_exl3.py` | `exl3_decode_states_mlx(..., codebook="mcg")`, `exl3_pack_trellis_mlx(..., bits)` | Decode int16-as-uint16 codebook states; pack only low `bits` bits into checkpoint trellis, shape `[input/16,output/16,16*bits]` int16. Adjacent physical uint16 words are swapped to match EXL3's bitstream ABI. |
| `mlx_exl3_ldlq.py` | `exl3_ldlq_quantize_mlx(..., bits, codebook="mcg", buffer_rows=128, workspace_bytes=256<<20)` | Descending buffered 16-row LDLQ error feedback with explicit FP32 product accumulation. Both dimensions must be divisible by `buffer_rows`, a positive multiple of 16; output width must also be divisible by 128. Pending compensation shrinks to unquantized prefix. |
| `mlx_exl3_fallback.py` | `exl3_fallback_quantize_mlx(..., bits, codebook="mcg", workspace_bytes=256<<20)` | Quantizes regularized weight without Hessian compensation. Input width divisible by 16 and output width by 128. Returns reconstructed matrix and unpacked tile states. |

Viterbi workspace is bounded independently of tile count: `edges = 1 << (16 - bits)`, with backtrace bytes per active slot `edges * (256*2 + (0 if bits>=4 else 2*2))`. Requested workspace must hold at least one slot. Active groups are capped by tile count, 256, and the budget. The budget bounds this search scratch, not total model weights, Hessians, output tensors, or all pipeline temporaries.

EXL3 regularization schedules the 32-value blocks in parallel along either axis and combines partial sums in their original order. The Metal helper checks the reduced scales for non-finite results, which avoids a full-matrix finite scan. The project benchmark reports about 0.90 ms per axis for a 5120 × 12288 FP32 projection on an M5 Ultra with MLX 0.32.5. [RMS kernels](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/quantization/mlx_exl3_rms.py) · [Benchmark and scope](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/docs/mlx-runtime.md#exl3-regularization-reductions)

The order-128 Walsh–Hadamard kernels use register shuffles for the first five butterfly strides and threadgroup memory for the last two. The standalone Hadamard helper checks one non-finite-input flag per 128-value vector. On an M5 Ultra with MLX 0.32.5, the project reports bit-identical results and speedups of 1.75–2.21× for the Hadamard transform and 2.06–2.84× for the Hessian transform across the tested axes. [Hadamard kernel](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/quantization/mlx_exl3_hadamard.py) · [EXL3 benchmarks](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/docs/mlx-runtime.md#exl3-order-128-butterflies)

Regularization precedes global scaling; the selected scale multiplies regularized weights and divides input scales. Quantization uses either LDLQ or fallback, reconstructs with inverse Hadamards/channel scales, and finalizes the packed trellis. The low-level stage outputs are useful for independent oracle checks; treating unpacked int16 search states as a production inference cache would violate the packed-storage contract. See [EXL3](EXL3).

### Checkpoint conversion and target-model sanitization

`gptqmodel.utils.mlx.convert_gptq_to_mlx_weights()` has been removed, so importing it raises `ImportError`. Use `GPTQModel.load(source, backend=BACKEND.MLX)` to run a supported quantized checkpoint on Apple Silicon. The loader converts the checkpoint internally. GPT-QModel has no public API for converting an existing quantized checkpoint into a standalone stock MLX-LM artifact. To quantize a source model directly and save an MLX-LM artifact, use the [native MLX quantization workflow](#quantize-a-model-directly-in-mlx). See [checkpoint interoperability](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/docs/checkpoint-interop.md).

Before strict `load_weights`, both packed transfer and generic requantization call the target model's `sanitize(weights)` when available and use its returned dictionary. This applies MLX-LM's model-specific tied-head handling: Gemma-3 text can remove an absent tied `lm_head`, and Llama/Qwen2 can discard redundant head keys. Models without a sanitizer keep the original mapping. See [conversion source](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/utils/mlx.py).

### Packed layouts and exact transcoding

`gptqmodel/utils/mlx_packing.py` uses NumPy to move discrete codes into the target ABI. The key public-style helper signatures are:

```python
def repack_gptq(qweight, qzeros, scales, in_features, out_features, bits, planar=None):
    ...

def repack_awq(qweight, qzeros, scales, in_features, out_features, bits=4, planar=False):
    ...

def repack_gptq_bitblas(qweight, qzeros, scales, in_features, out_features, bits, sym):
    ...

def repack_awq_bitblas(qweight, qzeros, scales, in_features, out_features, bits=4):
    ...
```

| Source representation | Target mapping / caveat |
| --- | --- |
| `gptq_v2` continuous/planar | Unpack input-axis codes and output-axis raw zeros; transpose scales to `[out,groups]`; additive bias `-zero*scale`; target uint32 row streams. Planar default is enabled for bits `5,6,7`; caller may explicitly select source layout. |
| Native affine rows | Bits `2,4,8` fit integer codes per uint32; `3,5,6` cross uint32 boundaries in a continuous little-endian bitstream. |
| Seven-bit source | No native affine 7-bit target; preserves code values in packed 8-bit target words. Storage grows; it is not a lossy change of levels. |
| Large/full-row affine groups | Metadata repeats scales/biases into supported subgroups of at most 128 without changing codes. |
| Group 16 | Keeps one packed weight stream, separate even/odd 16-value scale/bias arrays; fallback executes two masked group-32 quantized products. |
| AWQ GEMM | Decodes output-axis continuous streams; four-bit AWQ reverses its lane permutation before row packing. Non-planar only. |
| GPTQ BitBLAS | Portable byte-packed rows only, bits `2,4,8`; signed symmetric codes flip the sign bit for unsigned-affine mapping. Transformed private BitBLAS state is not assumed portable. |
| AWQ BitBLAS | Continuous little-endian byte streams, `2..8` bits; seven-bit target promoted to eight; source scales cast to FP16. |
| AWQ GEMV | Output-major INT4 plus padded output-major scale/zero rows; extracts only actual groups. |
| AWQ GEMV_FAST / LLM_AWQ | Undoes four-output interleave and the 32-input permutation; already-scaled zero offsets become additive biases. |
| Paro | AWQ codes plus learned rotations/channel scales; cannot discard runtime transforms. |
| QQQ whole-row | Signed nibbles XOR sign bit, affine scale 16/bias -128; group-128 source uses packed 8-bit inference values after group-to-channel scaling. |
| BNB four-bit | Keeps compressed nibbles + NF4/FP4 codebook and decoded scale metadata; nested **scale statistics** may be decoded, not full dense weights. |
| BNB int8 | If width divides 128/64/32, exact unsigned affine mapping with row scale `absmax/127`, bias `-128*scale`; otherwise packed signed-int8 Metal path. |
| EXL3 | Transfers packed trellises and Hadamard scales. The runtime decodes cyclic 16-bit states for `3inst`, `mcg`, and `mul1`, and zero-prefixed tile states for `q4nx` and `r4nx`. |

Ordinary GPTQ/AWQ holders supply FP16 scales to their conversion packer; affine biases are computed in FP32. Unquantized Torch model parameters and many biases are also transferred as FP16. “Exact packed transfer” means preserving the discrete source checkpoint semantics, not a promise to preserve an arbitrary original BF16 dense model dtype end-to-end.

**Current grouped-QQQ storage limitation:** when the effective source group differs from the input width, `QQQMlxQuantLinear.pack_source` reconstructs the group's scaled integer values and stores the complete layer as packed 8-bit affine weights. This preserves the intended QQQ integer inference values, but expands the four-bit source into a retained eight-bit representation. Under the explicit INT4-to-INT8 prohibition in `AGENTS.md`, this route must not be described as passing the persistent-storage acceptance gate. The whole-row decision is `module.group_size == module.in_features`, which selects a distinct four-bit mapping; a group-128 layer with input width 128 therefore also takes that branch. The expanded grouped path is documented here as an implementation limitation, not endorsed as a compliant optimization.


#### GGUF-specific mapping

`utils/mlx_gguf_packing.py` separates affine and native FP4 modes:

```python
def repack_gguf_affine(qweight: np.ndarray, qtype: str, in_features: int):
    ...

def repack_gguf_float4(qweight: np.ndarray, qtype: str, in_features: int):
    ...
```

Both return `(weight, scales, biases, quantization_params)`. GGUF affine transfer rejects padded/malformed blocks. Accepted source qtype names are case-sensitive here: `Q1_0`, `Q1_0_g128`, `Q2_0`, `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `TQ1_0`, `TQ2_0`, `MXFP4`, and `NVFP4`. Unlike the **quantization** entry point, the transfer helper does not uppercase arbitrary strings or accept `_S`/`_M` aliases directly.

| GGUF type | Target bits/group/mode |
| --- | --- |
| Q1_0 / Q1_0_g128 | 2-bit, group 128, affine; codes 0/1 with scale `2*d`, bias `-d` |
| Q2_0 | 2-bit, group 64, affine |
| Q4_0 | 4-bit, group 32, affine |
| Q8_0 | 8-bit, group 32, affine; signed byte plus 128 |
| Q4_K / Q5_K | 4-/5-bit, group 32, affine; per-subgroup scale and minimum |
| Q6_K | 6-bit packed rows, **16-value** source scales; custom even/odd runtime despite group-32 config compatibility |
| TQ1_0 / TQ2_0 | 2-bit, group 128, affine; repeats block scale for the two subgroups |
| MXFP4 | 4-bit, group 32, `mode="mxfp4"`; uint8 encoded scales, no additive bias |
| NVFP4 | 4-bit, group 16, `mode="nvfp4"`; uint8 encoded scales, no additive bias |

Use `repack_gguf_float4` for MXFP4/NVFP4; their appearance in the common supported-type set does not make them affine. The float4 helper reorders low/high half-block nibbles into native input order and retains each format's scale bytes.

#### Native MACaQ and NF12 inference

Native MACaQ (`FORMAT.MXFP4_MACAQ`, or `FORMAT.MXFP4` with `method="macaq"`) and NF12 checkpoints load through `BACKEND.MLX` on compatible Apple Silicon/MLX-LM models. These are packed transfers, not generic dequantize/requantize conversions or Torch MPS execution. Checkpoint holders declare FP16/BF16, no adapters, no training, and no automatic padding.

- **MACaQ:** `MacaqMlxQuantLinear` preserves E2M1 codes, E8M0 scale bytes, enabled `pre_scale`/`BH` state, and `activation_precision`. With `rotation="none"`, `pre_mode="none"`, and `activation_precision="w4a16"`, the MLX loader transfers the layer directly into stock `mlx.nn.QuantizedLinear(mode="mxfp4", group_size=32, bits=4)` without requantization. Other MACaQ layers use `MlxMACaQLinear`, which skips absent transforms. W4A4 uses `mx.qqmm` through 16 flattened rows. Larger calls quantize/dequantize activations explicitly before `mx.quantized_matmul`. W4A16 uses packed-weight matmul directly. K must divide into both 32-value scale blocks and `had_block`, and output width is unrestricted.
- **NF12:** `NF12MlxQuantLinear` preserves `nf12_packed`, `nf12_escapes`, and `nf12_exp_base`. `MlxNF12Linear` compiles the Metal kernels at runtime through `mx.fast.metal_kernel` without Xcode. Input width K must be divisible by 64 and output width N by 16. Empty escape tables receive an inert zero row for Metal buffer allocation.

NF12 selects Metal TensorOps for eligible FP16 and BF16 prefill on macOS 27 or later with an Apple10-family GPU. The route covers selected shapes with 16–128 flattened rows and input widths of 2048–16384, and also narrow router projections with fewer than 512 outputs, 17–128 rows, and 2048–8192 inputs. TensorOps decodes BF16 weight tiles as needed and adds bias after FP32 accumulation. On M5 Ultra, selected shapes use wider 32- or 64-output tiles and adjust the SIMD group count and split-K to the projection shape. Linear weights retain the canonical 16 × 64 packed layout. FP32 routers in the narrow shape range use register SIMD matrix multiply to preserve FP32 activations, including on systems without TensorOps.

Other calls use SIMD dot products for 1–4 rows, register SIMD matrix multiply for 5–16 rows, and temporary decoded output slices with MLX `addmm` above 16 rows. The fallback targets about 64 MiB per decoded slice and uses BF16 operands when the activations and bias are both BF16, and FP32 otherwise. See the [NF12 dispatch source](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/nn_modules/qlinear/mlx_nf12.py) for the exact shape gates.

Both executable modules preserve leading dimensions and return the input activation dtype. Neither caches expanded weights. Valid 16-column NF12 output tails are covered without requiring output widths divisible by 32 or 64. NF12's lossless BF16 storage does not mean FP16 and BF16 outputs share identical accumulation/rounding behavior. Missing compatible packed state raises rather than silently changing the quantizer. See [MACaQ](MACaQ), [NF12](NF12), and the [runtime source](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/utils/mlx.py).

For the generic GPTQ/AWQ requantization fallback, `_mlx_quant_predicate` now carries per-module `dynamic` exclusions and bits/group overrides into MLX-LM. Group sizes `-1` and `16` map to 64 on that fallback only; exact packed transfer retains each source layer's native bits/group contract. This predicate is not a promise that arbitrary serialized dynamic payloads pass the earlier conversion validation.

Use `MlxNF12Embedding.from_weight(weight, tied=...)` with a canonical `gptqmodel_nfx.nf12.NF12Weight`. Pass `tied=True` when `embedding.as_linear(x)` also serves the output head. This keeps one canonical packed table for lookup and NF12 linear dispatch. On M5 Ultra, `tied=False` repacks the input table on the CPU at load time into row-major blocks of 64 columns. This layout is for runtime lookup, and `as_linear(x)` raises `ValueError` on it. Other Metal devices keep the canonical layout. The model loader installs NF12 linears, while callers wire the packed embedding and any tied projection explicitly.

Both layouts return BF16 rows with shape `ids.shape + (embedding_dim,)` and positive-zero rows for invalid IDs. Embedding width must be divisible by 64 and vocabulary size by 16. The canonical gather tiles along the width at 1024 or more IDs and widths of at least 4096. The row-major gather tiles at 512 or more IDs for widths above 2048, and at 2048 or more IDs at widths of 2048 or less. [Embedding implementation](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/nn_modules/qlinear/mlx_nf12.py#L710-L782)

#### Standalone NF28 and NF57 projections

Use `MlxNF28Linear.from_torch(weight)` for FP32 weights or `MlxNF57Linear.from_torch(weight)` for FP64 weights from `gptqmodel_nfx.mlx`. NF28 uses an FP32 Metal GEMV for single-row input and can use a three-term split GEMM for multi-row input when MLX uses TF32. NF57 decodes the FP64 weight bits on Metal and defaults to native FP64 matmul on the CPU. Pass `backend="gpu"` to the NF57 layer call to opt into approximate Metal arithmetic. [NF28 and NF57](NF28-and-NF57#inference-arithmetic-and-storage)

#### Native FITQ inference

Load a [FITQ checkpoint](FITQ) with `GPTQModel.load(checkpoint, backend="mlx")` on Apple Silicon with Metal, the `mlx` extra, and a compatible MLX-LM model architecture. The FITQ shaders are tuned for Apple M5 Ultra and M6 and compile through `mx.fast.metal_kernel` without Xcode.

`FITQMlxQuantLinear` transfers the packed 16 × 16 streams, FP16 row scales, and signs to `MlxFITQLinear`. For 1–8 flattened input rows, the Metal GEMV decodes tiles while accumulating. At 9 rows or more, a tile-decode dispatch creates a temporary workspace for MLX matmul. Both paths apply the output scale, inverse rotation, and bias before casting back to the input dtype. Use the GPT-QModel loader to construct the custom MLX modules. See the [FITQ Metal implementation](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/nn_modules/qlinear/mlx_fitq.py).

MLX automatically targets 160 threadgroups for GEMV on M5 Ultra and 64 on M6. The actual split count depends on the projection dimensions. See the [FITQ benchmarks](FITQ#inference-backends).

#### LLVQ and Tetra Metal kernels

The LLVQ and Tetra holders preserve each six-byte packed word and its scale, gain, and rotation metadata. `MlxLLVQLinear` and `MlxTetraLinear` use fused packed GEMV with FP32 accumulation for 1–8 flattened activation rows, or up to 16 when the output width is at least twice the input width. Above that row limit, each layer decodes temporary FP32 weights for MLX matmul. It decodes in one pass when the layer has at most 75,497,472 weight values (288 MiB in FP32) and uses tiles of up to 2048 output rows for larger weights. Both holders accept FP16, BF16, or FP32 inputs and return the input dtype. [LLVQ kernel](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/nn_modules/qlinear/mlx_llvq.py) · [Tetra kernel](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/nn_modules/qlinear/mlx_tetra.py)

At this source revision, the holders are registered for explicit MLX selection and can be selected automatically on MPS when the model architecture is compatible. The public `GPTQModel.load()` conversion path still raises `ValueError` for both formats before packed transfer. To load checkpoints at this revision, select `BACKEND.LLVQ_TORCH` on CPU, NVIDIA CUDA, or AMD ROCm, or `BACKEND.TETRA_TORCH` on a supported device. [MLX selection](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/models/loader.py) · [Checkpoint format gate](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/utils/mlx.py)

The shared signed Walsh–Hadamard rotation used by LLVQ, Tetra, SealKV, and TurboQuant uses SIMD register shuffles for the first five stages and one threadgroup barrier per wider stage. Rotation blocks wider than 4096 use the MLX array implementation. [Metal rotation](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/quantization/mlx_llvq.py)

#### CPTC Metal kernels

The internal MLX converter transfers the packed trellis, codebook, coefficients, and any scale tensor or anchor for the selected [CPTC layout](CPTC#encoding-and-checkpoint-layout). For direct-packed weights, `MlxCPTCLinear` uses fused packed GEMV with FP32 accumulation for 1–8 flattened activation rows, or up to 16 when the output width is at least twice the input width. Above that row limit, it decodes temporary FP32 weights for MLX matmul in one pass for up to 75,497,472 weight values (288 MiB in FP32), or in tiles of up to 2048 output rows for larger weights.

For YAQA, the converter also transfers the input and output sign vectors. Each forward applies a signed, normalized Hadamard transform to the input, decodes the packed tiles into a temporary FP32 weight matrix in the rotated basis, and performs the MLX matmul. It then applies the inverse signed output transform and adds bias. The transform uses the same supported Hadamard widths as Torch, including 3072. Both CPTC layouts return the FP16, BF16, or FP32 input dtype. [CPTC holder](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/nn_modules/qlinear/mlx.py) · [Metal runtime](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/nn_modules/qlinear/mlx_cptc.py)

The public `GPTQModel.load(..., backend="mlx")` converter raises `ValueError` for `FORMAT.CPTC` before packed transfer. To load either CPTC layout, select [`BACKEND.CPTC`](CPTC#backend-selection) on CPU, NVIDIA CUDA, or AMD ROCm. [Public conversion check](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/utils/mlx.py#L917-L930)

#### NVFP4, SINQ, and TWLA Metal kernels

The kernel registry can select these three holders explicitly or through `BACKEND.AUTO` on eligible MPS models. At this source revision, the public `GPTQModel.load()` converter raises `ValueError` for `nvfp4`, `sinq`, and `twla` before it reaches packed transfer. Load these checkpoints with the explicit Torch backend below on CPU, NVIDIA CUDA, or AMD ROCm. [MLX selection](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/models/loader.py#L590-L637) · [Checkpoint format gate](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/utils/mlx.py#L917-L930)

| Format | Internal MLX runtime | Backend for loading checkpoints |
| --- | --- | --- |
| Weight-only NVFP4 | `MlxNVFP4Linear` views packed E2M1 bytes as `uint32` words, multiplies the activation by `weight_scale_2`, and passes the E4M3 block scales to `mx.quantized_matmul(..., mode="nvfp4")`. The custom Metal fallback uses packed GEMV for 1–8 flattened activation rows. For larger calls it decodes a temporary FP32 weight matrix in one pass for up to 75,497,472 weight values (288 MiB in FP32), or in tiles of up to 2048 output rows above that limit, then uses MLX matmul. [Kernel](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/nn_modules/qlinear/mlx_nvfp4.py) | [`BACKEND.NVFP4_TORCH`](FP8-and-NVFP4#nvfp4-weight-only-inference) |
| SINQ | `MlxSINQLinear` applies the one-dimensional `sinq_scale` to the input before an MLX affine quantized matmul. The repacker requires a uniform codebook, input and output widths divisible by 32, contiguous group assignments, and compatible affine group geometry. [Holder](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/nn_modules/qlinear/mlx.py) · [Kernel](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/nn_modules/qlinear/mlx_sinq.py) | [`BACKEND.GPTQ_TORCH`](SINQ#checkpoint-layout-and-compatibility) |
| TWLA | `MlxTWLALinear` applies the saved Kronecker rotation when enabled and quantizes activations when `act_bits < 16`. Fused Metal GEMV reads the packed ternary weights, scales, and shifts through 48 flattened activation rows with `group_size=-1`, or through 16 with a positive group size. Larger calls decode one weight group at a time for MLX matmul. Both paths accumulate in FP32 and return the input dtype. [Dispatch](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/nn_modules/qlinear/mlx_twla.py) | [`BACKEND.TWLA_TORCH`](TWLA#checkpoint-and-inference) |

The SINQ holder lists `group_size=8` because it uses the SINQ group-size list. The MLX affine geometry check rejects that size. SINQ source validation also rejects 2D scales and NF3/NF4 codebook layouts. [SINQ holder and affine validation](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/nn_modules/qlinear/mlx.py)

#### VPTQ and Tenstorrent block-float Metal kernels

The internal packed converter can transfer VPTQ codebooks and indices, as well as Tenstorrent block-float linears, embeddings, and tied output heads. For a VPTQ checkpoint, use the [VPTQ Torch or CUDA backend](VPTQ#inference-backends). The public MLX converter's format allowlist excludes VPTQ. For a native `tt-blockfloat` checkpoint, use the [dedicated CPU loader](Tenstorrent#storage-and-portable-loading), which runs before MLX conversion. [Packed converter](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/utils/mlx.py)

#### SealKV encoder quality on Qwen models

Qubitium contributed **QK-Balanced Rate** and the **two-direction fit** (Value-Contrast Rate-2). The table reports median reductions in attention-output normalized mean squared error (NMSE) against **stock K2V2** on the same fixed activations. These measurements cover individual attention layers. End-to-end generation quality remains unmeasured.

| Checkpoint | Encoder and layer | KV context | Output error reduction vs stock K2V2 |
|---|---|---|---|
| Qwen3-0.6B | QK-Balanced Rate-2, layer 0 | 32K / 64K / 128K | 85.8% / 81.0% / 88.4%. All eight KV heads improved at each length. |
| Qwen3.6-35B-A3B | Two-direction fit, layers 3 and 7 | 768 / 32K / 64K / 128K | 13.1% / 14.3% / 18.1% / 14.3%. Output error fell in 31/40 short and 12/12 long comparisons. |
| Qwen4-35B-A3B | QK-Balanced Rate-2 probe, layers 3 and 7 | 768 | 8.9% at layer 3 and 6.4% at layer 7. At each layer, 7/12 document/head pairs improved. |
| Qwen4-35B-A3B | Two-direction fit, layers 3 and 7 | 768 | 22.8% at layer 3 and 20.7% at layer 7. At each layer, 10/12 document/head pairs improved. |
| Qwen4-35B-A3B | Two-direction fit, layers 3 and 7, documentation stream | 32K / 64K / 128K | Layer 3 improved 20.0% / 10.7% / 13.7%. Layer 7 improved 18.7% / 15.7% / 8.6%. |
| Qwen4-35B-A3B | Two-direction fit, layers 3 and 7, source-code stream | 32K | 18.5% at layer 3 and 9.7% at layer 7. |

The 768-token Qwen4 comparisons use the same six documents. The worst layer-7 pair had 37.1% higher output error with balancing and 22.7% higher error with the fit. Qwen4 balancing used a research transform for 256-wide heads.

Use `SealKVConfig.dynamic` to reproduce the Qwen3 layer selections. The named presets enable their feature across eligible modules. [Configuration and module patterns](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/docs/sealkv-k2v2-research.md#shared-tables-in-the-runtime) · [Checkpoint validation](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/docs/sealkv-k2v2-research.md#validating-module-selection-on-checkpoints) · [Paired Qwen4 results](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/research/sealkv_policy_q4.csv)

#### Qwen4 two-direction fit at long context

The BF16 Qwen4-35B-A3B checkpoint (`849378c`) processed continuous documentation and source-code streams through its first eight layers in 2,048-token chunks. Layers 3 and 7 are the two full-attention layers in that prefix. The forward retained recurrent state and indexed attention history. MLX handled the expert and attention matrix operations. Each stream's contexts are nested prefixes of that stream.

For each checkpoint prefix, the replay scored the final 32 queries in both KV heads of each layer. Stock K2V2, shared rate-2, and the two-direction fit used the same captured activations and indexed token-selection mask. The table reports the median paired reduction in attention-output NMSE versus stock K2V2.

| Stream | KV context | Layer 3 reduction | Layer 7 reduction | Head/layer pairs improved |
|---|---:|---:|---:|---:|
| Documentation | 4K | 11.9% | 16.3% | 4/4 |
| Documentation | 8K | 5.0% | 11.4% | 4/4 |
| Documentation | 16K | 18.1% | 10.7% | 4/4 |
| Documentation | 32K | 20.0% | 18.7% | 4/4 |
| Documentation | 64K | 10.7% | 15.7% | 4/4 |
| Documentation | 128K | 13.7% | 8.6% | 4/4 |
| Source code | 8K | 17.1% | 28.8% | 4/4 |
| Source code | 16K | 18.9% | 18.6% | 4/4 |
| Source code | 32K | 18.5% | 9.7% | 4/4 |

All 36 head/layer/context pairs improved across the two streams. These measurements cover two full-attention layers on fixed activations. Full-model generation quality remains unmeasured.

[Documentation stream CSV](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/research/sealkv_qwen4_long_docs.csv) · [Source-code stream CSV](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/research/sealkv_qwen4_long_code.csv)

#### Qwen4 value-scale presets

Both presets improved all 60 head/layer/context comparisons against the key-only two-direction fit and against stock K2V2. The MLX replay used fixed Qwen4-35B-A3B activations in layers 3 and 7, with documentation and code through 128K and prose through 32K.

| `value_scales` preset | Lower median output NMSE vs stock K2V2 | Lower median output NMSE vs key-only fit |
|---|---:|---:|
| `"per-token"` | 23.3% | 9.0% |
| `"four-token"` | 23.2% | 9.2% |

Select either preset with `SealKVConfig.value_contrast_rate2(value_scales=...)`. Both store one BF16 value scale per token in the existing K2V2 layout. [Configuration, method, and timing](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/docs/sealkv-k2v2-research.md#value-scale-presets) · [Raw results](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/research/sealkv_qwen4_value_scales.csv)

#### Qwen4 encoder comparison across five rates

The comparison covers **K2V2, K3V2, K3V3, K4V3, and K4V4** on the BF16 Qwen4-35B-A3B checkpoint (`849378c`). Each fit uses the same number of packed-cache bytes as stock at that rate. Stock uses `cptc`. The fitted encoders share `cptc-rate2` at K2V2, `cptc-rate3` at K3V2 and K3V3, and `cptc` at K4V3 and K4V4. The paired data also includes the codebook alone and the stronger key-only fit.

Each cell reports the median paired reduction in attention-output NMSE and the number of head comparisons that improved. The long-context sweep covers 60 pairs per rate in layers 3 and 7, using documentation and code through 128K and prose through 32K. A second sweep covers 40 pairs per rate from all ten indexed-attention layers (3, 7, …, 39) at 4K and 8K on one documentation stream. Both sweeps use fixed activations and the checkpoint’s indexed mask. The higher-rate fits are experimental replay encoders. The shipped value-scale presets support K2V2.

The 128K table gives absolute NMSE alongside relative improvements so rates with different starting errors can be compared directly. Cache size is for one layer with batch size one and two KV heads. It includes the packed records, BF16 scales, block means, and protected sink and tail, with rotation and codebook tables excluded. The benchmark measures attention-layer replay. End-to-end generation accuracy and higher-rate kernel throughput remain unmeasured.

##### Through 128K on three streams

| Rate | Key-only fit vs stock | Per-token vs stock | Four-token vs stock | Per-token vs key-only | Four-token vs key-only |
|---|---:|---:|---:|---:|---:|
| K2V2 | 15.1% (59/60) | 23.3% (60/60) | 23.2% (60/60) | 9.0% (60/60) | 9.2% (60/60) |
| K3V2 | 5.8% (51/60) | 9.5% (53/60) | 10.7% (58/60) | 4.4% (60/60) | 6.7% (60/60) |
| K3V3 | 23.7% (60/60) | 27.1% (60/60) | 27.4% (60/60) | 5.7% (58/60) | 5.5% (60/60) |
| K4V3 | 3.7% (60/60) | 9.3% (60/60) | 10.2% (60/60) | 5.5% (60/60) | 6.2% (60/60) |
| K4V4 | 8.8% (60/60) | 10.3% (60/60) | 11.0% (60/60) | 2.3% (42/60) | 2.5% (49/60) |

##### At 128K

| Rate | Cache per layer | Stock NMSE × 1,000 | Four-token NMSE × 1,000 | Per-token vs stock | Four-token vs stock | Four-token vs key-only |
|---|---:|---:|---:|---:|---:|---:|
| K2V2 | 37.7 MiB | 8.29 | 6.39 | 19.8% (8/8) | 21.5% (8/8) | 9.6% (8/8) |
| K3V2 | 45.7 MiB | 4.75 | 4.02 | 9.5% (8/8) | 11.7% (8/8) | 6.2% (8/8) |
| K3V3 | 53.7 MiB | 2.05 | 1.47 | 28.8% (8/8) | 28.2% (8/8) | 4.0% (8/8) |
| K4V3 | 61.6 MiB | 1.12 | 1.01 | 6.9% (8/8) | 7.4% (8/8) | 4.2% (8/8) |
| K4V4 | 69.6 MiB | 0.39 | 0.34 | 8.2% (8/8) | 8.3% (8/8) | 0.6% (5/8) |

##### All ten indexed-attention layers at 4K and 8K

| Rate | Key-only fit vs stock | Per-token vs stock | Four-token vs stock | Per-token vs key-only | Four-token vs key-only |
|---|---:|---:|---:|---:|---:|
| K2V2 | 13.1% (38/40) | 17.3% (39/40) | 17.0% (39/40) | 4.5% (37/40) | 5.4% (39/40) |
| K3V2 | 6.9% (39/40) | 9.1% (40/40) | 10.7% (40/40) | 3.2% (38/40) | 4.0% (38/40) |
| K3V3 | 23.3% (40/40) | 25.8% (40/40) | 26.3% (40/40) | 2.9% (31/40) | 3.2% (34/40) |
| K4V3 | 3.3% (40/40) | 6.9% (40/40) | 7.7% (40/40) | 3.6% (37/40) | 3.9% (39/40) |
| K4V4 | 7.4% (39/40) | 8.4% (38/40) | 9.1% (39/40) | 0.3% (22/40) | 0.6% (27/40) |

##### Four-token fit vs stock by layer at 4K and 8K

| Layer | K2V2 | K3V2 | K3V3 | K4V3 | K4V4 |
|---:|---:|---:|---:|---:|---:|
| 3 | 16.2% (4/4) | 16.1% (4/4) | 34.3% (4/4) | 11.6% (4/4) | 12.5% (4/4) |
| 7 | 21.3% (4/4) | 9.3% (4/4) | 26.5% (4/4) | 9.8% (4/4) | 9.7% (4/4) |
| 11 | 29.1% (4/4) | 7.7% (4/4) | 20.7% (4/4) | 10.3% (4/4) | 12.2% (4/4) |
| 15 | 17.7% (4/4) | 7.9% (4/4) | 19.1% (4/4) | 5.0% (4/4) | 4.3% (4/4) |
| 19 | 20.0% (4/4) | 8.3% (4/4) | 26.3% (4/4) | 6.6% (4/4) | 6.3% (4/4) |
| 23 | 16.2% (4/4) | 11.6% (4/4) | 27.1% (4/4) | 8.9% (4/4) | 6.6% (4/4) |
| 27 | 23.9% (4/4) | 12.2% (4/4) | 31.9% (4/4) | 6.9% (4/4) | 7.1% (3/4) |
| 31 | 16.0% (3/4) | 11.9% (4/4) | 22.4% (4/4) | 6.8% (4/4) | 6.3% (4/4) |
| 35 | 10.5% (4/4) | 5.4% (4/4) | 18.8% (4/4) | 4.6% (4/4) | 5.6% (4/4) |
| 39 | 16.1% (4/4) | 13.6% (4/4) | 32.4% (4/4) | 7.7% (4/4) | 11.5% (4/4) |

[Protocol and matched CSV](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/docs/sealkv-k2v2-research.md#qwen4-encoder-comparison-across-five-rates)

#### SealKV packed attention on Metal

Eligible Qwen3 single-token decode uses a 96-token matrix tile for BF16 spans with at least 32,384 packed tokens and four query heads per KV head. The matrix tile stages values in BF16 and accumulates in FP32. All other eligible spans use a 48-token scalar tile with FP32 value scratch, which prevents intermediate overflow during value rotation when the final output fits in FP16. The kernel sizes value scratch for the selected tile and interleaves score reductions across query heads. The K2V2 matrix path stores scores only for the active query heads. The cache publishes the appended token only after MLX evaluates the attention output successfully. [Packed attention eligibility](TurboQuant#apple-silicon-mlx-generation) · [Metal implementation](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/utils/sealkv_mlx_attention.py)

The ordinary SealKV `update_and_fetch()` path evaluates the returned keys and values before publishing the new chunks or advancing the offset. If MLX evaluation raises, the cache retains the last successful update. [SealKV prompt cache](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/utils/sealkv_mlx_cache.py)

#### SealKV on Torch MPS

On Apple Silicon, `SealKVLayer` uses MLX Viterbi encoding and fused Metal replay for its Torch MPS cache. Encoding supports power-of-two head widths from 8 through 256. Replay unpacks the codes, reconstructs the scaled residual and block mean, and applies the signed Hadamard rotation. A model using the MLX runtime instead installs its own prompt cache. [MLX KV-cache setup](TurboQuant#apple-silicon-mlx-generation) · [MPS dispatch](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/utils/sealkv.py) · [Metal codec](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/utils/sealkv_mlx.py)

#### Two-direction fit timing against native K2V2

Warm per-layer medians on an Apple M5 Ultra, batch size 1. Cache build measures prompt encoding. Decode measures 128 subsequent one-token cache updates and attention calls, including incremental seals.

| KV context | Cache build, native → fit (ms) | 128 decode steps, native → fit (ms) |
|---|---:|---:|
| 32K | 15.78 → 17.25 | 47.59 → 47.57 |
| 64K | 31.31 → 34.66 | 72.68 → 73.53 |
| 128K | 62.57 → 69.31 | 119.40 → 121.36 |

The fit added about 10–11% to cache construction. Decode totals ranged from roughly even to 1.6% higher in this single-layer benchmark. Run-to-run variation can be hard to distinguish from a difference that small. Longer continuations spread the one-time prompt encoding cost over more tokens. Further kernel fusion could reduce the work for prompt encoding and incremental seals. [Benchmark setup and results](https://github.com/ModelCloud/GPTQModel/pull/9416)

### Executing MLX qlinear kernels

The following are the actual MLX `nn.Module` classes, installed by `utils/mlx.py` rather than called as Torch checkpoint holders:

| Module | Runtime class(es) | Execution behavior |
| --- | --- | --- |
| `mlx_gptq.py` | `MlxGPTQLinear`, `MlxGPTQGroup16Linear` | Ordinary affine wrapper casts output to activation dtype. Group-16 uses packed Metal single-row decode; selected BF16 prefill uses tiled Metal; otherwise two group-32 products. |
| `mlx_awq.py` | `MlxAWQLinear`, `MlxAWQGroup16Linear` | Same output-dtype contract; AWQ group-16 accepts target storage bits `2,3,4,5,6,8`. |
| `mlx_group16.py` | `MlxGroup16Linear` | Two masked `mx.quantized_matmul` calls using shared packed weights and independent even/odd scale metadata; adds bias and restores input dtype. |
| `mlx_gguf.py` | `MlxGGUFLinear`, `MlxGGUFQ6KLinear` | Ordinary quantized wrapper plus exact Q6_K group-16 fused packed decode/small-prefill kernel; two-product fallback for other prefill. |
| `mlx_paro.py` | `MlxParoLinear` | Precomputes partner/cos/sin indexing metadata, applies channel scales and all Givens stages in FP32, then packed affine matmul and input-dtype output. Identity state skips rotation. |
| `mlx_qqq.py` | `MlxQQQLinear` | Preserves FP16/BF16/FP32 input operands before the FP32-reading per-token max/127 quantizer. The affine product, input/channel scaling, and bias stay wide until one final cast to the original activation dtype. |
| `mlx_bitsandbytes.py` | `MlxBitsAndBytesLinear` | Packed NF4/FP4 Metal matmul; aligned int8 affine path or signed-int8 Metal path; decoded four-bit and non-affine int8 weight values intentionally round through FP16 before FP32 accumulation. |
| `mlx_exl3.py` | `MlxEXL3Linear` | Select `backend="mlx"` explicitly for EXL3. Supports integer rates 1–8 for `3inst`, `mcg`, and `mul1`; 2.5, 3, and 3.5 bpw for `q4nx`; and 2.5, 3, 3.5, and 4 bpw for `r4nx`. [EXL3 shape and load requirements](EXL3#mlx-quantization-and-inference-components) |
| `mlx_macaq.py` | `MlxMACaQLinear` | D1/block-Hadamard transform and native MXFP4 W4A4/W4A16 packed matmul. |
| `mlx_nf12.py` | `MlxNF12Linear`, `MlxNF12Embedding` | Linear uses TensorOps when eligible, with SIMD and sliced `addmm` routes for other shapes and dtypes. The low-level embedding supports exact packed BF16 lookup and tied projection via `as_linear`. |
| `mlx_vptq.py` | `MlxVPTQLinear` | Fused packed GEMV for 1–48 flattened activation rows with FP16 main centroids. Other nonempty calls reconstruct temporary weights for MLX matmul. [VPTQ Metal execution](VPTQ#apple-silicon-metal-execution) |
| `mlx_tt_blockfloat.py` | `MlxTTBlockfloatLinear`, `MlxTTBlockfloatEmbedding` | Packed GEMV for in-axis linears and tied heads with block size 16, through 48 flattened rows for `bf4_b` and 16 for `bf8_b` or `bf2_b`. Other nonempty linear calls reconstruct temporary weights in one Metal pass before MLX matmul. In-axis embeddings gather packed rows. [Block-float Metal execution](Tenstorrent#apple-silicon-metal-execution) |

#### Decode and prefill dispatch are different numerical paths

| Kernel | Current source dispatch |
| --- | --- |
| GPTQ group-16 | Decode when flattened rows == 1; output width >=5120 selects multi-column warp decode, otherwise the original packed decode. Packed BF16 prefill requires input >=5120, output <=1024, and rows `2..8`, `12`, or `16`. Otherwise generic group-16 path. |
| AWQ group-16 | Decode when rows == 1; output width >=5120 selects the same multi-column warp decode. Packed BF16 prefill for rows `2..16` and output <=2048. |
| GGUF Q6_K | Decode when rows == 1. Packed BF16 prefill for rows `2..16` and output <=2048; otherwise two-product fallback. |
| Paro | Fuses all rotations when nonempty, group <=128, and BF16 input or more than one rotation. Nonempty FP16 otherwise uses per-stage Metal; other cases use array math. FP32 is retained between stages. |
| EXL3 `3inst`, `mcg`, `mul1` | Single-row fuses output transform, scales, and bias when output width exceeds input width. Multirow uses 16-row padded scratch and 16x16 weight tiles. |
| EXL3 `q4nx`, `r4nx` | Fused packed GEMV for 1–32 flattened rows. Larger calls use a byte lookup table to decode temporary FP32 inner weights for MLX matmul. The layer decodes in one pass for up to 50,331,648 weight values (192 MiB in FP32), counting padded output columns, and uses tiles of up to 4096 output columns above that limit. All paths apply the output-side Hadamard and channel scales separately. |

The GPTQ/AWQ wide single-row path reuses each activation load across four output columns per warp, with eight warps per threadgroup and guarded tail columns. It consumes packed weights directly, accumulates in FP32, and returns the input activation dtype, including FP16 and BF16. Selection is automatic; no configuration flag or checkpoint conversion is needed, and the prefill gates above are unchanged.

These conditions describe this source version, not stable application knobs. A benchmark of one row/shape/dtype does not measure every path. Zero-element inputs are explicitly handled in the custom packed kernels; test those alongside ordinary decode and prefill.

#### FP16 versus BF16 caveats

1. Output dtype preservation does not mean all intermediates use that dtype. Paro rotations, EXL3 transforms, Hessian stages, and many reductions deliberately use FP32.
2. QQQ preserves FP16/BF16/FP32 operands before its FP32-reading Metal quantizer, so large finite BF16/FP32 values do not first overflow to FP16. Its per-token max/127 activation scale stays FP32; zero rows use scale `1.0`. Both the fused finalizer and ordinary MLX path keep the scaled reduction and bias wide before the single output-dtype cast; neither inserts an FP16 epilogue round-trip.
3. BNB's codebook/scale product rounds through FP16 in the packed Metal path. Its aligned int8 affine path is separate arithmetic and needs separate comparison.
4. Group-16 may choose a special prefill kernel only for BF16; FP16 and BF16 cannot share one performance result by assumption.
5. BF16 cannot represent every FP16 result (and vice versa). Compare the FP32 oracle and the oracle rounded to the requested output dtype separately; final-rounding drift is not the same as accumulation error.
6. FP16 checkpoint-holder validation is distinct from support for BF16 **activations**. Do not change holder metadata to BF16 merely to request BF16 execution.

#### Generation adapter

`mlx_generate(model, tokenizer, **kwargs)` accepts `prompt`, then `prompts`, then `input_ids` (first non-`None` wins). Inputs may be a string, token-ID list, tensor/array, or batch of strings/token lists. It calls `mlx_lm.generate` separately for each prompt and returns a string for one result or a list for multiple results; this is serial prompt iteration, not batched decoding. Missing input or an empty prompt list raises.

| Accepted keyword | Default / handling |
| --- | --- |
| `prompt`, `prompts`, `input_ids` | Alternatives in that precedence order; tensors move to CPU token lists |
| `verbose` | `False` |
| `max_new_tokens`, `max_tokens` | Non-`None` `max_new_tokens` wins; otherwise `max_tokens`, default `256` |
| `sampler` | Optional explicit sampler |
| `do_sample` | Without explicit temperature, `False` chooses temperature 0, `True` temperature 1; explicit sampler still wins |
| `seed` | Calls `mx.random.seed(int(seed))` before generation |
| `eos_token_id` | Integer or iterable merged into the tokenizer's EOS set |
| `stop` | String/list; trims returned text at the earliest matching stop string, not an early decoding stop |
| `temp` / `temperature`, `top_p`, `min_p`, `min_tokens_to_keep` | Creates a sampler if any is supplied and no explicit sampler exists; non-`None` `temp` takes precedence over `temperature`. Construction defaults `temp=0.0`, `top_p=0.0`, `min_p=0.0`, `min_tokens_to_keep=1`. |
| `logits_processors` | Optional existing list |
| `repetition_penalty`, `repetition_context_size` | Non-`None`, non-1 penalty appends processors; context default `20` |
| `prefill_step_size` | `512` |
| `kv` | `SealKVConfig` or `TurboQuantConfig`. The wrapper passes the policy from `GPTQModel.load(..., kv=...)` or `model.enable_kv_quant(...)` and creates a prompt cache for a compatible full-attention decoder. Use one prompt per call and omit `prompt_cache` and `max_kv_size`. Eligible Qwen3 decode can read the packed cache directly on Metal. [Setup and limits](TurboQuant#apple-silicon-mlx-generation) |
| `kv_group_size`, `quantized_kv_start` | `64`, `0` |
| `max_kv_size`, `prompt_cache`, `kv_bits`, `prompt_progress_callback` | Forwarded only when present |
| `formatter` | Removed, not forwarded |

Only the explicitly collected sampling arguments reach MLX-LM. Unrecognized leftover keywords are not forwarded: in particular, attention masks and `generation_config` are not interpreted as Transformers would interpret them. Apply chat templates deliberately, and do not pass padded input IDs expecting the ignored mask to remove padding. See [Hugging Face Integration](HuggingFace-Integration).

### Benchmarks and numerical validation

The repository includes target-hardware tests and synchronized benchmark programs. No throughput/error numbers are asserted by this page: obtain them on the actual Apple Silicon host, installed MLX/MLX-LM versions, checkpoint, shape, and dtype. A documentation/source audit is not a substitute for executing those tests.

| Validation area | Representative source files |
| --- | --- |
| Native model/weight GPTQ | `tests/test_mlx_native_quantization.py`, `tests/test_mlx_qwen38_native_gptq_audit.py` |
| Exact GPTQ/AWQ transfer | `tests/test_mlx_packing.py`, `tests/test_mlx_gptq_formats.py`, `tests/test_mlx_awq_formats.py`, `tests/test_mlx_awq_full_bits.py`, `tests/test_mlx_qwen38_packing_audit.py` |
| RTN/GPTAQ/FOEM/QQQ/GGUF/BNB quantization | Corresponding `tests/test_mlx_*_quantization.py`; QQQ processor also `tests/test_mlx_qqq_processor.py` |
| Paro stages | `tests/test_mlx_paro_rotation.py`, `tests/test_mlx_paro_quantization.py`, `tests/test_mlx_paro_packing.py`, `tests/test_mlx_paro_optimize.py` |
| EXL3 stages | `tests/test_mlx_exl3.py`, `tests/test_mlx_exl3_codebook.py`, `tests/test_mlx_exl3_viterbi.py`, and `tests/test_mlx_exl3_{block_ldl,gss,hadamard,hessian,ldlq,pipeline,regularize,rms,tiles,fallback}.py` |
| Output dtype | `tests/test_mlx_gptq_output_dtype.py`, `tests/test_mlx_bnb_output_dtype.py`, `tests/test_mlx_gguf_output_dtype.py`, `tests/test_mlx_exl3_output_dtype.py` plus Paro/QQQ runtime tests |
| Real projection matrix | `tests/qwen38_27b_shapes.py`, `tests/test_mlx_qwen38_27b_shapes.py`; full attention Q/K/V/O, linear-attention fused QKV/O, MLP gate/up/down |
| Performance harnesses | `tests/benchmark_mlx_qwen38_*.py`; individual format, dtype, decode/prefill, packer, and pipeline programs |

Example focused commands, to run on Apple Silicon with the project dependencies installed:

```bash
python -m pytest -q tests/test_mlx_native_quantization.py tests/test_mlx_packing.py
python -m pytest -q tests/test_mlx_gptq_output_dtype.py tests/test_mlx_gguf_output_dtype.py
python -m pytest -q tests/test_mlx_paro_rotation.py tests/test_mlx_exl3_pipeline.py
python tests/benchmark_mlx_qwen38_27b.py --rows 1 16 --repeats 5 --krot 1 --rotate
python tests/benchmark_mlx_qwen38_exl3_pipeline.py --samples 3 --dtype bf16
```

The Qwen3.8-27B Paro harness constructs each projection's packed source state, checks Torch-MPS/MLX output agreement at `rtol=atol=0.002`, warms up once, synchronizes every result, and reports median repeated milliseconds, speedup and max absolute error as JSON lines. This harness is a comparison of operations at those projection shapes, **not** a full-model token/s benchmark. Its FP16 input generation does not replace BF16 validation required by the current rules.

#### Acceptance gates

`AGENTS.md`, `.agents/skills/gptqmodel-torch-oracle-numerics/SKILL.md`, and `docs/mlx-native-quantization-plan.md` establish the following requirements:

| Gate | Required evidence |
| --- | --- |
| Independent oracle | Deterministic identical inputs/configuration; Torch reference performs its own arithmetic rather than calling the MLX kernel under test |
| Discrete outputs | Exact complete packed bytes/codes/indices, except individually proven rounding ties; no blanket tolerance on code mismatches |
| Quantization floating outputs | `rtol <=1e-6` and `atol <=1e-6` away from ties; normalized matrix error <=`1e-6` for scale-dependent stages; nonfinite checks |
| Boundary cases | Exact thresholds and adjacent representable values, zeros/signed zero where significant, saturation, clamp/scale/zero-point ties, supported dtype casts |
| Inference | `rtol` and `atol` <=`2e-3`; exact selected token IDs when sampling/ties are fixed |
| Activation dtypes | FP16 and BF16 independently; assert output dtype; report raw FP32-oracle and same-output-dtype visible drift separately |
| Dispatch | Decode, tiled prefill, generic fallback, bias/no bias, applicable shapes and explicit unsupported-dtype rejection |
| Performance | Same operation against main, resident inputs, identical shape/dtype/warmup/synchronization; per-projection timings and stated aggregation |
| Artifact usability | Save and reload with the intended runtime; primitive-only byte production is not proof of complete model support |
| Persistent storage | Quantized weights and permitted scales/codebooks/index metadata only; no retained dense/dequantized/expanded caches across calls, including fallbacks/compiled paths |

For true near-ties, retain a higher-precision independent reference and classify the mismatch individually. Report total mismatches, proven tie mismatches, floating drift away from ties, reference precision, and output drift. Do not weaken all tolerances to excuse one boundary case.

Inspect state after first and repeated forwards, mutation/replacement, checkpoint loads, dtype/device moves and supported explicit-clear operations. Report unchanged checkpoint bytes, extra packed-layout bytes, and peak transient dequantization scratch separately. A full-layer expanded INT4-to-INT8 cache is not permitted just because it uses integers; moving it to CPU or a nonpersistent buffer does not fix its lifetime. Code inspection of one route does not establish compliance for all kernels.

The native-quantization plan is a design/acceptance document, not a current support matrix. In particular its historical statement that NVFP4 is dequantization-only is superseded by the current `mlx_gguf.py` NVFP4 packer and `mlx_gguf_packing.py` native FP4 transfer path described above.

### Pitfalls and edge cases

* Choose the correct entry point: the high-level `quantize_mlx` factory accepts only GPTQ/AWQ, while native method primitives and Torch-processor bridges are separate interfaces.
* Do not confuse custom runtime availability with a stock MLX-LM reloadable artifact. Exercise the intended consumer before publishing.
* Check actual per-layer config after native GPTQ: fallback six-bit layers and skipped modules may coexist with the requested four-bit layers.
* Preserve zero conventions and source packing metadata; `gptq` (v1), `gptq_v2`, `gptq_p`, AWQ, and legacy Marlin are not interchangeable byte streams.
* Nontrivial GPTQ activation order cannot be passed to the exact affine holder by ignoring `g_idx`.
* A seven-bit source maps to eight-bit packed target storage; group-16 may use two quantized matmuls. Account for both storage and work in benchmarks.
* GGUF `_S`/`_M` aliases in a block packer do not choose model-wide mixed precision. A raw block array is not a complete GGUF file.
* Paro pairs, angles, and channel scales and EXL3 trellis/scales/codebook must travel together.
* BNB checkpoint conversion still requires its source library validation and, for nested scales, bitsandbytes scale decoding; the existence of an MLX weight packer alone does not remove those loader dependencies.
* Conversion may cast scale/nonquantized tensors to FP16. BF16 activation support does not mean that conversion preserves every source BF16 parameter.
* `max_tokens` and `prompt` are MLX generation arguments here. Do not assume unused Transformers kwargs are forwarded.
* Do not publish generic speedups without stating shape, row count, dtype, dispatch path, sync method, median/aggregation, errors, and weight/scratch storage.

### Source files

| Area | Paths |
| --- | --- |
| Entry point, dependencies, runtime construction | `gptqmodel/models/auto.py`, `gptqmodel/models/loader.py`, `pyproject.toml` |
| Runtime conversion/generation | `gptqmodel/utils/mlx.py` |
| GPTQ/AWQ packing | `gptqmodel/utils/mlx_packing.py` |
| GGUF packing transfer | `gptqmodel/utils/mlx_gguf_packing.py` |
| Native model quantization | `gptqmodel/quantization/mlx_native.py` |
| Automatic Torch-workflow bridges | `gptqmodel/quantization/rtn.py`, `gptqmodel/quantization/foem.py`, `gptqmodel/quantization/qqq.py`, `gptqmodel/looper/paro_processor.py`, `gptqmodel/nn_modules/qlinear/gguf.py`, `gptqmodel/nn_modules/qlinear/bitsandbytes.py` |
| Torch MPS Hessian inverse-Cholesky | `gptqmodel/utils/mlx_linalg.py`, `tests/test_mlx_linalg.py`, `tests/benchmark_mlx_linalg_mps.py` |
| RTN and FOEM | `gptqmodel/quantization/mlx_rtn.py`, `gptqmodel/quantization/mlx_foem.py` |
| GPTAQ reference | `gptqmodel/quantization/mlx_gptaq.py` |
| GGUF/QQQ/BNB | `gptqmodel/quantization/mlx_gguf.py`, `gptqmodel/quantization/mlx_qqq.py`, `gptqmodel/quantization/mlx_bitsandbytes.py` |
| Paro | `gptqmodel/quantization/mlx_paro.py`, `gptqmodel/quantization/mlx_paro_optimize.py`, `gptqmodel/quantization/mlx_paro_quant.py`, `gptqmodel/quantization/mlx_paro_rotation.py` |
| EXL3 codebooks, packing, fallback | `gptqmodel/quantization/mlx_exl3.py`, `gptqmodel/quantization/mlx_exl3_fallback.py` |
| EXL3 reference encoder | `gptqmodel/quantization/mlx_exl3_pipeline.py` |
| EXL3 Hessian/factorization/LDLQ | `gptqmodel/quantization/mlx_exl3_hessian.py`, `gptqmodel/quantization/mlx_exl3_block_ldl.py`, `gptqmodel/quantization/mlx_exl3_ldlq.py` |
| EXL3 transforms/search | `gptqmodel/quantization/mlx_exl3_gss.py`, `gptqmodel/quantization/mlx_exl3_hadamard.py`, `gptqmodel/quantization/mlx_exl3_regularize.py`, `gptqmodel/quantization/mlx_exl3_rms.py`, `gptqmodel/quantization/mlx_exl3_tiles.py` |
| Checkpoint holders | `gptqmodel/nn_modules/qlinear/mlx.py` |
| GPTQ/AWQ/group-16 inference | `gptqmodel/nn_modules/qlinear/mlx_gptq.py`, `gptqmodel/nn_modules/qlinear/mlx_awq.py`, `gptqmodel/nn_modules/qlinear/mlx_group16.py` |
| MLX dispatch steering | Pads eligible affine GPTQ decode and prefill batches only on MLX 0.32.4. All other versions, including 0.32.2 and 0.32.5, use MLX's own dispatch. [Dispatch source](https://github.com/ModelCloud/GPTQModel/blob/8f4b00546773beb12ff56ceed4c25ca5de0917af/gptqmodel/quantization/mlx_splitk_dispatch.py) |
| Method-specific inference | `gptqmodel/nn_modules/qlinear/mlx_bitsandbytes.py`, `gptqmodel/nn_modules/qlinear/mlx_exl3.py`, `gptqmodel/nn_modules/qlinear/mlx_gguf.py`, `gptqmodel/nn_modules/qlinear/mlx_paro.py`, `gptqmodel/nn_modules/qlinear/mlx_qqq.py` |
| Validation policy | `AGENTS.md`, `.agents/skills/gptqmodel-torch-oracle-numerics/SKILL.md`, `docs/mlx-native-quantization-plan.md` |
| Tests/benchmarks | `tests/test_mlx_*.py`, `tests/benchmark_mlx_qwen38_*.py`, `tests/qwen38_27b_shapes.py` |

### See also

* [Installation and Quickstart](Installation-and-Quickstart)
* [Loading and Inference](Loading-and-Inference)
* [Inference Backends](Inference-Backends)
* [Kernel Backends Reference](Kernel-Backends-Reference)
* [Packing Formats and Compatibility](Packing-Formats-and-Compatibility)
* [QuantizeConfig Reference](QuantizeConfig-Reference)
* [GPTQ](GPTQ), [AWQ](AWQ), [GGUF](GGUF), [FP8 and NVFP4](FP8-and-NVFP4)
* [BitsAndBytes](BitsAndBytes), [QQQ](QQQ), [Paro](ParoQuant), [EXL3](EXL3)
* [Evaluation](Evaluation), [Developer Guide](Developer-Guide)
* [Hugging Face Integration](HuggingFace-Integration)
* [Troubleshooting and FAQ](Troubleshooting-and-FAQ)
