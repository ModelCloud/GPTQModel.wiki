# Packing formats and compatibility 📦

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

<a id="packing-formats-and-compatibility"></a>

Understand what is stored in a quantized checkpoint and which runtimes can read it safely. This page is for checkpoint producers, model distributors, and people diagnosing a format mismatch or planning a conversion.

## 🧭 Choose and understand

Keep four labels separate: **algorithm** (how values are chosen), **number representation** (what a code means), **packed layout** (how tensors encode it), and **container** (how those tensors live in files). A backend adds the execution contract. Start with [Dtypes and Formats](Dtypes-and-Formats) for the broader map.

| Storage choice | Choose this when | Consider another path when |
| --- | --- | --- |
| GPTQ / GPTQ_V2 | Your consumers support that GPTQ layout and its zero-point convention. | You expect an AWQ, GGUF, or private runtime ABI to read identical bytes. |
| AWQ GEMM / GEMV family | You target the exact AWQ layout accepted by the consumer. | You plan to rename GEMM metadata to GEMV without repacking. |
| GGUF family | You need a supported GGUF tensor qtype and the correct exporter/container route. | You are treating all GGUF qtypes or a SafeTensors GGUF payload as one standalone `.gguf` format. |
| Backend-private / specialized layout | You have a matching consumer and a documented load/save path. | You need broad interchange with runtimes that only know checkpoint-facing tensors. |

**Before you begin:** preserve method/format metadata, code tensors, scales/zeros, grouping/permutations, and method-specific side tensors. GSQ controls and EoRA adapters do not replace a storage format; NF12 is lossless BF16 compression whose effective width depends on the data, not a promised fixed 12-bit lossy grid.

| Reading level | Start here |
| --- | --- |
| Choose / understand | [Three independent contracts](#concepts-three-independent-contracts), [format inventory](#every-format-value) |
| Use it | [Read metadata](#-read-a-checkpoint-before-choosing-a-runtime), [probe/pack/repack](#usage-probe-pack-initialize-repack), [migration limits](#conversion-and-migration-paths) |
| Go deeper | [Tensor layouts](#tensor-layouts-in-detail), [compatibility declarations](#backend-compatibility), [writer/container behavior](#writer-behavior-and-container-files) |

Changing only a config string does not convert packed tensors. A layout conversion may preserve codes exactly; changing a quantization grid or algorithm usually means requantization and a new quality check.

Guide source: [config.py](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/quantization/config.py), [packing.py](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/utils/packing.py), [model.py](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/utils/model.py).

### Overview

A quantized checkpoint is a **tensor layout plus a configuration contract**, not simply a collection of integer weights. Its method, format, bit width, group size, zero-point convention, packing word dtype, optional permutations/codebooks and model definition must agree. Changing a JSON label does not convert tensors.

Here, **checkpoint** means a saved model artifact for loading or distribution. `model.save()` does not create the interrupted-quantization resume state managed by `CheckpointConfig`; see [Quantization Lifecycle](Quantization-Lifecycle) for that separate contract.

This page describes revision [`4410993ef`](https://github.com/ModelCloud/GPTQModel/tree/4410993ef80fcad07022ff4a2cd900bdec82da90). The backend declarations and loading code in this revision are authoritative; an installed Transformers/Optimum/AutoGPTQ version may implement a smaller set. See [QuantizeConfig Reference](QuantizeConfig-Reference) for every constructor field and normalization rule.

## 🚀 Use it

### 🔎 Read a checkpoint before choosing a runtime

Start with the artifact, not its filename. This stdlib-only metadata example reads a local Hugging Face-style model directory; replace the path with an existing artifact. It does not modify the checkpoint or establish compatibility.

```python
import json
from pathlib import Path

root = Path("./my-quantized-model")
config = json.loads((root / "config.json").read_text())
print("model_type:", config.get("model_type"))
print("embedded quantization_config:", config.get("quantization_config"))

for filename in ("quantize_config.json", "quant_config.json"):
    candidate = root / filename
    if candidate.is_file():
        print(filename, json.loads(candidate.read_text()))
```

Read all available metadata, then apply the loader’s [config precedence and alias rules](#quantization-config-files-and-field-aliases); the three locations are not merged arbitrarily. Inspect tensor keys/shapes next, compare the intended consumer’s contract, and use the probe below only for the lifecycle you actually need. Standalone `.gguf` files have their own header/tensor metadata; this directory example does not parse that container.

For a first model load, follow [Inference Backends](Inference-Backends#loading-and-selecting-a-backend). For a deliberate migration, retain the original artifact and read [conversion limits](#conversion-and-migration-paths) before changing any bytes.

### Usage: probe, pack, initialize, repack

Choose the operation first. A feasibility probe checks a declared contract; raw packing encodes quantizer outputs; `post_init` prepares loaded codes for a runtime; repacking converts a supported existing layout. Do not run an initialization step on missing/unloaded buffers and expect it to create the weights.

The CUDA device examples below refer to NVIDIA CUDA. On AMD ROCm, use a ROCm-resolved target and an explicitly ROCm-capable consumer; an installed Triton package does not qualify a CUDA-only layout consumer.

Use stable functions in `gptqmodel.utils.packing` for integrators. Unprefixed pack_module/select_quant_linear are internal. Representative source signatures:

```python
def hf_check_packing_feasibility(
    bits: int,
    group_size: int = -1,
    desc_act: bool = False,
    sym: bool = True,
    *,
    format: Union[str, FORMAT] = FORMAT.GPTQ,
    quant_method: Union[str, METHOD] = METHOD.GPTQ,
    backend: Optional[Union[str, BACKEND]] = BACKEND.AUTO,
    device=None,
    dtype: Optional[torch.dtype] = None,
    pack_dtype: Optional[torch.dtype] = None,
    dynamic: Optional[Dict[str, Dict[str, Any]]] = None,
    in_features: Optional[int] = None,
    out_features: Optional[int] = None,
    allow_marlin: bool = True,
    is_sharded: bool = False,
    repack: bool = False,
) -> bool:
    ...

def hf_pack_layer(
    module: BaseQuantLinear,
    linear: nn.Module,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor] = None,
    g_idx: Optional[torch.Tensor] = None,
    *,
    pack_impl: Optional[str] = None,
    device=None,
    block_in: int = 8192,
    workers: int = 1,
    scales_extra: Optional[torch.Tensor] = None,
    post_init: bool = False,
    post_init_kwargs: Optional[Dict[str, Any]] = None,
    checkpoint_format: Optional[Union[str, FORMAT]] = None,
) -> BaseQuantLinear:
    ...

def hf_repack_layer(
    module: BaseQuantLinear,
    backend: Optional[Union[str, BACKEND]] = None,
    *,
    device=None,
    dtype: Optional[torch.dtype] = None,
    post_init: bool = True,
    post_init_kwargs: Optional[Dict[str, Any]] = None,
) -> BaseQuantLinear:
    ...
```

```python
from gptqmodel.utils.packing import (
    hf_check_packing_feasibility,
    hf_check_best_packing_format,
)

can_pack = hf_check_packing_feasibility(
    bits=4, group_size=128, sym=True, desc_act=False,
    format="gptq_v2", quant_method="gptq", device="cuda:0",
    in_features=4096, out_features=4096,
)
best_format = hf_check_best_packing_format(
    bits=4, group_size=128, sym=True, desc_act=False,
    device="cuda:0", formats=["gptq", "gptq_v2"],
)
```

The probe returns False for an unsupported contract, but invalid enums/arguments raise ValueError. `repack=True` probes consumers that convert an existing packed layout rather than raw-weight packers. Marlin/ExllamaV2 lack a raw pack() implementation yet can be valid repack targets. Best-format selection ranks source-declared priorities and breaks ties by format name; it does not time the model.

The best-format selector has this complete source signature:

```python
def hf_check_best_packing_format(
    bits: int,
    group_size: int = -1,
    desc_act: bool = False,
    sym: bool = True,
    *,
    quant_method: Union[str, METHOD] = METHOD.GPTQ,
    device=None,
    dtype: Optional[torch.dtype] = None,
    pack_dtype: Optional[torch.dtype] = None,
    dynamic: Optional[Dict[str, Dict[str, Any]]] = None,
    in_features: Optional[int] = None,
    out_features: Optional[int] = None,
    formats: Optional[Sequence[Union[str, FORMAT]]] = None,
    allow_marlin: bool = True,
) -> FORMAT:
    ...
```

`formats` restricts the candidate layouts. Unlike `hf_check_packing_feasibility`, this selector has no `backend`, `is_sharded`, or `repack` argument; it probes AUTO raw-weight packing and raises `ValueError` if none of the candidate formats is feasible. A checkpoint that works after runtime repacking is therefore not automatically a raw-weight packing target.

For `hf_pack_layer()`, scales/zeros use quantizer-native `[N,G]` layout. Symmetric zeros may be omitted and are synthesized as `2**(bits-1)`; asymmetric packing requires explicit zeros. `pack_impl=None` uses the original packer. With `pack_impl="auto"`, a CUDA/ROCm packer is preferred for an unspecified or accelerator target when supported, but `device="cpu"` uses the CPU block packer when available, even if a GPU is visible. An explicit GPU request with a non-accelerator target also falls back to the CPU block packer when available. [AWQ](AWQ#saved-formats-and-packing) uses this selector to choose between GPU staging and direct `pack()`. QQQ always uses `pack()`. Even GPU packing leaves storage buffers on CPU; move them to the runtime device afterwards. `checkpoint_format=` controls the GPTQ zero-point convention left by packing.

GPTQ block and GPU packers require 32-bit storage words. AUTO keeps embeddings and supported `torch.int8`/`torch.int16` word layouts on the original packer. [Packer selection](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/utils/packing.py)

The original GPTQ packer computes FP32 affine values and writes packed codes in input-axis blocks. Block boundaries follow the packed layout, so this cuts temporary memory without changing the checkpoint words.

```python
from gptqmodel.utils.packing import hf_post_init, hf_repack_layer

# source is a quantized layer retaining checkpoint-layout buffers.
target = hf_repack_layer(source, backend="marlin", device="cuda:0")

# ExllamaV2 needs a separately supplied scratch-space argument:
from gptqmodel.utils.exllamav2 import ScratchSpace
target_exl2 = hf_repack_layer(source, backend="exllama_v2",
                            device="cuda:0", post_init=False)
hf_post_init(target_exl2,
             scratch_space=ScratchSpace(target_exl2.temp_dq_size(), dev="cuda:0"))
```

Repacking into an already-selected backend returns the original module. Unsupported target backends raise ValueError; incompatible source formats raise NotImplementedError. Native repack_from_gptq/awq hooks take priority; otherwise tensors are copied into a layout-compatible target and post_init performs runtime conversion. Copy repacking aligns v1/v2 zeros. Kernels whose post_init destroys checkpoint layout (Marlin, Machete, Swordfish, BitBLAS) are valid **targets**, not valid copy-repack sources. Start from a checkpoint-layout kernel such as Torch.

Humming is also a repack target for compatible GPTQ and AWQ layers. To repack a layer that was loaded with Humming, first reload it with a checkpoint-layout kernel. [Humming requirements](Inference-Backends#humming-cuda-gemm)

`hf_post_init()` restores v1 GPTQ zero-point words to v2 runtime form for kernels declaring `REQUIRES_FORMAT_V2`, matching `hf_pack_layer(..., post_init=True)`. This also applies to split pack/initialize lifecycles and checkpoint-loaded v1 layers. Raw AWQ packing follows the kernel's declared `SUPPORTS_METHODS` as well as its legacy type label, including AllSpark's AWQ path.

When copy repacking, floating scales and bias keep the source checkpoint-buffer dtype. The `dtype` argument to `hf_repack_layer()` selects target activation/output behavior; it does not authorize narrowing stored floating buffers. This prevents finite BF16/FP32 checkpoint values from becoming FP16 infinities or zeros merely through a layout-compatible copy. If a CPU inference forward has transformed INT4 operands to int4pack, repacking reads the canonical checkpoint snapshot rather than the live runtime shapes. A modified runtime state with no guaranteed inverse raises instead of exporting an incompatible layout.

### Conversion and migration paths

| From → to | Source utility/path | Limits and safe use |
| --- | --- | --- |
| `gptq` v1 → `gptq_v2` | utils.model.convert_gptq_v1_to_v2_format/module; hf_convert_gptq_v1_to_v2_format | Correct only modules requiring v2; preserve each module's bits/pack dtype. This is not planar conversion. |
| `gptq_v2` → v1 | convert_gptq_v2_to_v1_format/module; hf_convert_gptq_v2_to_v1_format | Stable HF helper converts only sym=True and checkpoint_format=gptq_v2, returning (model, True); otherwise unchanged/False. Asymmetric export has historical underflow risk. |
| Continuous ↔ planar | Planar-aware pack/unpack primitives in qlinear packing paths | Must unpack logical codes/repack and preserve true-zero flavor. No documented whole-checkpoint CLI merely relabels a three-bit artifact. 5/6/7 must remain planar. |
| GPTQ/AWQ → Marlin/ExllamaV2 and compatible consumers | hf_repack_layer plus post_init | Runtime kernel conversion, not generic cross-family quantization. Keep original checkpoint-layout source. |
| GPTQ/AWQ → BitBLAS | prepare_model_for_bitblas_load, convert_to_bitblas, native repack hooks | Method-sensitive axes/scales/zero conventions; direct BitBLAS loading differs from repack loading. |
| Supported checkpoint → dense HF | `gptqmodel.utils.model_dequant.dequantize_model` | Reads local checkpoint safetensors and legacy quantization metadata sidecars. Handles supported GPTQ/AWQ layouts, quantized embeddings, NF12, QQQ, Paro, and VPTQ with its weight-shape sidecar. Defaults to the source checkpoint's floating dtype with a BF16 fallback. |
| Supported quantized source → MLX inference | `GPTQModel.load(source, backend=BACKEND.MLX)` | The loader converts supported checkpoints for in-process inference. There is no public converter for producing a standalone stock MLX-LM artifact from those checkpoints. See [MLX / Apple Silicon](MLX-Apple-Silicon#checkpoint-conversion-and-target-model-sanitization). |
| GPTQ → AWQ/QQQ/EXL3/VPTQ/Paro/BitsAndBytes/GGUF | No universal lossless family converter in the listed APIs | Usually start from the original dense source and quantize using the target config. Dequantize/requantize compounds error and discards algorithm-specific state. |

`GPTQModel.export()` has been removed; calling it raises `AttributeError`. Use the checkpoint dequantizer directly for dense Transformers output:

```python
from gptqmodel.utils.model_dequant import dequantize_model

dequantize_model("/models/quantized", "/models/dense")
```

The signature is `dequantize_model(model_path, output_path, *, target_dtype=None, device=None, resume=False, trust_remote_code=False)`. It reads a local directory; resolve Hub IDs first with `gptqmodel.utils.hub.snapshot_download(repo_id=...)`. The destination must be separate from the source: the same directory, an ancestor, or a descendant is rejected even with `resume=True` and even through a symlink. A separate destination must not already exist unless `resume=True`, including when it is empty. This utility does not write standalone `.gguf` files.

For `compressed-tensors` checkpoints detected as `compressed-pack`, `dequantize_model()` uses the bundled `LocalModelLoader` to identify the modules to decompress. If the checkpoint has no matching port, conversion raises `RuntimeError`. Check the [supported models](Supported-Models) and the checkpoint’s `model_type` and `architectures` in `config.json`.

Dense export maps runtime tensor keys to the published Hugging Face names in both the safetensors shards and the weight index. For example, `self_attn.q.weight` exports as `self_attn.q_proj.weight`. Most MoE families export `mlp.router.weight` as `mlp.gate.weight`. GPT-OSS, Granite MoE (including Hybrid and SWA), Llama 4, and PhiMoE keep `router` where their published schema uses it. GLM-4V vision weights use published names such as `model.visual.post_layernorm` and `attn.qkv`. [Dense export key mapping](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/utils/model_dequant.py) · [GLM-4V key mapping](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/models/definitions/glm4v.py)

GPT-2, OPT, GPT-NeoX, BLOOM, GPT-J, Phi, StarCoder2, Falcon/RefinedWeb, GPT-Neo, GPTBigCode, and CodeGen use family-specific checkpoint names. For example, GPT-2 exports `self_attn.fused_qkv.weight` as `attn.c_attn.weight` and `cross_attn.q.weight` as `crossattention.q_attn.weight`. The exporter restores GPT-2 attention and MLP projection matrices to the `Conv1D` layout `[in_features, out_features]` and preserves the orientation of already dense weights. [GPT-2 export rules](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/models/definitions/gpt2.py)

Phi-3 dense export concatenates the MLP gate and up weights in that order into `mlp.gate_up_proj.weight`. Mixtral stacks experts in index order into two three-dimensional tensors, `mlp.experts.gate_up_proj` and `mlp.experts.down_proj`. Expert indices must start at zero and be contiguous. The exporter rejects incomplete projection sets and checkpoints that mix split and fused weights for the same projection. [Fusion rules](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel_torch/checkpoint_keys.py)

To resume an interrupted export, keep `gptqmodel_dequant_resume.json` in the destination and use `resume=True`. Only readable, completed shards recorded for the same source path and shard fingerprints (names, sizes, and modification times), shard layout, target dtype, and export key vocabulary are reused. The current key vocabulary is `"published_v5"`. Resume reprocesses shards that contribute to fused tensors, even when their manifest entries match. A missing or mismatched manifest, including one recorded with `"published_v4"`, triggers a rebuild so all shards use the current tensor names and layouts. The output index is rebuilt from dense output tensors, including reused shards. After writing the new index, a resume rebuild removes completed files listed in the old manifest that are absent from the new layout. This prevents a stale single-file `model.safetensors` from taking precedence over a rebuilt sharded export.

For indexed GPTQ, AWQ, QQQ, and Paro sources, the converter follows the source weight map to gather packed buffers across shards. It writes the reconstructed weight to the shard that held `qweight` for GPTQ, AWQ, and Paro, or `B` for QQQ. Relative shard paths, including nested per-layer paths, are preserved for emitted shards. The rebuilt dense index includes shards that contain output tensors.

[NF12 conversion](NF12#export-an-nf12-checkpoint-to-dense-weights) detects `nf12` from the saved quantization method or format. It decodes `nf12_packed`, `nf12_escapes`, and `nf12_exp_base` into a dense `.weight` and preserves any bias. For indexed checkpoints it gathers buffers through the source weight map and writes each reconstructed weight to the shard that held `nf12_packed`.

[MACaQ conversion](MACaQ#export-a-macaq-checkpoint-to-dense-weights) recognizes the saved method, including rotation-free checkpoints stored as `mxfp4`. For indexed outputs it writes each dense weight to the shard that held `W_packed` and keeps the bias in its source shard.

[QQQ conversion](QQQ#convert-a-qqq-checkpoint-to-dense-weights) decodes the packed `B` tensor using `s_channel` and, for grouped layers, `s_group`. It reads the saved `bits` and `group_size` for each layer, including `dynamic` overrides.

[VPTQ conversion](VPTQ#export-a-vptq-checkpoint-to-dense-weights) requires `vptq_weight_shapes.json`. For sharded VPTQ checkpoints, it reads the codebooks and other packed buffers across shards and writes each dense weight to the shard that held its `indices`. Resume also checks the VPTQ shapes, quantization configuration, and source shard index before reusing output. The VPTQ shape sidecar is omitted from the dense output.

[Paro conversion](ParoQuant#export-a-paro-checkpoint-as-dense-weights) applies the saved rotation and channel scales during reconstruction. It honors per-module `bits`, `group_size`, and `krot` overrides. An indexed export gathers packed buffers through the source weight map and preserves the bias in the shard that originally held it. Dense output omits the Paro-only `qzeros_format` marker.

Dense conversion removes `config.json`'s `quantization_config` and omits source `quantize_config.json`, `quant_config.json`, and `quant_log.csv`, so a subsequent `GPTQModel.load()` detects the result as dense. Tokenizer and other eligible auxiliary files are still copied. It requires a format understood by the checkpoint dequantizer. AWQ conversion selects the saved GEMM, GEMV or GEMV_FAST axes/zero convention; GEMV_FAST uses scaled zeros (`qzeros`, or LLM-AWQ's `scaled_zeros`). GEMV/GEMV_FAST conversion requires four-bit weights; missing or unrecognized layout tags fall back to GEMM, so preserve correct metadata. GPTQ/AWQ resolve per-module `dynamic` bit widths rather than applying global bits blindly. Keep the original checkpoint and validate converted config/tensors and numerical outputs. [AWQ dequantization layouts](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/docs/awq-dequant-layouts.md).

The converter fills missing quantization fields from the first nonempty sidecar, checking `quantize_config.json` before `quant_config.json`. For GPTQ zero-point decoding it reads `checkpoint_format`, or `format` if the former is absent or null. Both `gptq_v2` and `gptq_p` skip the legacy v1 zero-point correction; other continuous GPTQ layouts use it. Preserve the original metadata rather than relabeling the checkpoint. See the [checkpoint dequantizer](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/utils/model_dequant.py).

Dense conversion checks top-level `dtype`, then legacy `torch_dtype`, then the same keys in nested `text_config`, accepting FP16, BF16, and FP32 (including `"torch."`-prefixed names). It defaults to BF16 only if none declares a supported floating dtype. Pass `target_dtype` to override that choice. This checkpoint conversion is separate from the in-memory dequantization helpers, which preserve each replaced layer's device.

Dense HF export raises `NotImplementedError` before creating the output directory for methods that lack a dense decoder, including `llvq`, `gguf`/`gptqmodel_gguf`, `tetra`, `fitq`, `exl3`, and `tt_blockfloat`. Use a supported quantized backend to load those checkpoints. [Format detection source](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/utils/model_dequant.py)

<!-- workflow:start -->
## Workflow at a glance

![Portable artifacts and runtime layouts. A format label, tensor layout and executable backend must agree.](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/checkpoint-formats-and-compatibility.svg)

**Reading the diagram:** Loading and saving are independent concerns. Runtime repacking does not relabel a checkpoint or universally convert method families.

<details>
<summary>Text version of the workflow</summary>

- **Load for inference:** Read metadata → Validate a backend → Load packed tensors → Initialize and run.
- **Save for distribution:** Checkpoint-facing model → Write tensors and config → Compatible reader.

</details>

[Open full-size SVG](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/checkpoint-formats-and-compatibility.svg)
<!-- workflow:end -->

## 🔬 Go deeper

The tables below describe byte/layout contracts, not a universal conversion graph. Preserve metadata together with tensor bytes and validate a fresh reload before distributing a migrated checkpoint.

### Concepts: three independent contracts

| Contract | Example | Meaning |
| --- | --- | --- |
| Quantization algorithm | `METHOD.GPTQ`, `METHOD.AWQ`, `METHOD.PARO` | How codes, scales, and auxiliary state are obtained. |
| Checkpoint layout | `FORMAT.GPTQ`, `FORMAT.GPTQ_P`, `FORMAT.GEMM` | How those codes and auxiliary tensors are serialized. |
| Inference backend | `BACKEND.MARLIN`, `BACKEND.MLX` | How a compatible checkpoint is executed, sometimes after a runtime repack. |

Marlin inference can consume ordinary GPTQ weights; it does not require producing `format="marlin"`. A backend's private, post-initialization buffer ABI is not automatically a portable checkpoint format. Conversely, equal tensor names do not imply equal layouts: GPTQ and AWQ GEMM both use qweight/qzeros/scales but pack different axes and code orders.

GPT-QModel's GGUF-family **safetensors checkpoint** stores GGML block bytes in `qweight`. [Single-file GGUF packaging](GGUF#export-a-standalone-gguf-file-for-llamacpp) combines those packed rows with the headers, tensor names, and metadata that llama.cpp expects.

### Every FORMAT value

The following names and values are the complete enum in `gptqmodel/quantization/config.py`.

| Member / serialized family | Producing method / lifecycle | Storage contract | Consumers and portability |
| --- | --- | --- | --- |
| `MXFP4_MACAQ` / `mxfp4_macaq` | MacaqConfig, calibrated | E2M1 `W_packed`, E8M0 `W_scales`, enabled `pre_scale` and/or `BH`, optional bias | MACAQ_TORCH, MACAQ_TRITON, and native MLX. Not interchangeable with generic or GGUF MXFP4; see [MACaQ](MACaQ). |
| `MXFP4` / `mxfp4` with `method="macaq"` | MacaqConfig with both transforms disabled | `W_packed`, `W_scales`, optional bias | Same MACaQ backends; transform-free W4A16 transfers to stock MLX. Bare `format="mxfp4"` resolves to GGUF. |
| `GPTQ` / `gptq` | GPTQ; RTN can export it | Continuous GPTQ code stream; legacy v1 qzeros convention | Broadest GPTQ interchange target. Many GPTQ kernels; selected external GPTQ loaders when contract matches. |
| `GPTQ_V2` / `gptq_v2` | GPTQ; RTN | Same continuous weight packing; corrected true-zero qzeros | GPT-QModel >=0.9.0; do not assume AutoGPTQ accepts it. |
| `GPTQ_P` / `gptq_p` | GPTQ; RTN; automatic for GPTQ 5/6/7-bit | Word-aligned split bit planes; true-zero semantics | Planar-aware Torch/MLX consumers in this revision; not legacy GPTQ interchange. |
| `GGUF` / `gguf` | GGUF weight-only config | GGUF subtype-specific block bytes in uint8 qweight, or native GGUF input | GGUF Torch/C++/CUDA/Triton/MLX paths with different subtype coverage; native GGUF architecture profiles are separately gated. |
| `FP8` / `fp8` | Existing FP8 checkpoint (load-only) | float8 weights plus layout-specific scales | `FP8_TORCH` for compatible layouts; no MLX backend |
| `NVFP4` / `nvfp4` | `QuantizeConfig(method="nvfp4")`, calibrated | `weight`: `uint8[O,I/2]` E2M1 nibbles, low nibble first. `weight_scale`: `uint8[O,I/16]` E4M3 code bytes. `weight_scale_2`: finite, strictly positive scalar FP32 multiplier. `O` and `I` are the output and input widths. | `GPTQModel.load()` with `NVFP4_TORCH` on CPU, CUDA, or ROCm. See [NVFP4 quantization](FP8-and-NVFP4#nvfp4-weight-only-quantization). |
| `NF12` / `nf12` | NF12Config, calibration-free | `nf12_packed` uint8 matrix, int16 escape groups, uint8 exponent base | NF12Linear: optional NVIDIA CUDA or RDNA4 HIP acceleration, otherwise Torch decode/matmul; native MLX transfer also supported. BF16-lossless tiled layout. |
| `CPTC` / `cptc` | CPTCConfig, direct packing or YAQA calibration | `cptc_packed`, `cptc_table`, `cptc_coeffs`, optional bias and YAQA signs. E2M5 also stores block scales or an in-stream scale anchor. | `GPTQModel.load` only. See [CPTC layout](CPTC#encoding-and-checkpoint-layout). |
| `TT_BLOCKFLOAT` / `tt_blockfloat` | `METHOD.TT_BLOCKFLOAT` (`tt-blockfloat`); dedicated grid-aware conversion script | Packed uint8 `codes`, int8 `exponents` per 16 values, int64 `code_shape`; safetensors shards/index | `TTBlockfloatLinear`/embedding/tied head via the special loader; eligible CUDA/HIP emulation or portable Torch. Distinct from packed GPTQ and GPTQ-to-bf8 runtime conversion. See [Tenstorrent](Tenstorrent). |
| `BITSANDBYTES` / `bitsandbytes` | BitsAndBytes weight-only config | Packed 4-bit codebook + quant state, or int8 row-scaled weight | BitsAndBytes runtime and MLX reader; not automatically the standard HF BitsAndBytes saved schema. |
| `MARLIN` / `marlin` | Historical GPTQ/AWQ layout token | Family-sensitive Marlin loading contract; runtime tile repack | Matching GPTQ/AWQ Marlin backend, or MLX. New quantization to this token is rejected. |
| `BITBLAS` / `bitblas` | Config accepts GPTQ/AWQ export; runtime conversion utilities | BitBLAS-transformed/compressed weights, output-major scales, compressed optional zeros | Matching BitBLAS backend or MLX path. Preserve original method and actual buffer layout. |
| `QQQ` / `qqq` | QQQ | QQQ B tile weights, channel/group scales | QQQ native, QQQ Torch, MLX; not ordinary GPTQ. |
| `SINQ` / `sinq` | `SINQConfig` | GPTQ-shaped packing plus `sinq_scale`. NF3/NF4 also require `sinq_zero`. | GPT-QModel's `GPTQ_TORCH` backend. Saved `quant_method` is `gptqmodel_sinq`. |
| `EXL3` / `exl3` | EXL3 | Trellis/codebook data and Hadamard/scale side tensors | Special EXL3 loader/backend path; MLX EXL3 support is outside the normal qlinear registry. |
| `VPTQ` / `vptq` | VPTQ | Centroids, optional residual/outlier codebooks, packed indices and optional normalization/permutation | VPTQ Torch and CUDA; not scalar GPTQ codes. |
| `LLVQ` / `llvq` | `LLVQConfig`, calibrated | Six-byte `shell_codes`, row scales, gain centroids, rotation state, and a dense tail when needed | `LLVQ_TORCH` on CPU, NVIDIA CUDA, or AMD ROCm. See [LLVQ checkpoint and inference](LLVQ#checkpoint-and-inference). |
| `TETRA` / `tetra` | `TetraConfig` | Six-byte codes for 24-weight blocks, row scales, gain centroids, rotation state, and an optional dense tail | `TETRA_TORCH` and opt-in `TETRA_TRITON` read the same checkpoint. See [Tetra checkpoint and inference](Tetra#checkpoint-and-inference). |
| `FTQ` / `ftq` | `FTQConfig`, weight-only | `ftq_payload`, `ftq_scales`, `ftq_signs_in` and optional bias | [FTQ model reload](FTQ) |
| `FITQ` / `fitq` | `FITQConfig`, calibrated | INT32 trellis streams, FP16 row-scale bit patterns, packed rotation signs, and code metadata | `GPTQModel.load()` with `FITQ_CPU` on CPU, `FITQ_CUDA` on supported GPUs, `FITQ_TORCH` for portable execution, or `MLX` on compatible Apple Silicon models. See [FITQ checkpoint layout](FITQ#checkpoint-layout). |
| `TWLA` / `twla` | `TWLAConfig` | INT32 packed ternary lanes, FP16 group scales and shifts, group indices, rotation factors, and activation settings | `TWLA_TORCH`. See [TWLA checkpoint and inference](TWLA#checkpoint-and-inference). |
| `GEMM` / `gemm` | AWQ; RTN can target AWQ packing | Output-axis-packed AWQ qweight/qzeros, group-major scales | Native/portable AWQ GEMM consumers and runtime repackers; common AutoAWQ-style layout. |
| `GEMV` / `gemv` | AWQ; RTN | Input-axis-packed, output-major AWQ weights, padded scale/zero groups | AWQ GEMV and MLX; not interchangeable with GEMM by transpose alone. |
| `GEMV_FAST` / `gemv_fast` | AWQ; RTN | Interleaved int16 packed weights; FP16 scale/zero grids | Native CUDA, portable `AWQ_TORCH`, and MLX readers. |
| `LLM_AWQ` / `llm-awq` | AWQ; RTN | LLM-AWQ GEMV_FAST-family packing, scaled zeros naming convention | Native CUDA, portable `AWQ_TORCH`, and MLX readers. The producer backend tag is detected during config reading. |
| `PARO` / `paro` | `METHOD.PARO` | AWQ GEMM-like codes plus learned rotations/pairs/channel scales | Paro native/Triton/MLX; dropping auxiliary state changes the model. |

For GGUF, FP8 and BitsAndBytes, the config's **public `format` field is a subtype**, e.g. q_k_m, float8_e4m3fn, or nf4. `resolve_quant_format(format, method)` returns the family enum used for backend selection. `FORMAT("nf4")` is not a valid substitute for that resolver.

### Tensor layouts in detail

Native Tenstorrent block-float checkpoints declare `quantization_config.quant_method="tt-blockfloat"` in `config.json` and store 4/8-bit codes at their packed density, with one signed exponent per 16 values along `block_axis`. If the axis is absent, the layout defaults to `in` with shape `[out_features, in_features]`. With `block_axis="out"`, the stored matrix and `code_shape` use the transposed orientation `[in_features, out_features]`. Axis and stored geometry are validated together. Mixed `bits_per_layer` and an 8-bit embedding/head can be recorded independently of decoder precision. To create this vendor-specific encoding, use `scripts/tt_quantize_blockfloat.py` with the dense source and calibration. The dedicated safetensors loader reads these checkpoints.

The CUDA/HIP extensions read in-axis block-16 storage. On NVIDIA SM80+, Triton also reads out-axis block-16 storage for eligible linears and tied output heads. Out-axis embedding lookup uses Torch. The native `TTLlama` path on TTNN requires the out-axis layout. See [Tenstorrent](Tenstorrent) for loader and dispatch details.

For GPTQ **3-bit** packing, both `in_features` and `out_features` must be divisible by 32. The 10-1-10-1-10 continuous words and planar split planes cannot represent a partial trailing block. Backend validation rejects misalignment before calibration; GPU/original packers also raise rather than silently truncating qzeros. No automatic padding is added by this fix. See the [3-bit packing contract](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/docs/3bit-zero-point-packing.md).

Notation: K is in_features, N is out_features, G is the number of quantization groups, b is bits, and W is the integer packing-word width. Shapes below describe aligned/default contracts; kernel padding or a specialized format can impose stricter constraints.

#### GPTQ and GPTQ_V2

| Tensor | Typical int32 aligned shape | Role |
| --- | --- | --- |
| qweight | `[K*b/32, N]` | Codes packed down input-channel rows; continuous b-bit stream. |
| qzeros | `[G, N*b/32]` | Group zero points packed along output channels. |
| scales | `[G, N]` | Floating-point dequantization scales. |
| g_idx | `[K]`, int32 | Input-channel-to-group mapping; important for activation ordering. |
| bias | `[N]`, optional | Dense bias. |

Classic continuous widths are 2,3,4,8. Three-bit codes cross word boundaries; decoding must stitch split fields. It is not equivalent to using `32 // 3` complete codes per word. Config accepts other integer storage word dtypes but kernel support and special INT3 handling are narrower; int32 is the portable default here.

Logical reconstruction is `scale[group, output] * (code - zero[group, output])`. `gptq` (v1) stores the historical zero-point-minus-one representation; readers apply its correction before using kernels that require v2. GPTQ_V2 stores actual zero points. `REQUIRES_FORMAT_V2` determines whether load-time conversion is necessary for a selected kernel.

When loading 2-, 4-, or 8-bit GPTQ layers with `sym=True` and standard packed integer `qzeros` buffers, GPT-QModel checks the real lanes in every group. If any differs from the symmetric midpoint `2 ** (bits - 1)` in the resolved layout, it fills the buffer with the layout's midpoint word. This covers tables with varying zero points and makes portable decoders agree with Marlin's implicit symmetric midpoint. A checkpoint that relies on per-group zero points must declare `sym=False`. [GPTQ load normalization](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/utils/model.py)

`MIN_VERSION_WITH_V2 = "0.9.0"`. Saving GPTQ_V2 emits a warning naming this minimum GPT-QModel version. The v1↔v2 conversion is a zero-point convention change, not calibration/requantization, but asymmetric extrema can underflow/overflow under the historical v1 encoding. The conversion helpers shift each packed field individually for 2/4/8 bits (and int32 INT3); a whole-word ±1 would borrow or carry across field boundaries and corrupt edge zero points. Do not promise lossless symmetric/asymmetric interchange indiscriminately.

#### GPTQ_P: planar GPTQ

`gptq_p` retains qweight/qzeros/scales/g_idx names but splits codes into planes whose widths divide 32. Every block of **32 logical codes** uses b adjacent int32 words, low planes first. Inside each plane, fields are packed least-significant-first. Weight packing follows rows and zero packing follows columns.

| b | Planes | Reconstruction |
| --- | --- | --- |
| 2 | 2 | single plane |
| 3 | 2 + 1 | lo OR (hi << 2) |
| 4 | 4 | single plane |
| 5 | 4 + 1 | lo OR (hi << 4) |
| 6 | 4 + 2 | lo OR (hi << 4) |
| 7 | 4 + 2 + 1 | lo OR (mid << 4) OR (hi << 6) |
| 8 | 8 | single plane |

Planar zeros always use v2 semantics. They never undergo a v1 +1 correction. Packed dimensions must be divisible by 32 and words must be int32; misaligned embeddings/vocabularies are a known limitation. At 2/4/8 bits the plane words are identical to the continuous representation, but this is **not** permission to relabel v1 zeros. At 3 bits the packing changes. Five/six/seven-bit configs automatically route GPTQ/GPTQ_V2 to planar, even when only a dynamic layer needs those widths.

`planar_unpack_rows` decodes directly into the full INT32 result. It limits temporary storage by processing 32-row blocks in tiles targeting 8 MiB of output per tile, with a minimum of one block. Allow memory for the full unpacked matrix as well as the tile. [Planar unpacking](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/utils/planar_packing.py)

Use a declared GPTQ_P consumer, rather than assuming a CUDA backend that accepts GPTQ_V2 also understands planes. The source design note describes GPU-native planar kernels as a later phase; current portable execution must be selected according to the actual registry.

Loading a markerless `gptq_p` checkpoint preserves its stored zero-point words and establishes logical layout `2` for subsequent raw `state_dict()` copies. The native loader records that convention; it does not make planar packing interchangeable with continuous GPTQ_V2.

#### AWQ GEMM

| Tensor | Default 4-bit/int32 contract | Role |
| --- | --- | --- |
| qweight | `[K, N/8]` | Codes packed along outputs, including the AWQ code-order permutation. |
| qzeros | `[G, N/8]` | True AWQ zero points with matching output-axis packing. |
| scales | `[G, N]` | Group-major FP16 scales (runtime may normalize dtype). |
| bias | `[N]`, optional | Dense bias. |

AWQ serializes `zero_point: true` to advertise stored zero points and writes `sym` separately. The `version` field is the historical AWQ layout alias. The portable AwqTorchLinear advertises broader bit widths than the native four-bit GEMM extension. Check external AutoAWQ readers for width and layout support. See [AWQ saved formats](AWQ#saved-formats-and-packing).

#### AWQ GEMV

GEMV stores qweight as `[N, K/(W/b)]`; codes run along inputs, not outputs. qzeros is `[N, Z]` in the packing dtype and scales is `[N, Z*(W/b)]` in FP16, where `Z = calculate_zeros_width(K, group_size)` includes padding. Its packer pads group slots before packing. Standard runtime declares four-bit, int32 storage. `BACKEND.AWQ_GEMV_TRITON` reads this same packing on Linux CUDA/ROCm with FP16 compute, normalized group sizes 64/128, and output width divisible by 8 (no auto-padding). It is explicit-only; AUTO keeps its native CUDA policy and ROCm rejection. It does not accept GEMV_FAST/LLM_AWQ layouts. This is a distinct tensor contract, not merely a selection of the GEMM kernel for small batches.

#### AWQ GEMV_FAST and LLM_AWQ

GEMV_FAST's `pack_intweight(unpacked_qweight, interleave, kstride)` permutes 32-code input blocks, reorders eight-code groups as 0,2,4,6,1,3,5,7, interleaves four output rows, and packs four nibbles into int16 words. With `interleave=4`, qweight is `[N/4, K]` for four-bit weights. The scale and zero grids are FP16 and have padded group extent derived from `calculate_zeros_width`, not packed GPTQ integer zeros.

LLM_AWQ uses this packing family but distinguishes the scaled-zero tensor naming/handling from ordinary GEMV_FAST. `backend="llm-awq"` in an external AWQ config forces method AWQ, format LLM_AWQ and pack_dtype int16 during import. This `backend` field is the AWQ packing-producer tag, **not** GPT-QModel's BACKEND enum. Do not discard it before detecting the layout. See [AWQ](AWQ).

#### MARLIN

The enum retains historical loading compatibility. The current GPTQ Marlin class allocates checkpoint-facing qweight, g_idx, scales and qzeros parameters, then `post_init()` repacks/reorders them for Marlin tiles, permutations and workspace. The AWQ counterpart starts from AWQ-facing data and uses its own conversion. Treat serialized family and post-init kernel ABI separately; dumping post-init buffers under an unchanged GPTQ/AWQ label is not portable checkpoint creation.

The loader forces `FORMAT.MARLIN` to `BACKEND.MARLIN` when AUTO is used; method/format select the GPTQ or AWQ sub-kernel. Other explicit CUDA backends are rejected. MLX is a separate allowed transcode path. New `quantize()` calls reject MARLIN format entirely and instruct callers to use GPTQ layout with Marlin inference.

The GPTQ and AWQ Marlin CUDA paths both require NVIDIA compute capability **8.0 or newer**. Shape, group size, and alignment limits apply, including restrictions for activation ordering and padded tiles.

#### BITBLAS

BitBLAS does not preserve standard GPTQ qweight dimensions internally. Its weight transform determines `retrieve_weight_shape()` and a compressed storage dtype (usually int8). Scales are output-major `[N,G]`, in compute dtype. If needed, qzeros is `[G, N*b/storage_bits]` in that compressed dtype, otherwise an empty buffer. A `zeros` attribute aliases qzeros; it is not an extra independent tensor.

`prepare_model_for_bitblas_load()` distinguishes an already-BitBLAS serialized checkpoint from standard GPTQ/AWQ tensors requiring a repack. `convert_to_bitblas(..., repack=True)` calls the appropriate family converter; `repack=False` creates the native layout for direct loading. `repack_from_gptq` and `repack_from_awq` handle their different code axes and zero conventions. Do not take a GPTQ qzeros int32 tensor and reinterpret it as BitBLAS compressed zeros.

CUDA BitBLAS depends on a compatible BitBLAS/TVM installation and a supported NVIDIA device; the registry is CUDA-only for these kernels. MLX's separate reader does not import the CUDA runtime. The config helper's unambiguous BITBLAS export-family map is GPTQ; callers manipulating AWQ/BitBLAS artifacts must preserve and verify the method field and actual tensor contract instead of inferring family solely from the token.

For a serialized `FORMAT.BITBLAS` checkpoint, the local loader resolves `AUTO` to the matching `GPTQ_BITBLAS` or `AWQ_BITBLAS` backend and rejects mismatched explicit local backends. MLX is a separate allowed conversion route, not a generic exception to layout checks. See [format-specific loader branches](Inference-Backends#format-specific-loader-branches).

#### QQQ

| Tensor | Shape / dtype | Role |
| --- | --- | --- |
| B | `[K/16, N*16/8]`, int32 | Permuted/tiled packed four-bit weights. |
| s_channel | `[1,N]`, float32 | Per-output-channel scale. |
| s_group | `[K/group_size,N]`, float16, or `[0]` for a single whole-row group | Groupwise scale relative to channel scale. Saving includes the empty buffer. Loading permits omission when the layer expects it to be empty. |
| bias | `[N]`, optional float16 | Dense bias. |

Workspace and reduction buffers are nonpersistent. QQQ packs four-bit weights in `B` and has no GPTQ `g_idx` activation-order buffer. For per-channel checkpoints (`group_size=-1`), the reader normalizes a legacy `desc_act=True` flag to `False`. Grouped checkpoints require `desc_act=False`. `QQQConfig.to_dict()` adds `wbits` alongside `bits` for vLLM's QQQ loader. Native QQQ declares CUDA and ROCm devices. QQQ Torch is portable, and MLX has a dedicated reader. See [QQQ](QQQ).

#### SINQ

SINQ uses GPTQ-shaped `qweight`, `qzeros`, `scales`, and `g_idx`, plus a required `sinq_scale` tensor with positive finite values. By default it has shape `[in_features]`. With `tiling_mode="2d"`, it has shape `[ceil(out_features / tile_size), in_features]` and supplies a different column-scale row for each output-row block. The tile size is `group_size`, or `in_features` when `group_size=-1`. The packer writes it as FP32 and the reader also accepts FP16 or BF16. Uniform checkpoints use logical zero points. NF3/NF4 checkpoints look up the packed indices in the declared codebook and use the continuous `sinq_zero` shifts. Both paths apply the stored group scale and input-column `sinq_scale`. The saved config identifies `GPTQModel.load` under `gptqmodel.load_with`. See [SINQ checkpoint compatibility](SINQ#checkpoint-layout-and-compatibility).

#### EXL3

The EXL3 module wrapper persists a subset of `trellis`, `suh`, `svh`, `su`, `sv`, `bias`, `mcg`, `mul1`, `q4nx`, and `r4nx`, depending on the quantized layer. The configuration records `tensor_storage[module_name].stored_tensors`, including each qualified tensor name, shape and torch_dtype, plus quant_format, bits_per_weight and optional codebook multiplier values. The writer rebuilds this metadata from actual modules before saving.

With `3inst`, `mcg`, or `mul1`, each module can use integer rates 1–8. The `mul1` half-bit rates of 1.5, 2.5, and 3.5 store 24, 40, and 56 int16 words per 16 × 16 tile, respectively. Q4NX uses 40, 48, and 56 words at 2.5, 3, and 3.5 bits per weight. R4NX uses those same widths and adds a 64-word tile at 4 bits per weight. Each has a distinct decoder selected by its marker. Preserve the trellis, codebook marker and transformation/scale tensors together. The native CUDA and portable Torch readers support Q4NX, R4NX, and half-bit `mul1`. The MLX reader supports integer rates with `3inst`, `mcg`, and `mul1`. See [EXL3](EXL3).

#### VPTQ

| Persistent item | Contract |
| --- | --- |
| centroids.weight | Main codebook embedding: `[group_num, num_centroids*vector_len]`. |
| res_centroids.weight | Optional residual codebook of the same vector orientation. |
| outlier_centroids.weight | Optional outlier codebook. |
| indices | int32 `[group_num, num_indices, packed_words]`, packing main/residual codebook indices. |
| outlier_indices | Optional int32 outlier index stream. |
| weight_scale / weight_bias | Optional normalization state, sized by norm_dim. |
| perm | Optional persistent input-channel permutation; inverse_perm is reconstructed/nonpersistent. |
| bias | Optional dense layer bias. |

Bits is a **derived nominal index budget per weight**, not the full checkpoint size or a GPTQ scalar code width. Default 4096 main +16 residual centroids and vector length 8 produce nominal 2 BPW. Codebook storage adds overhead. Main/residual indices total at most 32 bits. Config does not support nonempty per-layer override dictionaries. Portable Torch and CUDA VPTQ consumers share this contract; hardware/dependency checks are separate. See [VPTQ](VPTQ).

#### FP8

`weight` is `[N,K]` in the selected Torch float8 dtype. `weight_scale_inv` is FP32: scalar for tensor scaling, `[N]` for row scaling, or `[N/block_rows,K/block_cols]` for block scaling. Optional bias remains dense. Block dimensions must divide the matrix shape in the quantizer.

For compatible FP8 loads, `weight_scale_inv` can hold either convention. `weight_scale_semantics="multiplier"` (the default when absent) multiplies the decoded weights by the scale; explicit `"inverse"` divides. Do not relabel tensors without matching their arithmetic. See [FP8 loading semantics](FP8-and-NVFP4#fp8-forward-wrapper-and-scale-conversion).

The load config recognizes E4M3FN, E5M2, FNUZ variants, and E8M0FNU when Torch exposes the dtype. Stored FP8 does not imply native FP8 arithmetic. The Torch implementation has fallbacks and does not declare NPU support. GPTQ W4A FP8/NVFP4 streams still store INT4 weights.

#### NF12

For lossless 12-bit BF16 storage rather than a 4-bit codebook, see [NF12](NF12). Its checkpoint keys are `nf12_packed`, `nf12_escapes`, and `nf12_exp_base`, not GPTQ/AWQ tensors or the old development key `nf12_ad_packed`. CUDA and HIP use identical packed bytes; escape-table size is variable and adds to the nominal 12-bit payload.

#### BitsAndBytes

| Precision | Persistent layout |
| --- | --- |
| 4-bit FP4/NF4 | Packed uint8 weight plus mapped QuantState tensors: weight_absmax, weight_quant_map, weight_quant_state, and nested statistics fields when enabled. The packed state identifies fp4/nf4 and shape/block information. |
| 8-bit | int8 weight `[N,K]` plus float32 weight_scb `[N]`; optional dense bias. |

`_packed_state_key_to_buffer_name()` maps bitsandbytes' dotted QuantState names into module buffer names; `_quant_state_payload()` reverses the representation for runtime reconstruction. This mapping is why an arbitrary HF bitsandbytes artifact is not automatically byte-for-byte interchangeable. Four-bit block size and double-statistics compression must agree with the serialized state. The runtime validator requires bitsandbytes **>=0.49.0**, whereas the `bitsandbytes` package extra requests **>=0.50.2** in this revision. Native support is declared CPU/CUDA, with a separate MLX packed reader. See [BitsAndBytes](BitsAndBytes).

#### GGUF-family SafeTensors and native GGUF

GPT-QModel's GGUF linear stores subtype-specific block bytes as **uint8 qweight `[N, bytes_per_row]`**, padding K to the encoding's block size. Each block embeds its own scales, signs/high bits/codebook information according to the GGUF subtype; this is not a separate GPTQ qzeros/scales representation. Bits and public format reconstruct the combined GGUFBits alias. Optional dense bias retains its source dtype during packing; load slots start in FP32, and the shared loader preserves FP32 bias for FP16/BF16 model loads. See [GGUF arithmetic](GGUF#torch-execution).

Native `.gguf` input has GGUF architecture/tensor metadata instead. The loader detects a direct file or a directory/repository containing exactly one GGUF and no dense weight files, then dispatches an architecture/subtype-appropriate path. Pass the selected file as `model_id_or_path`. The public API rejects a caller-supplied `gguf_file`.

GPT-QModel uses its bundled dense loader for the [supported GGUF architectures](GGUF#load-a-gguf-file). The config reader also recognizes `gemma4`, `t5`, `umt5` and `t5encoder`, but the dense quantizer raises `NotImplementedError` for these architectures. An unknown or missing `general.architecture` stops config discovery with `ValueError`. See [GGUF import paths](GGUF#packed-native-import-versus-dense-hf-import).

<a id="paroquant"></a>
#### PARO

Paro builds on AWQ GEMM-like scalar packing but additionally saves `theta`, `pairs`, and `channel_scales` for its learned rotations and per-channel scaling. `krot` defines rotation stages. Its native/Triton/MLX consumers apply this auxiliary state; treating qweight/qzeros/scales alone as a normal AWQ artifact drops part of the computation. The format is fixed to paro, and the algorithm enum member is METHOD.PARO. See [Paro](ParoQuant).

#### MACaQ MXFP4

`W_packed` stores two E2M1 nibbles per byte and `W_scales` one E8M0 byte per 32 weights. The native `mxfp4_macaq` layout adds diagonal `pre_scale` for `pre_mode="balance"` and block-Hadamard `BH` for `rotation="hadamard"`; disabled transforms have no saved buffer. Config records `activation_precision` (`w4a4` or `w4a16`). When the base settings and all non-excluded dynamic overrides disable both transforms, the config selects `mxfp4` while retaining `method="macaq"`. Bare `mxfp4` without that method remains a GGUF hint. MLX preserves codes/scales and repacks nibbles into uint32 words; transform-free W4A16 uses a stock MLX quantized layer. See [MACaQ storage](MACaQ#backends-and-packed-storage).

### Numerical boundaries during packing

GPTQ-family `pack_block()`, `pack_original()`, and `pack_gpu()` require finite, strictly positive scales and integer zero points in `[0, (1 << bits) - 1]`. A scale must also survive FP16 storage without overflowing or rounding to zero. These checks raise `ValueError` before the packer replaces any buffers, so callers can correct the inputs and retry. [Affine and storage validation](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/nn_modules/qlinear/__init__.py)

Packing is not just integer bit manipulation: affine weight/scale/zero arithmetic can overflow in FP16 before a representable code is produced. Current GPTQ/AWQ packers widen relevant intermediates to FP32 and saturate rounded codes to their legal range before packing. QQQ channelwise INT4 saturates to **[-8, 7]**, distinct from grouped biased unsigned codes. Its channel-scale division also runs in FP32 to avoid losing small scales to FP16 underflow. These are numerical fixes, not new format tokens or configuration options.

The default model packer uses `PackableQuantLinear.pack_block()`. If you call the optional CPU extension `pack_block_ext.pack_block_cpu()` directly, each `g_idx` entry must lie in `[-groups, groups - 1]`, where `groups` is the number of scale rows. Negative indices count from the end. The extension checks indices in INT64 and rejects values that would wrap into range in INT32. If `weight + zero * scale` overflows FP32, it recomputes the sum and division in FP64 before rounding and clamping the code. [CPU packing](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/docs/cpu-block-packing.md) · [Native extension](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel_ext/pack_block_cpu.cpp)

For 8-bit asymmetric GPTQ and RTN with BF16 source weights, the quantizer retains the FP32 reconstruction for packing while keeping the module weights in BF16. This preserves integer codes that would otherwise round to adjacent values when recovered from BF16. [Code recovery precision](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/quantization/quantizer.py)

BitBLAS GPTQ zero-point unpacking uses the actual `(1 << bits) - 1` mask for **2/4/8-bit** fields and a wider integer temporary for 8-bit values above 127. Repacking bounds v1-corrected zero codes before compression so a negative offset cannot sign-extend into neighboring fields. The checkpoint's v1/v2 zero-point convention still matters; do not relabel its format to avoid conversion.

Backends that store floating affine offsets use `utils/packing_math.py::scaled_zero_offset()` to form `-scale * zero` in FP32 and then check the stored dtype. An offset that is non-finite in that dtype raises `ValueError` instead of silently writing infinity. Use a wider supported compute dtype or a backend that stores integer zeros; GEMV_FAST/LLM_AWQ offsets are fixed FP16, so changing only the caller's dtype does not widen that layout.

GGUF MXFP4 export clamps E8M0 scale exponents to **0–254** rather than wrapping negative exponents or emitting reserved code 255; the native MLX path also handles subnormal comparisons explicitly. Previously packed tensors are not repaired by this encoder fix.

### Backend compatibility

Support is discovered from each kernel's `SUPPORTS_METHODS`, `SUPPORTS_FORMATS` and `SUPPORTS_BACKENDS`, then validated for bits, group size, dtype, shape, device, dependencies, sharding and dynamic overrides. AUTO uses declared priority, not a fresh benchmark. EXL3 uses a separate path. The following source-declaration inventory is included to make family/layout differences explicit; an entry is not a promise that validation succeeds for every member of the family.

In the table, backend/method/format names are enum member names. `ALL` means `DEVICE.ALL`, not a promise about optional native extensions. Files are relative to `gptqmodel/nn_modules/qlinear/`. These are layout declarations; priorities and non-layout feasibility constraints are intentionally not expanded here. TorchQuantEmbeddings uses the Torch GPTQ formats but is explicitly excluded from general backend selection.

| Backend(s) | Method | Accepted format(s) | Bits | Declared device(s) | Source file |
| --- | --- | --- | --- | --- | --- |
| ALLSPARK | GPTQ | GPTQ, GPTQ_V2 | 8 | CUDA, ROCM | allspark.py |
| ALLSPARK | AWQ | GEMM | 8 | CUDA, ROCM | allspark_awq.py |
| GPTQ_TORCH | GPTQ | GPTQ, GPTQ_V2, GPTQ_P | 2–8 | ALL | torch.py |
| GPTQ_TORCH_ATEN | GPTQ | GPTQ, GPTQ_V2 | 4 | CPU | torch_aten_kernel.py |
| GPTQ_TORCH_CPU_AVX512 | GPTQ | GPTQ, GPTQ_V2 | 4 | CPU | torch_cpu_avx512.py |
| GPTQ_TORCH_FUSED | GPTQ | GPTQ, GPTQ_V2 | 4 | CPU, XPU | torch_fused.py |
| GPTQ_TORCH_INT8 | GPTQ | GPTQ, GPTQ_V2 | 8 | CPU | torch_int8.py |
| GPTQ_TRITON | GPTQ | GPTQ, GPTQ_V2 | 2,4,8 | CUDA | tritonv2.py |
| GPTQ_EXLLAMA_V2 | GPTQ | GPTQ, GPTQ_V2 | 4 | CUDA | exllamav2.py |
| MARLIN | GPTQ | GPTQ, GPTQ_V2, MARLIN | 4,8 | CUDA | marlin.py |
| MACHETE | GPTQ | GPTQ | 4,8 | CUDA | machete.py |
| SWORDFISH | GPTQ | GPTQ | 4,8 | CUDA | swordfish.py |
| GPTQ_BITBLAS | GPTQ | BITBLAS, GPTQ, GPTQ_V2 | 2,4,8 | CUDA | bitblas.py (BITBLAS_SUPPORTED_BITS) |
| GPTQ_W4AFP8 | GPTQ | GPTQ, GPTQ_V2 | 4 | CUDA | w4a_floatx.py |
| GPTQ_W4A_NVFP4 | GPTQ | GPTQ, GPTQ_V2 | 4 | CUDA | w4a_nvfp4.py |
| AWQ_TORCH | AWQ | GEMM | 2–8 | ALL | torch_awq.py |
| AWQ_TORCH_ATEN | AWQ | GEMM | 4 | CPU | torch_aten_kernel_awq.py |
| AWQ_TORCH_CPU_AVX512 | AWQ | GEMM | 4 | CPU | torch_cpu_avx512_awq.py |
| AWQ_TORCH_FUSED | AWQ | GEMM | 4 | CPU, XPU | torch_fused_awq.py |
| AWQ_TORCH_INT8 | AWQ | GEMM | 4 | CPU | torch_int8_awq.py |
| AWQ_GEMM | AWQ | GEMM | 4 | CUDA | gemm_awq.py |
| AWQ_GEMM_TRITON | AWQ | GEMM | 4 | CUDA, ROCM | gemm_awq_triton.py |
| AWQ_GEMV | AWQ | GEMV | 4 | CUDA | gemv_awq.py |
| AWQ_GEMV_TRITON | AWQ | GEMV (explicit-only) | 4 | CUDA, ROCM | gemv_awq.py |
| AWQ_GEMV_FAST | AWQ | GEMV_FAST, LLM_AWQ (separate LLMAwqLinear) | 4 | CUDA | gemv_fast_awq.py |
| AWQ_TORCH | AWQ | GEMV_FAST, LLM_AWQ (separate portable readers) | 4 | CPU, CUDA, ROCM | gemv_fast_awq.py |
| AWQ_EXLLAMA_V2 | AWQ | GEMM | 4 | CUDA | exllamav2_awq.py |
| MARLIN | AWQ | GEMM, MARLIN | 4,8 | CUDA | marlin_awq.py |
| MACHETE | AWQ | GEMM, MARLIN | 4,8 | CUDA | machete_awq.py |
| SWORDFISH | AWQ | GEMM | 4 | CUDA | swordfish.py |
| AWQ_BITBLAS | AWQ | GEMM, BITBLAS | 4 | CUDA | bitblas_awq.py |
| QQQ | QQQ | QQQ | 4 | NVIDIA CUDA, FP16 or BF16 activations | qqq.py |
| QQQ_TORCH | QQQ | QQQ | 4 | ALL | qqq.py |
| VPTQ_TORCH | VPTQ | VPTQ | 1–8 | ALL | vptq_torch.py |
| VPTQ_CUDA | VPTQ | VPTQ | 1–8 (inherited) | CUDA | vptq_cuda.py |
| LLVQ_TORCH | LLVQ | LLVQ | 2 | CPU, NVIDIA CUDA, AMD ROCm | llvq_torch.py |
| TETRA_TORCH | TETRA | TETRA | 2 | CPU, CUDA, ROCM, XPU, NPU, MPS | tetra_torch.py |
| TETRA_TRITON | TETRA | TETRA | 2 | CUDA, ROCM | tetra_triton.py |
| FTQ, FTQ_TORCH | FTQ | FTQ | 1–8 in steps of 0.125 | CPU, CUDA, ROCM, XPU | ftq.py |
| FITQ_TORCH | FITQ | FITQ | 2, 2.5, 3, 3.5, 4, 5, 6 | CPU, CUDA, ROCM, XPU, MPS | fitq.py |
| FITQ_CPU | FITQ | FITQ | 2, 2.5, 3, 3.5, 4, 5, 6 | CPU with Torch fallback | fitq.py |
| FITQ_CUDA | FITQ | FITQ | 2, 2.5, 3, 3.5, 4, 5, 6 | Linux CUDA SM80+, ROCm `gfx1200`/`gfx1201` with Torch fallback | fitq.py |
| MLX | FITQ | FITQ | 2, 2.5, 3, 3.5, 4, 5, 6 | Apple Silicon Metal, tuned for M5 Ultra and M6. [Conversion limits](MLX-Apple-Silicon#conversion-lifecycle-and-fallback) | mlx.py, mlx_fitq.py |
| TWLA_TORCH | TWLA | TWLA | 2 | CPU, CUDA, ROCM | twla.py |
| PARO_CUDA | PARO | PARO | 4 | ALL | paro.py |
| PARO_TRITON | PARO | PARO | 4 | CUDA, ROCM | paro_triton.py |
| FP8_TORCH | FP8 | FP8 | 8 | CPU, CUDA, ROCM, XPU, MPS | fp8.py |
| NVFP4_TORCH | NVFP4 | NVFP4 | 4 | CPU, CUDA, ROCM | nvfp4.py |
| GPTQ_TORCH | SINQ | SINQ | 2/3/4/8 | CPU, CUDA, ROCM | sinq.py |
| BITSANDBYTES | BITSANDBYTES | BITSANDBYTES | 4,8 | CPU, CUDA, ROCM | bitsandbytes.py |
| GGUF_TORCH | GGUF | GGUF | 1,2,3,4,5,6,8 | ALL | gguf.py |
| GGUF_CPP_CPU | GGUF | GGUF | 1,2,3,4,5,6,8 | CPU | gguf_cpp.py |
| GGUF_CPP_CUDA | GGUF | GGUF | 1,2,3,4,5,6,8 | CUDA | gguf_cpp.py |
| GGUF_TRITON | GGUF | GGUF | 1,4,5,6 | CUDA, ROCM | gguf_triton.py |
| MACAQ_TORCH | MACAQ | MXFP4_MACAQ, MXFP4 | 4 | ALL | macaq.py |
| MACAQ_TRITON | MACAQ | MXFP4_MACAQ, MXFP4 | 4 | CUDA, ROCM (gfx1201) | macaq.py |
| MLX | GPTQ | GPTQ, GPTQ_V2, GPTQ_P | 2–8 | MPS | mlx.py / MlxQuantLinear |
| MLX | GPTQ | MARLIN | 4,8 | MPS | mlx.py / GPTQMarlinMlxQuantLinear |
| MLX | GPTQ | BITBLAS | 2,4,8 | MPS | mlx.py / GPTQBitBLASMlxQuantLinear |
| MLX | AWQ | GEMM | 2–8 | MPS | mlx.py / AwqMlxQuantLinear |
| MLX | AWQ | MARLIN | 4,8 | MPS | mlx.py / AWQMarlinMlxQuantLinear |
| MLX | AWQ | BITBLAS | 2–8 | MPS | mlx.py / AWQBitBLASMlxQuantLinear |
| MLX | AWQ | GEMV, GEMV_FAST, LLM_AWQ (distinct classes) | 4 | MPS | mlx.py |
| MLX | PARO | PARO | 4 | MPS | mlx.py / ParoMlxQuantLinear |
| MLX | QQQ | QQQ | 4 | MPS | mlx.py / QQQMlxQuantLinear |
| MLX | GGUF | GGUF | 1,2,4,5,6,8 | MPS | mlx.py / GGUFMlxQuantLinear |
| MLX | BITSANDBYTES | BITSANDBYTES | 4,8 | MPS | mlx.py / BitsAndBytesMlxQuantLinear |

CUDA in a declaration is not a synonym for ROCm: only kernels explicitly accepting ROCM (or a portable ALL implementation) should be considered. Marlin, Machete and CUDA-only native extensions have separate checks. MPS/MLX requires Apple Silicon and the optional MLX stack; an MPS family declaration alone does not install it. CPU-specialized kernels may require host ISA features. Consult [Kernel Backends Reference](Kernel-Backends-Reference) for full shape/hardware constraints, and probe the exact contract instead of copying another machine's AUTO choice.

### Quantization config files and field aliases

| Constant | Literal | Meaning |
| --- | --- | --- |
| QUANT_CONFIG_FILENAME | quantize_config.json | Canonical standalone config written by save_pretrained/save_quantized. |
| QUANT_CONFIG_FILENAME_COMPAT | [quantize_config.json, quant_config.json, config.json] | Local-reader priority. config.json uses its nested quantization_config object. |
| FORMAT_FIELD_CODE | format | Canonical layout/subtype. |
| FORMAT_FIELD_CHECKPOINT | checkpoint_format | Deprecated compatibility alias, still emitted. |
| METHOD_FIELD_CODE | method | Canonical algorithm/export-family field. |
| QUANT_METHOD_FIELD | quant_method | Deprecated compatibility alias, still emitted. |
| PACK_DTYPE_FIELD | pack_dtype | Word dtype name, e.g. int32, not activation dtype. |
| META_FIELD | meta | Quantizer provenance and auxiliary calibration/runtime controls. |
| FORMAT_FIELD_COMPAT_MARLIN | is_marlin_format | Deprecated: False is accepted/dropped; truthy values raise. Use an explicit format. |
| AWQ_PACKING_BACKEND_FIELD | backend | AWQ producer/packing tag, notably llm-awq; not BACKEND. |

Example excerpt (not the entire generated JSON):

```json
{
  "bits": 4,
  "group_size": 128,
  "desc_act": false,
  "sym": true,
  "method": "gptq",
  "quant_method": "gptq",
  "format": "gptq",
  "checkpoint_format": "gptq",
  "pack_dtype": "int32"
}
```

Other common output includes `dynamic`, `lm_head`, `activation`, `rotation`, and `meta` when applicable. None and empty mappings are omitted. The reader maps `w_bit` and `wbits` to `bits`, `q_group_size` to `group_size`, and AWQ `version` to `format`. It uses the negation of `zero_point` only when `sym` is absent. BitsAndBytes aliases map `bnb_quant_type`, `bnb_block_size`, and `bnb_compress_statistics` into `format`, `block_size`, and `compress_statistics`.

Constructor compatibility aliases include `quant_method`, `checkpoint_format`/`version`/`fmt`, `wbits`, and boolean `zero_point` (negated into `sym`). `is_marlin_format=False` is accepted/dropped; truthy values raise. Unknown constructor keys raise `TypeError` with a close-match hint, while known foreign-method fields warn and are ignored. Checkpoint JSON import remains lenient: it detects historical quant_method values marlin/bitblas as layout hints, repairs selected method/format combinations, and promotes supported meta controls. Missing sym defaults True with a warning where appropriate. Explicit format= conflicts with a serialized format or checkpoint_format.

Canonical `method` takes precedence over `quant_method` in both constructor kwargs and JSON import, independent of key order. `quant_method` describes the exported runtime family, so RTN exported as AWQ can intentionally carry `method="gptq"`, `quant_method="awq"`. Packed GGUF safetensors use `quant_method="gptqmodel_gguf"` with internal `method="gguf"`; this is intentionally distinct from Transformers' standalone-file `gguf` quantizer. An explicit `format` takes precedence over `checkpoint_format`. Other projects may read only an alias; keep the config files aligned with their actual consumer contracts.

### Hugging Face, Optimum and AutoGPTQ interoperability

ADMM-Q saves GPTQ-packed weights and exports `quant_method="gptq"` with the selected GPTQ layout. GPT-QModel retains `method="admmq"` and records solver settings under `meta` for config reload. Runtime compatibility depends on the saved layout and the consumer's usual GPTQ bit-width, shape, and device requirements. See [ADMM-Q usage](GPTQ#enable-admm-q).

GPT-QModel no longer quantizes weights to FP8. `GPTQModel.load()` accepts compatible `fp8` checkpoints and the older `gptqmodel_fp8` alias. The alias is read-only compatibility; re-serialized metadata uses `fp8`. Legacy inverse scales still need explicit `weight_scale_semantics="inverse"`. See [FP8 loading](FP8-and-NVFP4#load-and-select-a-backend).

#### Producer filters and loaded-checkpoint safety

GPTQ and ADMM-Q exports record the full names of quantized modules in `config.json` under `quantization_config.modules_in_block_to_quantize` when `dynamic` rules with `-:` exclusions or the definition's `:!` tags leave decoder linears dense. For example, the LFM3 definition keeps `self_attn.g_proj` dense. Optimum reads the names as a single nested group and uses them to select which modules to quantize. GPT-QModel accepts full module names and relative suffixes when matching an inclusion list.

The GPTQ and ADMM-Q writer also records `quantization_config.block_name_to_quantize` in `config.json` when a single declared decoder-block path exists in the model. This identifies the block container for Optimum. A re-save keeps an existing nonempty value. See the [checkpoint writer](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/models/writer.py).

Raw GPTQ state dicts carry a persistent scalar `qzeros_format` tensor: `1` means v1 zero-minus-one words, `2` means v2 logical-zero words, and `0` marks a kernel-private runtime layout that is not a checkpoint. The tensor survives safetensors transport and plain-dict copies, unlike Python `_metadata`. The GPT-QModel checkpoint writer and `save_pretrained()` on a Transformers bridge-loaded instance omit `*.qzeros_format` tensors. Checkpoint reload uses the saved `checkpoint_format` configuration. `load_state_dict()` converts checkpoint qzeros into the target runtime convention. Partial loads without qzeros leave that convention unchanged. Older checkpoints without this optional marker remain readable, including with strict loading. A fresh constructor's v1 placeholder is not an established layout: a kernel declaring `REQUIRES_FORMAT_V2` converts incoming marked v1 words to v2 on its first load, including plain-dict copies and `assign=True`. Explicitly established v1 layouts remain valid for conversion/export utilities. Never infer incoming word layout from the target alone. Named save paths retain the requested checkpoint convention.

The JSON reader imports `modules_to_not_convert` and `ignore` as dynamic exclusions. Optimum's `modules_in_block_to_quantize` is an inclusion list of module suffix groups. The native loader resolves released-name filters to the runtime weight owners before installing packed modules. Excluded or unlisted owners stay dense. A re-save of a selective GPTQ checkpoint preserves the resolved inclusion policy. [Released module policies](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/docs/checkpoint-interop.md#released-module-policies-on-the-native-loader)

For AWQ, model save resolves regex exclusions against the saved model and writes concrete dense module names to `modules_to_not_convert` in both `config.json` and `quantize_config.json`. This list also includes definition-owned base modules, such as a vision tower, when they contain dense linears and no quantized linears. External readers such as vLLM and SGLang match these names as substrings. GPT-QModel also saves the original `dynamic` rules.

Legacy 5.4.x `meta.gptaq` booleans load as off/None or an enabled `GPTAQConfig`, retaining numeric `gptaq_alpha` and a valid `gptaq_memory_device` when supplied. Boolean FOEM follows the same on/off normalization. For `lm_head=True`, an actually shared output-head tensor is rejected. The looper checks actual embedding/head parameter or materialized storage identity, then GPT-QModel's tied-parameter discovery. For a lazy/meta head, a missing checkpoint tensor also indicates tying; when that tensor exists, the load-time tie snapshot takes precedence over config-only fallback. Without a snapshot, fallback still requires the root `tie_word_embeddings=True` together with a declared tied-head key. CheckpointSource resolves the snapshot using agreement between wrapper and decoder configs plus checkpoint evidence, so a default flag cannot overwrite an independent VLM head. Saving a quantized head warns that plain Transformers loading may initialize a missing dense head incorrectly: use `GPTQModel.load` or a compatible runtime.

A loaded checkpoint remembers its original layout and packing settings. Changing only the format between `gptq` and `gptq_v2` converts individual zero-point fields without packed-word carry. Changing `bits`, `group_size`, `sym`, `desc_act`, or `pack_dtype` raises `ValueError` before writing, even when the format stays the same. Re-quantize from dense weights to change those fields or to switch to another packed layout. Runtime qzeros are tracked separately: fresh GPTQ packs are marked v2 (including after pageable staging), and GPTQ-v1 serialization writes a converted copy without mutating live inference weights. Save a quantized checkpoint through the GPT-QModel wrapper with `model.save()` or `model.save_quantized()`. Calling `model.save_pretrained()` on the quantized wrapper also delegates to GPT-QModel's checkpoint writer. See the [writer](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/models/writer.py). [Re-save layout checks](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/utils/model.py).

The live `qzeros_format` marker is updated with the actual word convention. Loading a marked state dict whose convention already matches is idempotent; markerless partial-shard loads recognize tensors sharing the module's live qzeros storage and do not convert those words again. For re-export, the writer seeds the CPU shell with the source checkpoint convention before loading shards and loads each tensor once. This also applies to `gptq_p`. The export shell uses the planar checkpoint’s true-zero convention, so re-saving preserves the packed `qzeros` words. Fresh packs record true-zero/v2 words for both GPTQ export targets, converting only the serialized copy when v1 is requested. Native W4A re-save excludes the deliberately omitted `qzeros_format` marker from its required checkpoint keys.

For GPTQ v1 INT3 checkpoints with int32 packing, GPT-QModel uses the oldest valid `gptqmodel:<version>` entry in `meta.quantizer` to recognize the pre-7.0.0 zero-point encoding. Loading a kernel that requires v2 restores the intended zero points before normal format conversion. Re-saving through GPT-QModel canonicalizes the zero-point words in the export, so the updated producer metadata matches the saved payload. Checkpoints with no matching pre-7.0 producer tag follow the ordinary GPTQ v1 path. [Producer detection](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/quantization/config.py) · [Loader conversion](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/utils/model.py) · [Writer](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/models/writer.py)

`load_state_dict(assign=True)` checks for a live-buffer refill before rebinding `qzeros`. When a v1/v2 conversion is required, it copies the assigned zero-point words before rewriting them and keeps its own layout marker, so the caller can reuse the same state dict without double-shifting its zero points. Matching marked/self loads remain idempotent.

The shared GPTQ packers (`pack_block`, `pack_gpu`, and `pack_original`) leave checkpoint buffers mutable even when called under `torch.inference_mode()`. A later `load_state_dict(assign=False)` can copy new packed values into the layer outside inference mode; it does not need `assign=True` just to replace inference tensors. See the [GPTQ packing and load hooks](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/nn_modules/qlinear/__init__.py).

When copying packed outputs back to the CPU, `pack_gpu` waits for the current CUDA stream. Unrelated streams on the same device can continue running.

For continuous 3-bit and planar layouts, `pack_gpu` packs all 32-input groups in each bounded block together instead of launching per group. It also packs 3-bit zero-point words across all output groups in one call. This reduces launch overhead without changing the saved words or the alignment rules.

Quantization-time file-backed modules store live `qzeros` words in their current layout. Export converts them to the checkpoint convention when required. See [completed-module offload](Memory-Offload-and-Multi-GPU#completed-module-disk-offload).

Some older GPTQ checkpoints store a truncated `qzeros` width when the output width is not a multiple of 32. On the standard continuous packed-buffer path, GPT-QModel can pad valid symmetric 2-, 4-, and 8-bit checkpoints when the layer is resident at load time. If repair fails on an offloaded layer, reload with `placement=` rules that keep the affected layer resident. A truncated asymmetric checkpoint must be re-quantized because it lacks the original tail zero points. [Checkpoint load and repair](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/utils/model.py)

For symmetric GPTQ with continuous 2-, 4-, or 8-bit packing, post-init can repair a uniformly incorrect packed midpoint. If v1-to-v2 conversion detects that a checkpoint labeled `gptq` already contains the uniform v2 midpoint, it preserves those logical words and reports the incorrect label. See [Hugging Face Integration](HuggingFace-Integration) for the repair and producer-metadata guidance.

Native `w4afp8` / `w4a_nvfp4` re-save also declares the **source** checkpoint qzero convention before loading raw words into the export shell. State loading normalizes once to the runtime convention; saving converts once to the requested GPTQ v1/v2 target. It does not apply an extra eager format shift between those steps, preventing an off-by-one zero point on both same-format and cross-format re-save. [W4A export source](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/models/writer.py).

GPTQ Marlin can sort and repack noncanonical `g_idx` for symmetric weights. For asymmetric weights, it requires no effective activation order and rejects a noncanonical stored index. If `desc_act=False` and the checkpoint omits `g_idx`, the canonical grouping initialized by the constructor is used. The GPTQ Marlin loader normalizes legacy GPTQ v1 zero points to the logical v2 convention before repacking the asymmetric zero-point table; symmetric kernels use implicit zero points. Non-monotonic AWQ group indices are rejected. Saving must preserve the caller's live model, kernel objects, devices and outputs. Quantized offload bundles are authoritative: CheckpointSource must not overwrite a packed buffer called `weight` with its original dense source. This covers FP8 and FP8-block payloads as well as integer kernels. See [checkpoint interop](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/docs/checkpoint-interop.md), [checkpoint compatibility](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/docs/checkpoint-compat.md), and [runtime qzeros](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/docs/gptq-qzero-runtime-layout.md).

Eight-bit AWQ uses GPT-QModel's natural lane order. AutoAWQ/vLLM `awq_marlin` expect an interleave and can decode it incorrectly; use `GPTQModel.load` for these artifacts or export four-bit AWQ for those consumers. The writer emits a compatibility warning.

There are three different questions: whether a library can parse metadata, whether it recognizes tensor packing, and whether it has a usable kernel on the target hardware. Passing the first does not establish the others.

| Artifact | Interoperability guidance |
| --- | --- |
| Conventional `gptq` v1, int32, standard 2/3/4/8-bit contract | Intended compatibility target for GPTQ/AutoGPTQ-style readers. Check their actual bit/group/desc_act/kernel restrictions; custom dynamic widths, adapters or model-specific modules can exceed them. |
| GPTQ_V2 | GPT-QModel minimum version is 0.9.0. Do not assume an older AutoGPTQ/Transformers integration recognizes or corrects its zeros. Use the explicit symmetric v2→v1 compatibility helper when applicable. |
| GPTQ_P | Requires explicit planar-aware loading. Neither legacy continuous-code readers nor a generic quant_method=gptq label establish support. |
| AWQ GEMM/GEMV/GEMV_FAST/LLM_AWQ | Match the external AWQ version and producer tag, not only quant_method=awq. Word dtype, scale orientation and scaled-zero names matter. |
| MARLIN/BITBLAS | Private/transformed layouts require the corresponding loader ABI. A library supporting Marlin runtime on GPTQ does not necessarily accept every artifact labeled marlin. |
| FP8 | Match exact dtype, weight/scaling names, granularity and scale semantics. A Transformers FP8 quantizer with different scale conventions is not interchangeable by metadata aliasing. |
| BitsAndBytes | HF's BitsAndBytesConfig and GPT-QModel's BitsAndBytesConfig are distinct APIs/schema contracts. Verify QuantState tensor names/mapping before exchanging saved files. |
| GGUF | The architecture and tensor types determine eligibility for packed loading. Dense import materializes floating-point weights. See [GGUF import paths](GGUF#packed-native-import-versus-dense-hf-import). |
| SINQ | Use `GPTQModel.load` for `gptqmodel_sinq` artifacts. Transformers' `sinq` reader expects `W_q` and `meta`. |
| QQQ/EXL3/VPTQ/Paro | Need their specific loaders and auxiliary tensors; no general AutoGPTQ compatibility follows from being “low-bit.” |

The repository provides stable **hf_-prefixed integration hooks** for packing and loading. `gptqmodel.utils.hf` handles Transformers model-config compatibility, tied weights, dtype keywords, and GGUF integration. The model loader uses bundled expert defusing for supported architecture conversions.

### Required quantized checkpoint tensors

When given a local checkpoint directory, the weight reader and checkpoint session prefer a root `model.safetensors`, then `pytorch_model.safetensors`, then a single `*.safetensors.index.json`. If neither single file is present and the directory has multiple indexes, discovery raises `ValueError`. Pass the selected index as `CheckpointSession(..., checkpoint_file=...)` to read its shards explicitly. [Layout selection](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/weight_loader/loader.py) · [Checkpoint session](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/weight_loader/session.py)

The native loader raises `ValueError: Missing required quantized weights in checkpoint …` when a quantized layer lacks a tensor its selected kernel cannot recreate. For example, packed GPTQ needs `qweight`, `scales`, and `qzeros` when the kernel has a zero-point slot. Activation-order GPTQ also needs `g_idx`; without `desc_act`, the contiguous group mapping can be derived. VPTQ requires its active codebooks, including nested keys such as `centroids.weight`.

The check respects alternate names for shared modules and layout-specific omissions. For example, it does not require residual VPTQ tensors for a layer without residuals or an empty `s_group` for per-channel QQQ. If loading fails, check the listed keys against the original checkpoint and restore missing shards or use a complete export rather than synthesizing weights. See the [checkpoint validator](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/utils/model.py).

GPTQ unpack shift tables (`wf_unsqueeze_zero` and `wf_unsqueeze_neg_one`) are derived, non-persistent buffers, not checkpoint requirements. On materialized layers, `post_init()` rebuilds them from the packed dtype and bit width rather than trusting existing buffer contents. Offloaded packed operands on `meta` do not trigger a rebuild on `meta`. [Checkpoint/runtime contracts](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/docs/checkpoint-and-runtime-contracts.md)

### Writer behavior and container files

Checkpoint-derived tensor/shard names are validated as relative POSIX paths before resharding or module-replacement export. Absolute/drive paths, backslashes, empty components, `.`/`..`, and symlink escapes raise `CheckpointPathError` rather than writing outside the intended root. Remote Python reconstruction/copying remains gated by `trust_remote_code`. See [checkpoint path containment](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/docs/checkpoint-path-containment.md).

When copying auxiliary files from a Hugging Face Hub cache snapshot, GPT-QModel accepts links to the repository's `blobs` directory and the standard Xet two-hop layout. In that layout, the snapshot file links to the repository's blob entry, which links to a file under the cache-wide `blobs` directory. Direct links into the cache-wide store, extra file-symlink hops, and links outside the permitted locations raise `CheckpointPathError`. See the [source path checks](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/utils/checkpoint_paths.py).

These checks also apply to files requested by a model definition's `out_of_model_tensors` and to the standalone Gemma 3 files copied during save when present (`preprocessor_config.json`, `processor_config.json`, and `tokenizer_config.json`). [Quantized writer](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/models/writer.py) · [Gemma 3 definition](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/models/definitions/gemma3.py)

Checkpoint index tensors are untrusted too: ExLlamaV2 `g_idx`, NF12 escape indices/MoE offsets, Paro rotation pairs, VPTQ outlier codes, and EXL3 trellis geometry now receive load-time range/shape checks before native indexing. Invalid checkpoints raise; the loader does not repair their indices. Native op entries retain their own guards for direct callers. See [index validation by format](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/docs/checkpoint-index-validation.md).

`ModelWriter(cls)` is a class decorator, not a writer class. It installs `save_quantized()`, the model-state-aware `save_pretrained()`, and the checkpoint reconstruction helpers. The quantized writer has this source signature:

```python
def save_quantized(
        self,
        save_dir: str,
        safetensors_metadata: Optional[Dict[str, str]] = None,
        max_shard_size: Optional[Union[int, str]] = DEFAULT_MAX_SHARD_SIZE,
        meta_quantizer: Optional[str] = None,
        eora_path: Optional[str] = None,
        split_by: Optional[str] = None,
):
    ...
```

`save_quantized()` requires a quantized model, creates the output directory, writes quant_log.csv when available, records a gptqmodel:version fingerprint/URI and selected calibration controls, normalizes model config compatibility, and saves both config.json.quantization_config and quantize_config.json. It preserves dynamic rule order when copying the nested config: Transformers key sorting must not reorder first-match rules. Config-only `BaseQuantizeConfig.save_pretrained()` is a different API and does not create its destination directory.

When a package definition owns a text model's config, the writer drops the source `auto_map` and omits checkpoint Python files from new exports, even with `trust_remote_code=True`. A package-owned multimodal model or a model whose definition requires a processor can retain the released `auto_map` and Python files for external consumers. For a package port such as MiniCPM-o whose type is absent from GPT-QModel’s bundled Transformers config registry, the writer also preserves the released `architectures` when provided. Types without a package-owned config follow the writer's `trust_remote_code` setting. GPT-QModel loads definition-owned models through their bundled ports. See the [writer](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/models/writer.py) and [loader selection](HuggingFace-Integration#model-ports-and-checkpoint-python).

For a quantized model, `model.save()` accepts only `save_dir`, `safetensors_metadata`, `max_shard_size`, `meta_quantizer`, `eora_path`, and `split_by`. Unknown keywords raise `TypeError` before serialization, with a spelling suggestion where available. Options such as `push_to_hub=True` are not silently ignored or forwarded to Hugging Face on this path. Dense-model saving still delegates its extra arguments to `save_pretrained()`.

The generic quantized writer validates `split_by`, the effective `max_shard_size`, and `safetensors_metadata` before publishing files. When an ordinary flat save replaces a split export, the writer updates or removes `model.safetensors.index.json` and then cleans up obsolete files listed by the previous index, including nested layer shards. Use a separate directory to retain both layouts. [Save preflight](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/docs/checkpoint-interop.md) · [Writer](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/models/writer.py)

When writing into an existing directory, `save_quantized()` removes stale safetensors, the index, and conventional five-digit shard files for the exact legacy `gptq_model-{bits}bit-{group_size}g` basename matching the saved config. Other legacy bit/group combinations are left alone. The loader prefers the new canonical `model` basename even if a legacy copy remains. Save to a different directory if you need to keep the old matching export. [Checkpoint compatibility](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/docs/checkpoint-compat.md)

| Artifact/control | Behavior |
| --- | --- |
| model.safetensors | Single-file default basename. |
| Shards + model.safetensors.index.json | Streaming writer maps tensor names to shards; metadata.total_size sums tensor payload bytes, excluding safetensors headers/padding, including when shards are reused or when a module-replacement export rewrites the checkpoint endpoints. A stale index is removed for ordinary single-file output. |
| safetensors_metadata | Converted to string keys/values; container metadata format is forced to pt. This pt tag is **not** the quantization layout. |
| max_shard_size | Integer bytes or size string: KB/MB/GB use decimal powers, KiB/MiB/GiB use binary powers, and bare K/M/G retain binary meaning (also T/P). Thus "4GB" is 4,000,000,000 bytes, not 4 GiB. Backend shard support may disable it. |
| `split_by` | Defaults to `None` for ordinary output with all shards at the checkpoint root. Empty strings and `"none"` also select this layout. Use `"layer"` for per-layer directories. Other mode strings raise `ValueError`. |
| Loaded quantized model resave | Except EXL3, writer rebuilds/reloads a checkpoint-facing model before collecting tensors, avoiding blindly saving runtime-repacked buffers. |
| `generation_config.json` | A re-save shell receives a deep copy of the live model's generation config before serialization. Ordinary saves, EXL3, and generative module-replacement saves use the live config, preserving settings such as custom EOS lists or `max_new_tokens`. |
| EXL3 | Rebuilds tensor_storage from actual quantized modules. |
| EoRA | Dedicated PEFT-style adapter files; not embedded as dense weight updates. |
| Tokenizer/processor/remote code | Saved/copied when available/allowed; processor follows tokenizer so multimodal templates are not overwritten. |

`model.save(save_dir, split_by="layer")` writes decoder-layer files such as `model.layers.0/layer.safetensors`, root files for non-layer leaf modules such as `lm_head.safetensors`, and a root `model.safetensors.index.json` that maps tensors to their relative shard paths. The writer applies `max_shard_size` within each group when the selected kernel supports sharding. `GPTQModel.load()` can read the nested index and logs an informational message when it detects that layout. The writer warns on save because SGLang currently cannot load this layout directly. For SGLang, load the checkpoint with GPT-QModel and save it with `split_by=None`. [Writer](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/models/writer.py) · [Loader](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/models/loader.py)

Before writing any shards for a layer-split export, the writer validates the group names derived from tensor keys. Staged layer directories must resolve inside the export's staging directory. Invalid groups or staged paths raise `CheckpointPathError` before the new export is published. [Checkpoint path checks](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/docs/checkpoint-path-containment.md#save_quantizedsplit_bylayer-staged-layer-directories)

The re-save shell checks the safetensors tensor keys for quantized input embeddings and output heads, just as the loader does. A loaded checkpoint can be saved again with its packed endpoints intact, including endpoints selected by per-module `dynamic` rules rather than the global `lm_head` flag.

The re-save shell restores persistent floating buffers and dense floating parameters at their exact checkpoint dtype, preserving FP8 codes, FP16 GPTQ scales, FP32 QQQ channel scales, stored biases, EXL3 sign vectors, and mixed-dtype norms, embeddings and unquantized heads/projections. Dense restore keeps the existing `Parameter` object so tied weights remain tied. Ordinary inference loads still honor the requested dtype for dense parameters and restore quantized-module buffers when that cast would narrow or round their values, including scales, QQQ `s_group`/`s_channel`, EXL3 sign vectors, and Paro/MACaQ auxiliary state. Lossless widening can remain widened. Each module's `MODEL_DTYPE_BUFFERS` explicitly identifies activation-side buffers that follow the requested model dtype instead. A BF16 activation/model dtype is not permission to narrow all quantization state. Kernel-specific runtime transforms remain separate from the checkpoint representation.

Filling that shell applies the model definition's checkpoint-to-runtime key conversion, and the quantized-payload destination check applies the same conversion before validation. This preserves legacy multimodal names such as Gemma-3 VL's `language_model.model.layers.*` when the runtime uses `model.language_model.layers.*`. These paths use declared mappings rather than guessing arbitrary checkpoint names. See the [writer](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/models/writer.py) and [Gemma-3 definition](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/models/definitions/gemma3.py).

When the quantized loader falls back to GPT-QModel’s bundled rules for Transformers checkpoint keys, an exact runtime parameter or buffer name wins over a source-side rename. The loader can chain renames to reach a runtime name, for example DeepSeek-V4's `layers.N.attn.norm.weight` to `model.layers.N.self_attn.kv_norm.weight`. Its runtime `model.norm.weight` is not renamed. This is a load-time compatibility check, not a change to the checkpoint format. See the [checkpoint interop guide](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/docs/checkpoint-interop.md#13-checkpoint-key-layout-source-renames-are-idempotent).

For lazy-loaded models, the writer uses the resolved tied-weight snapshot when filtering duplicate storage. The wrapper's tie flag and declared mapping supply the candidate ties; a separately stored output head whose values differ from the embedding remains independent. Offload restoration reapplies only the resolved pairs. If tensors still share storage but the snapshot does not declare an extra tensor tied, that tensor is copied to separate storage and retained during save. See [InternVL head preservation](Multimodal-and-MoE-Models#internvl-native-versus-chat-remote-code) and [tie-aware serialization](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/utils/model.py).

Generation settings come from the live model, including caller changes since loading. If it has no generation config, the writer retains the shell's existing behavior. This copy does not replace the live model or its generation-config object. The existing compatibility repair for contradictory greedy/sampling settings still applies; see [generation defaults](Loading-and-Inference#checkpoint-generation-defaults) and the [round-trip contract](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/docs/generation-config-round-trip.md).

AWQ re-save can select a checkpoint-layout shell without demanding a CPU inference kernel when none exists. GEMV, GEMV_FAST, and LLM_AWQ have separate portable CPU readers (`AwqGEMVTorchLinear`, `AwqGEMVFastTorchLinear`, and `LLMAwqTorchLinear`) under `BACKEND.AWQ_TORCH`. The fast/LLM readers also support ROCm and CUDA and require 4-bit INT16, FP16, group size 128, and K/N divisible by 64/128. Compatible CPU and ROCm quantize → in-session forward → save → reload paths for GEMV_FAST and LLM_AWQ retain their packed buffers and format identity. Formats with CPU candidates keep CPU-constrained shell selection to avoid exporting accelerator-private state. See [AWQ kernels](AWQ#awq-inference-kernels), the [writer](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/models/writer.py), and [checkpoint/runtime contracts](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/docs/checkpoint-and-runtime-contracts.md).

Quantized loading and re-save use the same rules to select the shell's quantized slots. They apply the effective module tree, `dynamic` exclusions, and any external module inclusions, while keeping checkpoint-quantized embedding endpoints and the output head when `lm_head` is enabled. For fused-expert MoE models such as OLMoE and PhiMoE, both paths move fused 3-D expert placeholders to `meta` before splitting them into per-expert linear slots and loading the packed tensors. Before serialization, the writer checks that recognized quantized tensor keys have shell destinations and raises `ValueError` if a payload would be dropped. [MoE re-save defusion](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/docs/quantized-moe-resave-defuse.md)

Quantized kernels declare buffers whose shape depends on the checkpoint in `VARIABLE_SHAPE_BUFFERS`, which defaults to `()`. The loader allocates these buffers using shapes from the safetensors headers before loading the tensor data. NF12 declares `nf12_escapes` and `nf12_exp_base`, and BitsAndBytes declares `weight_quant_state`. [Checkpoint buffer sizing](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/docs/checkpoint-and-runtime-contracts.md#8-one-checkpoint-header-read-per-load)

The re-save shell runs the model definition’s `after_make_quant` hook before restoring checkpoint tensors. For DiffusionGemma this reattaches tied decoder modules before the shell checks for unmaterialized parameters. [Export shell construction](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/models/writer.py)

The streaming safetensors writer recognizes `torch.float8_e8m0fnu` as the one-byte header dtype **`F8_E8M0`** when the installed Torch exposes it. Existing E8M0 scale tensors can therefore be written without an unsupported-dtype error, preserving their raw bytes. The streaming and reference-offload dtype maps also support `float8_e4m3fnuz` → `F8_E4M3FNUZ` and `float8_e5m2fnuz` → `F8_E5M2FNUZ` when available in Torch, with exact payload-byte preservation. Reader support is still required; FP8 weight quantization is not supported. Safetensors identifiers are not guessed from Torch names (`float8_e4m3fn` maps to `F8_E4M3`, for example). The mapping lives in `gptqmodel/utils/model.py::_DTYPE_SAFE_MAP`.

CPU GPTQ/AWQ fused, ATen, and AVX512 INT4 kernels can replace `qweight`, `qzeros`, and `scales` with native int4pack operands during inference or projection fusion. `get_state_dict_for_save()` restores every module carrying a `_fused_train_state` snapshot before collecting tensors, including when collecting offloaded state. This prevents runtime shapes from being written under checkpoint keys. AVX512 snapshots also restore the bias at its checkpoint dtype. These non-persistent snapshots contain packed weights and metadata and do not add checkpoint keys. The next eligible inference call transforms the restored tensors again.

The direct loader sizes declared variable-length quantization buffers from checkpoint headers, including when a legacy key is renamed to its runtime name. For example, an NF12 escape table can load under a renamed key without rewriting the shard. [Checkpoint buffer preparation](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/utils/model.py)

Eligible CPU ATen/fused and AVX512 INT4 layers for GPTQ and AWQ can release the full checkpoint `qweight` copy after transformation. The inverse must reproduce the captured checkpoint words **bit for bit** for that layout in the current process before the clone is replaced with a shape/dtype descriptor. ATen/fused GPTQ and AVX512 GPTQ can undo the input-channel permutation from `desc_act`; AVX512 AWQ reconstructs the checkpoint's AWQ nibble order with Torch operations. `state_dict()`, save, repack, and training restoration can rebuild checkpoint words on demand. Unsupported checkpoint dtypes, unknown or mismatching inverses, and XPU layouts retain the packed snapshot. Unchanged scales are shared, and compatible runtime zero offsets share the affine-metadata view. Transformation and export still allocate temporary buffers. [Inverse implementations](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/nn_modules/qlinear/_cpu_int4pack_layout.py) · [Bounded CPU packing](Inference-Backends#pack-raw-quantized-weights)

If the live weights were moved to `meta`, a descriptor-backed snapshot yields a metadata-only tensor with the original checkpoint shape and dtype. It does not reconstruct weights from discarded runtime data.

`load_state_dict()` classifies supplied shape-changing operands (`qweight`/`qzeros`) against the captured checkpoint and live int4pack layouts before copying. Matching checkpoint operands restore checkpoint layout first; matching runtime operands keep the live packed layout and rebuild derived metadata. Partial loads with `strict=False` use only the supplied operands: a checkpoint-shaped `qweight` alone can restore the layout, scales/bias-only loads update the live runtime layout, and a load with no local operands leaves the module untouched. Mixed checkpoint/runtime shapes or invalid discriminator shapes raise `RuntimeError` before the local operands are copied.

CPU packed-layer state-dict save/load now shares the per-module lock used by the first int4pack transform. A concurrent first forward cannot resize the buffer dictionary during serialization or expose runtime words under checkpoint keys, including under free-threaded Python. This protects the local layout transition; it does not provide a whole-model snapshot while arbitrary weights are being edited or make a private runtime layout exportable.

A true runtime self-round-trip preserves the checkpoint snapshot for later export. Loading changed runtime values marks that snapshot non-exportable: saving, training restoration, or a move that requires checkpoint reconstruction raises rather than silently restoring stale weights. Reload checkpoint-layout weights to restore checkpoint export. Raw `state_dict()` now emits the captured checkpoint snapshot for transformed CPU GPTQ **and AWQ** int4pack layers, without overwriting their live inference operands. A modified runtime payload without an exportable inverse raises rather than exporting stale weights. Kernels such as Marlin/ExLlamaV2 can still expose private runtime tensors for read-only integrations; their `qzeros_format=0` payload cannot be loaded into a checkpoint-layout module. `save_pretrained()` rejects these layouts on instances loaded through the Transformers bridge. For models loaded with `GPTQModel.load()`, use `save()` or `save_pretrained()` on the GPT-QModel wrapper. Snapshots captured inside `torch.inference_mode()` are cloned with inference mode disabled so later checkpoint loads can safely copy into the restored tensors. See [checkpoint interop](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/docs/checkpoint-interop.md).

`clear_weight_cache()` refreshes derived CPU INT4 metadata from the current packed operands. For the ATen/fused implementations, a device move that preserves tensor dtypes can restore an exportable checkpoint snapshot and let the next forward build the target layout. After the first eager forward, changing a kernel's parameter or buffer dtype raises `RuntimeError`. Choose the dtype at load time or cast before the first forward. See the [CPU INT4 lifecycle reference](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/docs/torch_fused_int4_transformations.md) and the [forward dtype contract](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/contracts/kernel/forward-dtype.md).

#### Safe repeated export and authenticated shard reuse

`save_quantized()` serializes the export configuration without replacing the live configuration shared by the model and decoder. When retaining definition-selected auxiliary weights such as MTP tensors from an indexed source, it opens only the owning shards and fails if a selected payload cannot be read. The compatibility warning for defused Phi-3 MLPs names the actual split `gate` and `up` payloads when an external loader expects a fused projection. [Native checkpoint export](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/docs/native-checkpoint-export.md) · [Defused dense projections](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/docs/checkpoint-compat.md#defused-dense-projections)

EXL3 checkpoint passthrough accepts safe relative nested shard names from a safetensors index, including the per-layer `reshard()` layout `model.layers.0/layer.safetensors`. Absolute paths, backslashes, NUL bytes, and empty, `.` or `..` path components are rejected. Canonical Hugging Face snapshot symlinks to shared blobs remain supported.

The writer saves model/generation configs without invoking Transformers' empty-state weight cleanup, so metadata preparation does not delete existing shards. Missing source-only `config.json` fields, including nested extension fields, are merged into the serialized config when the source config is available; live values win. Old `quantization_config`/`quantize_config` and attention-implementation fields are excluded from that merge rather than reviving stale quantization or runtime settings.

The streaming writer reuses an existing regular, non-symlink shard only when its size, exact planned header/metadata, and every tensor's SHA-256 match the current tensor sources. Matching names, dtype, and shape alone are insufficient. Current sources can be live tensors or authenticated offload references; legacy references without stored digests are checked against their current source bytes. A successful reuse logs `Reusing authenticated safetensors shard`. This avoids rewriting verified bytes; it is not a generic skip-existing-files flag.

When saving an ordinary quantized checkpoint, the writer stages replacement shards, config files, and the new index before updating the destination. It publishes replacements with `os.replace` and puts the index last. If a publication step raises, the writer attempts to restore the previous files. Existing file modes are preserved, and new shards honor the process umask. On a GPTQ re-save, the writer retains the prior export ID only after verifying the complete previous tensor inventory, shard contents, and metadata against the current export plan. This applies to both single-file and sharded checkpoints. [Checkpoint publication](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/models/writer.py)

`save_quantized_embeddings()` uses the active checkpoint as the source for both rewritten and untouched shards. It replaces tensor entries under the selected runtime prefixes with their current `module.state_dict()` entries, including auxiliary buffers, and rebuilds the source index when present. If the destination contains standard model shards or an index from a conflicting layout, it raises before serializing. The writer stages the full set of rewritten shards before publishing any of them. If replacement publication fails, it rolls back changed shards. Copying untouched files and rewriting the index happen after replacement shards are published. [Endpoint replacement writer](https://github.com/ModelCloud/GPTQModel/blob/4410993ef80fcad07022ff4a2cd900bdec82da90/gptqmodel/models/writer.py)

Referenced offload payloads must be outside the export root, including its subdirectories. The writer rejects an overlapping source before writing shards so replacement/cleanup cannot destroy it. Save to a separate directory and keep source files available until export completes. See [safetensors reference offload](Memory-Offload-and-Multi-GPU#safetensors-reference-offload) for ownership, hashing, and restore limitations.

`utils.safetensor.inspect_safetensors(directory)` prints tensor keys/shapes/dtypes for inspection. `untie_weights(model)` clones tied tensors because SafeTensors cannot represent arbitrary shared weight storage. Neither changes a quantization format. The writer also contains a module-replacement/embedding checkpoint path, which updates only affected tensor prefixes while retaining the rest of the source checkpoint and updating its index/config.

### Pitfalls and validation checklist

1. Read both method and format, resolving special-family subtype strings. Do not infer layout from a filename or bits alone.
2. Compare config aliases, canonical filename and nested HF metadata before blaming a kernel. A stale preferred config file overrides a corrected fallback file.
3. Inspect tensor names, shapes and dtypes. GPTQ qzeros, AWQ zeros, FP8 scale layouts and BitsAndBytes QuantState are different contracts.
4. Preserve g_idx, codebooks, permutations, rotation state and EXL3 side tensors. They are part of the model, not optional training logs.
5. Probe the exact device, dtype, group size, shape, sharding and dynamic overrides. A family declaration is not sufficient feasibility evidence.
6. Use checkpoint-facing modules when repacking or resaving; private post-init weights may no longer be valid sources.
7. Preserve a pristine source artifact. After migration, compare outputs against its dequantized/reference behavior before deploying.
8. Do not claim that changing bits or algorithm families is lossless conversion. Requantization changes approximation and may require a new calibration job.

### Source files

- `gptqmodel/utils/packing_math.py`, `gptqmodel/nn_modules/qlinear/bitblas.py` — finite affine offsets and bit-width-correct zero-point handling.
- `gptqmodel/quantization/mlx_gguf.py` — native MLX floating-scale edge handling.

* `gptqmodel/quantization/config.py` — FORMAT/METHOD, file constants, aliases, concrete export families and normalization.
* `gptqmodel/quantization/__init__.py` — public exports.
* `gptqmodel/models/loader.py` — format/backend routing, native GGUF/EXL3 handling.
* `gptqmodel/models/writer.py` — config/tensor/adapter save paths and streaming shard integration.
* `gptqmodel/utils/model_dequant.py` — checkpoint-level dense conversion and format detection.
* `gptqmodel/nn_modules/qlinear/` — kernel support declarations, scalar layouts, packers and runtime ABI conversion.
* `gptqmodel/nn_modules/exllamav3.py`, `gptqmodel/utils/exllamav3.py` — EXL3 wrapper and tensor-storage descriptors.
* `gptqmodel/utils/model.py` — GPTQ zero-point conversions and packing/model utilities.
* `gptqmodel/utils/packing.py` — stable hf_ packing/repacking APIs.
* `gptqmodel/utils/importer.py`, `gptqmodel/utils/backend.py` — kernel discovery/validation and BACKEND aliases.
* `gptqmodel/utils/bitblas.py`, `gptqmodel/utils/marlin.py`, `gptqmodel/utils/mlx.py` — backend-specific conversion/runtime helpers.
* `gptqmodel/utils/hf.py` — Transformers API/model/GGUF compatibility.
* `gptqmodel/utils/safetensor.py` — inspection and untied storage helpers.
* `docs/hf_packing_api.md`, `docs/gptq_planar.md` — integration API and planar wire-format design notes.

### See also

* [QuantizeConfig Reference](QuantizeConfig-Reference)
* [Loading and Inference](Loading-and-Inference), [Inference Backends](Inference-Backends), [Kernel Backends Reference](Kernel-Backends-Reference)
* [Hugging Face Integration](HuggingFace-Integration), [MLX Apple Silicon](MLX-Apple-Silicon)
* [GPTQ](GPTQ), [AWQ](AWQ), [GGUF](GGUF), [FP8 and NVFP4](FP8-and-NVFP4), [BitsAndBytes](BitsAndBytes)
* [EXL3](EXL3), [QQQ](QQQ), [VPTQ](VPTQ), [Paro](ParoQuant)
* [Developer Guide](Developer-Guide), [Troubleshooting and FAQ](Troubleshooting-and-FAQ)
