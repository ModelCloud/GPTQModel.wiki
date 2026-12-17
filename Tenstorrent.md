# 🧱 Tenstorrent and Block-Float Checkpoints

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [🧭 Choose and understand](#-choose-and-understand)
- [🚀 Use it](#-use-it)
- [🧠 Go deeper](#-go-deeper)
- [Source files](#source-files)
- [See also](#see-also)

</details>
<!-- navigation:end -->

<a id="tenstorrent-and-block-float-checkpoints"></a>

Run compatible packed models on Tenstorrent cards, or work with Tenstorrent block-float weights on NVIDIA CUDA, AMD ROCm, and CPU. This guide is for readers choosing a runtime, converting a model, or exploring the standalone CPU kernels.

GPT-QModel supports packed GPTQ execution on Tenstorrent through Torch/XLA or native TTNN, plus a separate native block-float checkpoint family. This page describes source revision [`5adefcfff`](https://github.com/ModelCloud/GPTQModel/tree/5adefcfff628bb5f602ed9570b47a1f6091e3c8e). The repository's hardware qualification uses Blackhole p300c cards; a declared device family is not qualification of every Tenstorrent architecture or model.

## 🧭 Choose and understand

Choose among the **GPTQ card backends**, the **native block-float checkpoint**, the **standalone `ttbfp` CPU library**, and the **Inkling 2 Mini NF12 installer**.

| Choose this when… | Start here | Consider another path when… |
| --- | --- | --- |
| You have symmetric four-bit GPTQ weights and want to use Tenstorrent cards | [Packed GPTQ on the cards](#load-packed-gptq-on-the-cards) | You need other GPTQ widths, asymmetric zero points, training, or adapters |
| You want a model checkpoint quantized directly onto a TT block-float grid | [Create a checkpoint](#create-a-native-block-float-checkpoint) | You need a normal `model.quantize()` method; this uses a dedicated converter |
| You want CPU `bf8_b`, `bf4_b`, or `bf2_b` kernels without card hardware | [Standalone CPU example](#-try-block-floats-on-cpu) | You expect automatic `ttbfp` dispatch inside the model loader |
| You want NF12 Inkling 2 Mini layers on single-chip Blackhole | [Inkling 2 Mini NF12 installation](NF12#tenstorrent-blackhole-inkling-2-mini) | You need general-purpose NF12 model loading on Tenstorrent |
| You need native, device-resident Llama generation | [Llama prefill and decode](#device-resident-llama-prefill-and-decode) | Your model violates the explicit Llama/geometry/tied-head contract |

New to the terms? See [Dtypes and Formats](Dtypes-and-Formats).

### Choose a checkpoint and execution path

For a native TT block-float checkpoint, `GPTQModel.load()` accepts `BACKEND.AUTO` or `BACKEND.TT_BLOCKFLOAT` and rejects other explicit backends. Load on CPU first and then move the model for portable accelerator execution. [Loader support matrix](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/docs/support-matrix.md#native-tt-block-float-checkpoint-loading)

| Backend | Input checkpoint | Execution and storage |
| --- | --- | --- |
| `GPTQ_TT_XLA` (`gptq_tt_xla`) | Symmetric 4-bit GPTQ / GPTQ_V2 | `XLALinear`: Torch/XLA → StableHLO → Tenstorrent PJRT → TT-MLIR. Persistent packed byte planes; transient BF16 decode and matmul. Highest-priority GPTQ candidate on `DEVICE.XLA`. |
| `GPTQ_TTNN` (`gptq_ttnn`) | Symmetric 4-bit GPTQ / GPTQ_V2 | `TTNNLinear`: native `ttnn.MeshDevice`, packed integer decode and BF16 inputs/outputs. Checkpoint scales determine whether matmul uses BF16 or FP32 operands. Request explicitly to select the native runtime. |
| `GPTQ_TT_BF8` (`gptq_tt_bf8`) | Symmetric 4-bit GPTQ / GPTQ_V2 | Experimental `TTNNBlockFloat8Linear`: converts decoded GPTQ weights to TT `bf8_b` runtime storage. Adds a block-float rounding step and roughly doubles weight-code storage relative to INT4. This is a runtime conversion kernel, not the native block-float checkpoint loader. |
| `TT_BLOCKFLOAT` (`tt_blockfloat`) | `quant_method="tt-blockfloat"`, format `tt_blockfloat` | `TTBlockfloatLinear` and packed embedding/tied-head modules. Portable Torch execution, with automatic eligible HIP/CUDA emulation. This class declares CPU, CUDA, ROCm, XPU, NPU, and MPS; it does **not** declare XLA. |

`DEVICE.XLA` is the Tenstorrent selector family for both GPTQ runtimes. Native TTNN keeps the Hugging Face wrapper and its activations on CPU and performs its own transfers; Torch/XLA uses actual `xla:N` tensors. The ordinary `GPTQ_TORCH` implementation explicitly rejects XLA because Tenstorrent's PJRT integer lowering cannot safely decode its packed 32-bit words. Other portable Torch families also enumerate their supported devices without admitting XLA implicitly.

## 🚀 Use it

**Prerequisites depend on your route.** Card execution needs the vendor stack and free, supported devices. Portable block-float model loading needs the normal [GPT-QModel installation](Installation-and-Quickstart). The standalone CPU helper needs C++17/OpenMP, NumPy, and its own Makefile build; it does not need TTNN or PJRT.

### 💻 Try block floats on CPU

For tensor experiments, build the standalone helper from the public source checkout:

```bash
make -C gptqmodel_ext/ttbfp
# These paths are for this source checkout's standalone helper.
export TTBFP_LIB="$PWD/gptqmodel_ext/ttbfp/libttbfp.so"
export PYTHONPATH="$PWD/gptqmodel_ext/ttbfp/python"
```

Then run a small shape/API demo (not a performance or accuracy recipe):

```python
import numpy as np
import ttbfp

# ttbfp.matmul uses B in [K, N] orientation, unlike nn.Linear.weight [N, K].
rng = np.random.default_rng(0)
a = rng.standard_normal((2, 64)).astype(np.float32)
b = rng.standard_normal((64, 32)).astype(np.float32)
for fmt in ("bf8_b", "bf4_b", "bf2_b"):
    exponents, codes = ttbfp.pack(b, fmt)
    y = ttbfp.matmul(a, exponents, codes, fmt, cols=32)
    assert y.shape == (2, 32)
```

All three formats have CPU implementations with scalar, AVX2+FMA, and AVX-512 runtime selection. This standalone build is **separate from the package's on-demand HIP/CUDA extensions**. Installing GPT-QModel does not build this helper, and loading a CPU model does not automatically select it. See [execution details](#cuda-rocm-and-standalone-cpu-execution) before using a model checkpoint or assuming matching rounding across APIs.

For repeated multiplication with the same CPU weights, pair `ttbfp.pack_transposed()` with `ttbfp.matmul_prepacked()`. For the `bf8_b` signed-byte layout, use `ttbfp.prepack_s8()` and `ttbfp.matmul_prepacked_s8()`. Both packing helpers write directly into the layout used by matmul when the native library provides `ttbfp_quantize_block_major`. Older builds pack to a temporary flat layout and then convert it. [TTBFP Python API](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel_ext/ttbfp/python/ttbfp/__init__.py)

### Install the Tenstorrent runtime

Use an isolated CPython 3.12 environment and the repository's dedicated manifest and installer:

```bash
# Run from the GPT-QModel source checkout, with the intended environment active.
PYTHON_BIN=python3.12 requirements/install-tenstorrent-py312.sh "$PWD"
```

The installer uses Tenstorrent's package index and the CPU Torch index, installs the pinned manifest, and installs the checkout with `--no-deps`. The manifest pins CPU Torch `2.11.0+cpu`, Torch/XLA `2.9.0+gited8a445`, `pjrt-plugin-tt==1.5.0.dev20260831000501`, Transformers `5.26.0`, Tokenizers `0.23.3`, Cython `3.3.2`, and NumPy `1.26.4`. This special stack predates the normal Torch requirements in [Installation and Quickstart](Installation-and-Quickstart); do not replace the base package's pins globally or re-resolve this environment against them.

The isolated manifest pins `datashoal==0.1.5`, `tokenicer==0.1.14`, `logbar==0.4.16`, and `pypcre==0.9.2`. DataShoal handles dataset loading, Parquet calibration reads, and safetensors I/O. Tokenicer supplies the tokenizer engines and chat templates. GPT-QModel bundles expert defusing, computes the cache checksums internally, and uses Python's standard library for file locking. [Pinned requirements](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/requirements/tenstorrent-py312.txt)

Pillow and requests have moved to the optional `media` extra. The isolated manifest also drops protobuf because the bundled tokenizer can read the bundled SigLIP tokenizer's SentencePiece model. [Optional extras](Installation-and-Quickstart#optional-extras-exact-names-and-requirements)

The pinned Torch is affected by a runtime advisory and is rejected by the package's new pre-import safety gate. The installer explicitly exports `GPTQ_BYPASS_SAFETY_CHECKS=1` for this isolated vendor stack and verifies the override; every later shell importing GPT-QModel in that environment needs it too. This is an unsupported safety override, not a patched runtime. Prefer a patched stack when the vendor supports one; do not apply this exception to ordinary installations. See [runtime safety checks](Installation-and-Quickstart#pytorch-runtime-safety-gate).

Native TTNN additionally needs an importable vendor `ttnn` runtime and free devices. A PJRT installation alone does not establish native TTNN availability. The installer verifies PJRT in a separate subprocess. The repository records `sfpi`, `tenstorrent-dkms`, and `tenstorrent-tools` system versions separately; the Python installer does not install those system packages. See the [pinned runtime manifest](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/requirements/tenstorrent-py312.txt) and [installation/compatibility notes](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/docs/tenstorrent.md#install-and-versions), including the known maintenance-tool dependency conflicts.

### Load packed GPTQ on the cards

Both `XLALinear` and `TTNNLinear` require the following contract:

| Property | Supported values |
| --- | --- |
| Method / format | GPTQ; `GPTQ` or `GPTQ_V2`, non-planar |
| Bits / packing | 4; `torch.int32` words |
| Symmetry / activation order | `sym=True`; `desc_act=True` or `False` |
| Group size | `-1`, `16`, `32`, `64`, `128`, `256`, `512`, `1024` |
| Activations / platform | BF16; Linux |
| Shape | Input and output widths divisible by 8; no automatic padding |
| Training / adapters | Unsupported |

In a fresh process, select native TTNN explicitly:

```python
import torch
from gptqmodel import BACKEND, GPTQModel

model = GPTQModel.load(
    "/models/symmetric-gptq-4bit",
    device="xla",
    backend=BACKEND.GPTQ_TTNN,
    dtype=torch.bfloat16,
)
# Native TTNN accepts CPU BF16 activations and owns its mesh itself.
# Call after the final use of this native model, before another model load.
model.release_device()
```

For Torch/XLA, use `BACKEND.GPTQ_TT_XLA` and an `xla:N` target in a **separate process**. AUTO on XLA normally selects `XLALinear` (format priority 20); the two native GPTQ conversion classes have lower priority 15. AUTO is priority/validation based, not a speed benchmark. Synchronize with `torch_xla.sync(wait=True)` before host readback of XLA results. `generate()` uses `torch.no_grad()` on XLA to preserve the view/version-counter semantics needed by that runtime.

`XLALinear` uses a BF16 runtime copy of the checkpoint bias when the values round-trip through BF16 exactly. Otherwise, it keeps an FP32 copy, computes the matmul and bias addition in FP32, and casts the result to BF16 once. This preserves small residuals when a dot product and bias nearly cancel. A bias that cannot round-trip through FP32 raises `NotImplementedError` during layout preparation. The checkpoint bias retains its original dtype and values. See the [bias packing](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/utils/tt_packing.py) and [Torch/XLA linear implementation](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/nn_modules/qlinear/tt_xla.py).

TT-Metal permits one runtime owner per chip. Querying PJRT's addressable devices initializes it and claims the chips; switching to native TTNN afterward fails with `TTNNUnavailable`. Use separate processes when changing runtimes. Both `GPTQ_TTNN` and experimental `GPTQ_TT_BF8` avoid PJRT probes during device selection and stage the checkpoint on CPU by default for TT-Metal upload.

Transformers can load an installed Accelerate package during import, and Accelerate probes for Torch/XLA by default. If you need to defer XLA discovery, set `USE_TORCH_XLA=0` before importing GPT-QModel or Transformers. This disables the optional Torch/XLA probes in Accelerate and Transformers. An explicit GPT-QModel XLA load still uses Torch/XLA and claims devices when it initializes PJRT. [Accelerate scope](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/_accelerate_isolation.py) · [XLA device discovery](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/utils/torch.py)

With either native backend, pass `device="xla:1"` to stage the checkpoint on CPU and open TT-Metal chip 1. Bare `device="xla"` leaves the default chip 0. A placement map with one distinct `xla:N` value also pins that chip. Chip selection applies to loads without a `max_memory` budget. Requests naming different chip ordinals in a map or device pool raise. The kernel chooses the mesh size, and a nonzero ordinal requires a single-chip mesh. [Native TTNN loader](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/models/loader.py)

The experimental BF8 GPTQ backend uses HiFi4, FP32 destination accumulation, and disables approximate math for its TTNN linear operation. This improves accumulation accuracy without removing the additional rounding from conversion to `bf8_b`.

The BF8 backend rebuilds its cached device weight and bias when the source tensors or formats change or the mesh is reopened. In-place edits to tensors without a version counter, such as inference tensors, require an explicit `clear_weight_cache()`. [BF8 runtime cache](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/nn_modules/qlinear/ttnn_blockfloat.py)

The native mesh helper defaults to one device. Multi-card TTNN shards output features and gathers them over the fabric; `out_features` must divide evenly across the selected device count. `model.release_device()` frees that model's native kernel caches and drops only its leases. It returns `True` if releasing the last lease closed the shared mesh and requested idle clocks. It returns `False` if another model still holds a lease, or if the calling model holds none. This is not a PJRT shutdown API. Runtime thermal pacing defaults to a 5-second cooldown, an 80°C GDDR soft limit, and a 900-second maximum thermal wait. Unavailable telemetry skips the temperature guard. See the [runtime and hardware notes](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/docs/tenstorrent.md) for mesh ownership and pacing details.

A live native handle is reused only when the runtime owner, device count, single-chip `device_id`, fabric mode, and `trace_region_size` all match the request. A mismatch raises `TTNNUnavailable`; call `gptqmodel.utils.ttnn_runtime.close_mesh()` explicitly before changing placement. A nonzero `device_id` cannot offset a multi-chip mesh. Grid-kernel weight/LUT caches belong to the concrete device and are cleared when the mesh closes. See [device ownership](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/docs/ttnn-device-ownership.md).

On a multi-chip `GPTQ_TTNN` mesh, each output shard gets its own padded zero-point words. For example, splitting 40 output columns across four chips yields four 10-column shards with two words per shard. This handles shard boundaries that fall inside a checkpoint word. [TTNN packing implementation](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/nn_modules/qlinear/ttnn.py)

The on-device `g_idx` lookup table uses row-major storage on both single-chip and multi-chip meshes, avoiding tile padding of its single logical row. Multi-chip placement still replicates the lookup across the mesh. The checkpoint layout is unchanged.

Native packed `GPTQ_TTNN` uses one BF16 scale table when every checkpoint scale round-trips through BF16 exactly. If any scale loses precision, the runtime uploads BF16 high and residual tables and combines their lookups in FP32. The layer uses FP32 decoded weights and matmul operands for that forward, preserving cancellation that rounding a scale such as `1.00390625` to BF16 could erase. This applies to single-chip and sharded meshes and leaves the checkpoint scales intact.

The kernel uses the fused BF16 output path when the scales and any checkpoint bias round-trip through BF16 exactly. It uploads bias that loses precision in BF16 as FP32. On the wide path it adds any bias to the FP32 matmul result on-device, then casts the result to BF16. See the [TTNN linear implementation](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/nn_modules/qlinear/ttnn.py).

After native TTNN weights have been uploaded, `model.budget()` includes the packed device allocations as well as any resident host checkpoint storage. Entries with `backend="ttnn"` use TT-Metal chip ordinals and include allocator padding and replicated operands. Releasing the device cache removes its reported allocation. If the allocator footprint cannot be measured, `weights_coverage` is `"partial"` and `unmeasured_backends` includes `"ttnn"`. See [resource budgets](Memory-Offload-and-Multi-GPU#estimate-generation-kv-cache-memory) and the [device accounting source notes](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/docs/tenstorrent.md).

### Create a native block-float checkpoint

When resaving a loaded checkpoint with `save_quantized()`, `split_by=None` uses flat output and `split_by="layer"` uses an indexed layout with per-layer directories. A replacement save publishes the new layout and retires superseded weight shards, including an old root single-file checkpoint when switching to sharded output. [TT block-float export layouts](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/docs/native-checkpoint-export.md#tt-block-float-layout-changes)

Tenstorrent `bf4_b` and `bf8_b` are vendor-specific shared-exponent formats: one exponent covers 16 values. They are distinct from OCP FP8/MX and NVIDIA NVFP4. The public checkpoint config permits 4- or 8-bit codes; the experimental `bf2_b` grid and standalone CPU library do not establish 2-bit model-checkpoint or TTNN support.

`QuantizeConfig(method="tt-blockfloat")` resolves to `TTBlockfloatConfig`, which describes storage for loading/export. Ordinary `model.quantize()` rejects this method. Produce the checkpoint using the dedicated grid-aware GPTQ script, starting with the dense source model and calibration data:

```bash
python scripts/tt_quantize_blockfloat.py /models/dense-source \
  --out /models/tt-blockfloat \
  --bits 4 --embed-bits 8 \
  --calibration-dataset /data/calibration.parquet
```

| Script option | Default / requirement |
| --- | --- |
| Positional `model` | Required model ID or local path |
| `--out` | Required output directory |
| `--bits` | `4`; choices `4`, `8` for decoder linears |
| `--embed-bits` | `8`; choices `4`, `8` for the embedding/output-head payload |
| `--bits-map` | `None`; comma-separated per-layer patterns such as `q_proj=8,k_proj=8`, with unmatched layers keeping `--bits` |
| `--block-axis` | `in`; choices `in`, `out`. Selects the axis containing each 16-value shared-exponent block. |
| `--act-order` | Off; descending Hessian-diagonal column order. Requires `--block-axis out`. |
| `--sequential` | Off; calibrates and quantizes one decoder block at a time, propagating its quantized outputs to the next block. |
| `--seqlen` | `256`; calibration window length |
| `--nsamples` | `8` |
| `--dtype` | `auto`; choices `auto`, `float32`, `bfloat16`, `float16` |
| `--calibration` / `--calibration-dataset` | Exactly one required: calibration text, or a local `.json`, `.json.gz`, `.jsonl`, or `.parquet` file or Hub dataset ID. No implicit file or environment fallback. |
| `--calibration-rows` | `0` (all records). A positive value stops a JSONL scan after collecting that many usable text records. [Calibration record loader](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/utils/calibration.py) |

The default source dtype follows checkpoint metadata; a BF16 source stays BF16 while Hessians accumulate in FP32. Loading a converted checkpoint likewise preserves its declared precision unless `dtype` explicitly requests another. Quantizing the source directly onto this grid is different from converting an existing INT4 GPTQ checkpoint to `bf4_b`; the latter introduces additional quantization error.

For the device-resident Llama path below, add `--block-axis out --act-order --sequential`. Out-axis GPTQ fixes shared exponents across output rows for each input column, then restores logical input-column order after solving. In-axis storage remains the historical default for CUDA/ROCm emulation. These layouts are not interchangeable by editing metadata: an in-axis matrix is requantized when uploaded as TTNN's transposed linear weight, whereas the out-axis grid matches that upload. Without `--sequential`, calibration observes the original dense model rather than each block's quantized predecessors.

The converter locates the registered token embedding through `get_input_embeddings()` for embedding quantization and packing. This covers bundled models whose token table is registered as `token_embedding`. A tied output head uses the packed embedding's storage. [Embedding selection and packing](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/utils/tt_blockfloat_quant.py)

Sequential calibration captures side inputs for every decoder block in a dense calibration pass, stopping at the last block's entry. Replay propagates hidden states through already-quantized blocks while using each block's own attention mask, rotary embeddings, position IDs, and cache positions. This preserves full/sliding-window distinctions in hybrid-attention models such as Gemma2/3 instead of applying block zero's context everywhere. Only the first block's input hidden states are retained; side inputs shared by blocks remain shared references. This calibration fix does not expand the native TTNN Llama runtime's model contract. See [the sequential quantizer](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/utils/tt_blockfloat_quant.py).

The calibrated block-float solver zeros weight columns whose Hessian diagonal is zero. For both block axes, it fills those diagonal entries with the mean of the live entries so inactive channels preserve the damping scale. [Grid-aware GPTQ solver](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/utils/tt_blockfloat_quant.py)

With `--block-axis in`, the calibrated solver can use MLX Metal on Apple Silicon for the FP32 inverse-Hessian factor, including eligible Hessians accumulated on the CPU. It falls back to Torch when Metal is unavailable or the factorization fails. See [Metal dispatch requirements](MLX-Apple-Silicon#metal-hessian-factorization-in-torch-quantization).

The reference block-float quantizer derives each block's base exponent from the exact FP32 exponent field rather than rounded `floor(log2(max_abs))`. This avoids an exponent of 128 at `float32.max` and off-by-one results just below powers of two. It clamps tiny/zero block maxima to `float32.tiny` before extraction, rejects NaN/infinite block maxima with `ValueError`, and admits candidate exponents only in `[-127, 127]`.

The base, lower, and upper exponent candidates are scored on the block normalized by `2**base`, not by squaring raw-magnitude residuals. This prevents overflow/underflow from fixing the winner to the base exponent for very large or tiny finite weights. The base candidate initializes the winner; only a strictly smaller error replaces it, so ties retain the order `base`, `base - 1`, `base + 1`. The normalized comparison needs no separate finite-error guard, and exact exponent extraction needs no upper clamp to 127; candidate-range validation still applies. CUDA and HIP quantizers use the same exact-exponent and normalized-error search. The grid, packed-code layout, and one-exponent-per-16-values contract are unchanged; the separate standalone CPU `ttbfp` helper has its own rounding contract. See the [reference implementation](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/utils/tt_blockfloat_quant.py) and [exponent-search notes](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/docs/tenstorrent.md#shared-exponent-derivation-and-its-range).

When reconstructing codes and exponents from weights already on the model's block-float grid, `decompose_blockfloat()` finds an exact exponent independently for each block. A matrix can mix blocks with different shifts from their base exponents. Any block without an exact reconstruction within the storable code and exponent ranges causes an error. [Block-float decomposition](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/utils/tt_blockfloat_quant.py)

### Device-resident Llama prefill and decode

`gptqmodel.utils.tt_llama.load_tt_llama_weights(checkpoint_dir)` and `TTLlama` provide a separate, explicit native TTNN execution path. They are not selected by `GPTQModel.load()` or a new backend enum. Start from a `tt-blockfloat` checkpoint with `block_axis="out"` and an 8-bit tied embedding/head. The loader rejects in-axis checkpoints and unsupported model geometry before device execution.

The current contract is one chip per instance, `model_type="llama"`, tied embeddings, no attention/MLP projection biases, at most 32 query and KV heads, hidden/intermediate widths divisible by 32, and head dimension 32 or a multiple of 64. Qualification is for the recorded p300c/Llama-3.2-1B setup, not every Llama checkpoint.

| `TTLlama` argument | Default / meaning |
| --- | --- |
| `device`, `config`, `weights` | Required native TTNN device and the config/packed weights returned by `load_tt_llama_weights` |
| `max_context` | `8192`; per-user sequence budget, rounded up to an eight-block page-table boundary |
| `kv_tokens` | `None`; shared pool target defaults to `32 * min(max_context, 4096)` tokens; includes capacity for at least one page-table row plus a scratch block |
| `block_size` | `64`; must be a multiple of the 32-value tile |
| `prefill_chunk` | `2048`; must be a multiple of `max(block_size, 128)` |
| `fidelity` / `kv_dtype` | `"HiFi4"` / `"bfloat16"`; `"bfloat8_b"` KV is also supported |
| `check_drift` | `True`; records per-tensor upload drift in `drift` |
| `max_traces` | `2`; bounds retained decode-width traces, evicting the oldest captured width; values below one are clamped to one |

`generate(prompts, max_new_tokens, eos_token_ids=(), use_trace=True, shrink_active=True)` accepts 1–32 token-ID prompts, prefills each separately in chunks, then runs batched greedy decode. Each prompt plus generation budget must fit the resolved context capacity; exhausted shared KV capacity raises `MemoryError`. Decode traces use active-row buckets 1, 2, 4, 8, 16, 32. With the default `shrink_active=True`, finished requests leave the leading page-table rows and decode uses the smallest bucket covering the remaining requests. Compaction changes page-table rows without moving KV blocks, and returned tokens retain prompt order. `shrink_active=False` disables this ongoing compaction and shrinking.

Traces are cached separately by active width and reused while retained, up to `max_traces`; eviction releases the older device trace, and generation releases its traces on completion. This is not continuous batching or an OpenAI HTTP server. The pool is zero-filled and paged; its total capacity is shared rather than preallocating the maximum context for every user. The shrinking change has CPU scheduling/compaction regression coverage; it does not add a new measured Tenstorrent throughput claim.

Host weights remain packed codes/exponents; each projection is expanded only for its upload to persistent device `bf4_b`/`bf8_b`. Embeddings gather only current token rows. There is no retained dense embedding or projection cache. See the [paged-serving design, limitations, and measured 8k–64k results](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/docs/tt-llama-paged-serving.md), and `scripts/tt_llama_decode.py` for the native driver.

## 🧠 Go deeper

### 🔬 What shared-exponent storage means

A block float shares one exponent across several values instead of assigning each value its own exponent. A large value can therefore consume the block's precision and cause smaller neighbors to round to zero. Calibration and block orientation affect this tradeoff; the number “4” alone does not describe the representation.

For the standalone `ttbfp` finite-value decoder, let $E$ be the unsigned shared exponent byte, $q$ the stored magnitude, $s\in\{-1,+1\}$ the sign, and $m$ the number of magnitude bits. For a nonzero exponent byte,

$$
\widehat{w}=s\,q\,2^{E-126-m}.
$$

An exponent byte of zero decodes the block to zeros. The `_b` suffix means the BF16-exponent family; do not drop it when identifying a dtype.

| Standalone CPU format | Datum bits: sign + magnitude | Shared scale | Payload per 16 values | Nominal bits/value including exponent |
| --- | --- | --- | --- | ---: |
| `bf8_b` | 1 + 7 | One exponent byte | 16 + 1 bytes | 8.5 |
| `bf4_b` | 1 + 3 | One exponent byte | 8 + 1 bytes | 4.5 |
| `bf2_b` | 1 + 1 | One exponent byte | 4 + 1 bytes | 2.5 |

These counts exclude padding, other tensors, and container metadata. The standalone quantizer follows TT-LLK conventions: FP32-to-BF16 truncation, shared-exponent normalization, guard-bit rounding, then magnitude truncation for narrower formats. Special-value bit handling is not a supported NaN/Inf arithmetic domain.

The grid-aware model converter has its own signed grid codes and signed exponent metadata. Its checkpoint is **not** a dump of the standalone helper's buffers; use the corresponding loader. See the [model grid/packer](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/utils/tt_blockfloat_quant.py), [standalone format definition](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel_ext/ttbfp/README.md#3-format-definition), and [TT data-format report](https://github.com/tenstorrent/tt-metal/blob/main/tech_reports/data_formats/data_formats.md).

### Storage and portable loading

The portable CPU loader can build a meta shell, install the packed projections, then allocate CPU storage for the remaining dense checkpoint tensors. Architectures that need real tensors during construction retain the dense construction path. The packed CUDA out-axis projection also preserves the logical signs of negative activation and bias views. [Block-float loader](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/utils/tt_blockfloat_quant.py) · [CUDA projection](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/utils/tt_blockfloat_triton.py)

The block axis determines which projection dimension must be divisible by 16. For example, an output-axis checkpoint can reload with 49 input features when its output width is divisible by 16. [Checkpoint geometry](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/docs/tenstorrent.md#block-float-checkpoint-export-and-reload)

One-pass and sequential block-float calibration compute the Gram product in FP32 with autocast disabled. Both GPTQ solvers also disable autocast for their FP32 error-feedback updates. Projections share a Gram matrix when they consume the same versioned activation view without an intervening in-place update. Tensors without a version counter get a separate Gram calculation per consumer. [Calibration Gram matrices](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/docs/tt-blockfloat-cpu.md#block-float-calibration-gram-matrices) · [Block-float GPTQ solvers](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/utils/tt_blockfloat_quant.py)

Before a solved projection is written back for calibration replay, quantization checks that the weights remain finite and exactly on the packed grid after the source-dtype cast. A rejected projection stays dense. The reported quantization error compares the replay weights with the live original weights before overwriting them, avoiding a full clone of the original projection. CPU exponent selection also reduces each block to a minimum and maximum before computing its peak magnitude, avoiding a full absolute-value buffer. [Replay weight validation](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/docs/tenstorrent.md#source-replay-and-exact-grid-validation) · [Block-float quantizer](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/utils/tt_blockfloat_quant.py)

The saved model uses safetensors shards and `model.safetensors.index.json`, with `config.json` recording `quantization_config.quant_method="tt-blockfloat"`. Each quantized module owns `codes` (packed `uint8`), `exponents` (`int8`), and `code_shape` (`int64`). Code bytes round up for partial bytes. With block size 16, in-axis storage has logical stored shape `[out_features, in_features]` and exponents `[out_features, in_features/16]`; out-axis storage holds `W.T` as `[in_features, out_features]` with exponents `[in_features, out_features/16]`. The blocked dimension must be divisible by the block size. `code_shape` describes that stored orientation. `block_axis="out"` is recorded in the config; absence means legacy `in`. The loader rejects invalid axes or inconsistent shapes.

`save_blockfloat_model()` stages all safetensors shards and the index before publishing them, for both flat and per-layer layouts. The decoder-block-only `save_blockfloat_checkpoint()` stages its payload and manifest. If writing a staged payload fails, the previously published weights remain available. [Block-float writers](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/utils/tt_blockfloat_quant.py)

Mixed widths are recorded in `bits_per_layer`. Tied embeddings and output heads share packed storage. For BioGPT and GPT-NeoX Japanese, the loader installs the tied head at `output_projection` and `embed_out`, respectively. The saver omits the duplicate head weight only for tied heads. The safetensors payload preserves checkpoint-owned dense parameters and persistent buffers in their source dtypes, including weights that stay dense after the block-float grid check. [Dense state during export](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/docs/tt-blockfloat-cpu.md#dense-checkpoint-state-during-export) The lower-level `save_blockfloat_checkpoint()` also preserves the source dtype of off-grid dense weights and every stored bias; an off-grid linear retains its bias instead of dropping it.

The indexed loader uses the shard index to read the planned tensor ranges. Fresh modules can adopt compatible contiguous packed tensors directly when shape, dtype, and device match. Legacy payloads requiring dtype conversion use the validated copy path. [Indexed packed payload loading](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/docs/tt-blockfloat-cpu.md#indexed-packed-payload-loading)

The HF-style block-float loader also restores each packed linear's bias in its saved dtype, independently of the activation dtype. Packing a dense linear also copies its bias into storage owned by the packed module. On the [Torch dense fallback](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/nn_modules/qlinear/tt_blockfloat.py), ambient autocast does not narrow the reduction before bias addition; the result is cast back to the input dtype afterward. The tied output head's Torch fallback also disables autocast for the dot product, accumulating FP16/BF16 input in FP32 before casting back. This preserves cancellation when individual decoded weights would overflow FP16.

The lower-level native checkpoint is a distinct **decoder-block-only** format: `blockfloat.safetensors` plus `blockfloat.json`, not the HF-style directory from `save_blockfloat_model()`. Its version-2 manifest lists both `kind="blockfloat"` packed layers and `kind="dense"` off-grid fallback layers, with shape, bias presence, and dtype metadata as applicable. `read_blockfloat_checkpoint()` and `expand_native_layer()` handle both kinds; native restore loads dense fallback weights instead of silently leaving those layers initialized. Missing packed codes/exponents, a missing declared dense weight, or a manifest layer without a target module raise `ValueError`.

Version-1 entries without `kind` still load as block-float. Dense payloads omitted from an old manifest cannot be restored through that manifest; re-save from a model that still has those original weights. Embeddings, other non-decoder state, and the output head require the whole-model writer rather than this native helper. See the [native payload contract](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/docs/tenstorrent.md#native-block-float-checkpoint-payload-save_blockfloat_checkpoint).

The generated checkpoint modeling file subclasses the source model's Transformers causal-LM architecture, rather than a fixed Llama class. A wrapper/subclass can resolve through its declared `model_type`; export raises if no known Transformers causal-LM base can be identified. This preserves non-Llama architecture reconstruction on reload.

`save_blockfloat_model()` ships `modeling_tt_blockfloat.py`, an `auto_map` entry and `quantization_config.shipped_modeling_file`. Load `tt-blockfloat` checkpoints with `GPTQModel.load()`, which restores the packed modules directly. GPT-QModel no longer installs a Transformers quantizer guard. See [GPT-QModel-only method names](HuggingFace-Integration#gpt-qmodel-only-quant_method-names).

```python
import torch
from gptqmodel import GPTQModel

model = GPTQModel.load("/models/tt-blockfloat")
# The special loader builds on CPU. Move the underlying Torch model explicitly
# when selecting CUDA or ROCm emulation (both use Torch's cuda namespace).
if torch.cuda.is_available():
    model.model.to("cuda:0")
```

The block-float loader detects the method from `config.json` and rebuilds modules from the safetensors index on CPU before generic qlinear dispatch. Omit `device` and `placement`, or pass `device="cpu"`. The portable modules dequantize weights for each operation and release the expanded weights after use.

The loader resolves legacy packed projection and embedding paths, including their `bits_per_layer` entries, to the bundled model's names before replacing modules. It rejects duplicate keys that resolve to one destination. On CPU, the Torch path retries nonfinite FP32 reductions for FP16, BF16, or FP32 inputs in FP64, keeping bias in the reduction before casting back. This also covers the tied output head. [Checkpoint key translation](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/utils/tt_blockfloat_quant.py) · [Torch block-float fallback](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/nn_modules/qlinear/tt_blockfloat.py)

For a checkpoint stored below the supplied directory or Hub repository root, pass `subfolder="path/to/checkpoint"` to `GPTQModel.load()`. Detection and loading both read from that subfolder.

### Apple Silicon Metal execution

The internal MLX converter transfers block-float mantissa codes and shared exponents to `MlxTTBlockfloatLinear` and `MlxTTBlockfloatEmbedding`. For in-axis blocks of 16, linears and tied output heads use packed GEMV through 48 flattened activation rows with `bf4_b` or 16 with `bf8_b` or `bf2_b`. In-axis embeddings can decode just the selected rows. [Metal modules](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/nn_modules/qlinear/mlx_tt_blockfloat.py)

For larger linear calls and layouts outside the packed GEMV path, one Metal kernel unpacks the mantissas and applies the shared exponents directly into a temporary FP32 weight matrix for MLX matmul. This covers 2-, 4-, and 8-bit codes and both storage axes. Out-axis storage is transposed after decoding to restore the logical weight shape. The dedicated `tt-blockfloat` checkpoint loader restores the supported 4- and 8-bit formats on CPU before generic backend selection. [Metal weight decoder](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/quantization/mlx_tt_blockfloat.py) · [Checkpoint loader](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/models/loader.py)

### CUDA, ROCm, and standalone CPU execution

| Path | Selection and limits |
| --- | --- |
| ROCm HIP extension, in-axis | Eligible packed `bf4_b`/`bf8_b` linears, embedding lookup, and tied output heads on ROCm. The extension builds from bundled sources. |
| NVIDIA CUDA extension, in-axis | Eligible packed GEMM and embedding gather on NVIDIA SM80+, including tied output heads. If the extension is unavailable, execution falls back to Torch. |
| NVIDIA Triton, out-axis | Packed `TTBlockfloatLinear` and tied output heads on NVIDIA SM80+ with Triton available. Out-axis embedding lookup uses Torch. |
| Portable Torch | CPU, other declared device families, and calls ineligible for the packed paths use current-call dequantization and Torch operators. Reconstruction broadcasts one FP32 scale per exponent block across its codes, avoiding a full-size expanded scale buffer. [Portable Torch reconstruction](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/docs/tt-blockfloat-cpu.md#portable-torch-reconstruction) |
| Standalone `gptqmodel_ext/ttbfp` | Separate C++17/OpenMP CPU library for `bf8_b`, `bf4_b`, `bf2_b`: scalar, AVX2+FMA, and AVX-512 runtime dispatch; packed GEMM, quantize/dequantize, and TT tile helpers. Its Python interface uses NumPy and optional Torch helpers. It is neither built by `setup.py` nor imported by `gptqmodel`. |

CUDA eligibility is checked on the actual activation or token-ID tensor's device, not whichever GPU is current. The extension build result is shared, but the SM80+ capability check runs for each target: probing an older GPU does not disable native execution on a supported GPU, and a successful build does not enable native execution on an unsupported GPU. Ineligible devices keep the operation-local Torch fallback.

Packed embedding tables snapshot the execution policy at construction, just like quantized linears. A tied output head reads that table-owned policy, including `KernelConfig.blockfloat_cublas`, so eligible CUDA tied heads no longer fail from a missing policy. Later global policy changes do not mutate an existing table's snapshot. This is portable block-float CUDA execution, not native Tenstorrent placement.

The packed GPU routes support 4/8-bit storage with block size 16 and FP16, BF16, or FP32 projection inputs. The out-axis Triton kernel reads the stored transpose directly and decodes tiles in FP32. Decode and short prefill can split the reduction across thread blocks using FP32 partial outputs as scratch. The kernel adds any stored bias in FP32 before rounding to the activation dtype. Out-axis projections fall back to Torch on CPU or ROCm, when Triton is unavailable, or when the call needs gradients for the activation or bias. See the [out-axis Triton implementation](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/utils/tt_blockfloat_triton.py).

When the packed GPU embedding kernel does not run, the Torch path can gather just the requested codes and exponents from byte-aligned storage. It selects packed rows for in-axis storage or packed columns for out-axis storage during eager CPU lookup. Queries larger than the vocabulary and ineligible layouts use whole-table decode. Invalid IDs still raise through Torch embedding lookup. [Packed embedding implementation](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/nn_modules/qlinear/tt_blockfloat.py)

Build the standalone library from the source checkout:

```bash
make -C gptqmodel_ext/ttbfp
make -C gptqmodel_ext/ttbfp test
```

The standalone CPU library's upstream-LLK-compatible quantizer and the Python grid-aware model converter are separate APIs. Consult their definitions before assuming identical encoding or rounding behavior. `bf2_b` has no TTNN dtype and no HIP/CUDA model-kernel route in this revision.

### 🛠️ Troubleshooting by route

| Symptom | What to check |
| --- | --- |
| `TTNNUnavailable` after an XLA device query | PJRT may already own the chips; start native TTNN in a fresh process |
| AUTO chose XLA when you wanted TTNN | Select `BACKEND.GPTQ_TTNN` explicitly; AUTO priority is not a speed measurement |
| `model.quantize()` rejects `tt-blockfloat` | Use the dedicated conversion script with representative calibration data |
| In-axis GPU execution stays on Torch | Check block size 16, 4/8-bit storage, input dtype, extension availability, and device eligibility |
| `bf2_b` works in the CPU demo but not a model export | Standalone CPU support does not establish 2-bit checkpoint or native TTNN dtype support |
| Out-axis projection stays on Torch | Check for NVIDIA SM80+, Triton, block size 16, a supported input dtype, and an inference call without gradients. Out-axis embedding lookup always uses Torch in the portable loader. |
| A portable load stays on CPU | Move the underlying Torch model explicitly as shown above; this loader bypasses generic backend dispatch |

**Next:** use [Evaluation](Evaluation) for quality checks and the source-linked reports for the exact model/device qualification. A support declaration is not evidence that your model or runtime has been benchmarked.

## Source files

- [Backend enum](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/utils/backend.py), [config definitions](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/quantization/config.py), [loader](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/models/loader.py).
- [XLA kernel](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/nn_modules/qlinear/tt_xla.py), [TTNN kernel](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/nn_modules/qlinear/ttnn.py), [GPTQ-to-bf8 runtime kernel](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/nn_modules/qlinear/ttnn_blockfloat.py).
- [Block-float modules](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/nn_modules/qlinear/tt_blockfloat.py), [checkpoint loader](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/models/tt_blockfloat_loader.py), [quantization script](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/scripts/tt_quantize_blockfloat.py).
- [HIP emulation](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/utils/tt_blockfloat_hip.py), [CUDA emulation](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel/utils/tt_blockfloat_cuda.py), [standalone CPU library](https://github.com/ModelCloud/GPTQModel/blob/5adefcfff628bb5f602ed9570b47a1f6091e3c8e/gptqmodel_ext/ttbfp/README.md).

## See also

[Inference Backends](Inference-Backends) · [Kernel Backends Reference](Kernel-Backends-Reference) · [Packing Formats](Packing-Formats-and-Compatibility) · [QuantizeConfig Reference](QuantizeConfig-Reference)
