# Tenstorrent and Block-Float Checkpoints

<!-- navigation:start -->
[Documentation home](Home) · [Quickstart](Installation-and-Quickstart) · [Lifecycle](Quantization-Lifecycle)

<details>
<summary>On this page</summary>

- [Choose a checkpoint and execution path](#choose-a-checkpoint-and-execution-path)
- [Install the Tenstorrent runtime](#install-the-tenstorrent-runtime)
- [Load packed GPTQ on the cards](#load-packed-gptq-on-the-cards)
- [Create a native block-float checkpoint](#create-a-native-block-float-checkpoint)
- [Device-resident Llama prefill and decode](#device-resident-llama-prefill-and-decode)
- [Storage and portable loading](#storage-and-portable-loading)
- [CUDA, ROCm, and standalone CPU execution](#cuda-rocm-and-standalone-cpu-execution)
- [Source files](#source-files)
- [See also](#see-also)

</details>
<!-- navigation:end -->

GPT-QModel supports packed GPTQ execution on Tenstorrent through Torch/XLA or native TTNN, plus a separate native block-float checkpoint family. This page describes source revision [`e088f0d23`](https://github.com/ModelCloud/GPTQModel/tree/e088f0d2309d04fd8fca90d1c381706277dd4ac6). The repository's hardware qualification uses Blackhole p300c cards; a declared device family is not qualification of every Tenstorrent architecture or model.

## Choose a checkpoint and execution path

| Backend | Input checkpoint | Execution and storage |
| --- | --- | --- |
| `GPTQ_TT_XLA` (`gptq_tt_xla`) | Symmetric 4-bit GPTQ / GPTQ_V2 | `XLALinear`: Torch/XLA → StableHLO → Tenstorrent PJRT → TT-MLIR. Persistent packed byte planes; transient BF16 decode and matmul. Highest-priority GPTQ candidate on `DEVICE.XLA`. |
| `GPTQ_TTNN` (`gptq_ttnn`) | Symmetric 4-bit GPTQ / GPTQ_V2 | `TTNNLinear`: native `ttnn.MeshDevice`, packed integer decode and BF16 matmul. Request explicitly to select the native runtime. |
| `GPTQ_TT_BF8` (`gptq_tt_bf8`) | Symmetric 4-bit GPTQ / GPTQ_V2 | Experimental `TTNNBlockFloat8Linear`: converts decoded GPTQ weights to TT `bf8_b` runtime storage. Adds a block-float rounding step and roughly doubles weight-code storage relative to INT4. This is a runtime conversion kernel, not the native block-float checkpoint loader. |
| `TT_BLOCKFLOAT` (`tt_blockfloat`) | `quant_method="tt-blockfloat"`, format `tt_blockfloat` | `TTBlockfloatLinear` and packed embedding/tied-head modules. Portable Torch execution, with automatic eligible HIP/CUDA emulation. This class declares CPU, CUDA, ROCm, XPU, NPU, and MPS; it does **not** declare XLA. |

`DEVICE.XLA` is the Tenstorrent selector family for both GPTQ runtimes. Native TTNN keeps the Hugging Face wrapper and its activations on CPU and performs its own transfers; Torch/XLA uses actual `xla:N` tensors. The ordinary `GPTQ_TORCH` implementation explicitly rejects XLA because Tenstorrent's PJRT integer lowering cannot safely decode its packed 32-bit words. Other portable Torch families also enumerate their supported devices without admitting XLA implicitly.

## Install the Tenstorrent runtime

Use an isolated CPython 3.12 environment and the repository's dedicated manifest and installer:

```bash
# Run from the GPT-QModel source checkout, with the intended environment active.
PYTHON_BIN=python3.12 requirements/install-tenstorrent-py312.sh "$PWD"
```

The installer uses Tenstorrent's package index and the CPU Torch index, installs the pinned manifest, and installs the checkout with `--no-deps`. The manifest pins CPU Torch `2.11.0+cpu`, Torch/XLA `2.9.0+gited8a445`, `pjrt-plugin-tt==1.5.0.dev20260831000501`, Transformers `5.22.2`, Defuser `0.0.30`, and NumPy `1.26.4`. This special stack predates the normal Torch requirements in [Installation and Quickstart](Installation-and-Quickstart); do not replace the base package's pins globally or re-resolve this environment against them.

The pinned Torch is affected by a runtime advisory and is rejected by the package's new pre-import safety gate. The installer explicitly exports `GPTQ_BYPASS_SAFETY_CHECKS=1` for this isolated vendor stack and verifies the override; every later shell importing GPT-QModel in that environment needs it too. This is an unsupported safety override, not a patched runtime. Prefer a patched stack when the vendor supports one; do not apply this exception to ordinary installations. See [runtime safety checks](Installation-and-Quickstart#pytorch-runtime-safety-gate).

Native TTNN additionally needs an importable vendor `ttnn` runtime and free devices. A PJRT installation alone does not establish native TTNN availability. The installer verifies PJRT in a separate subprocess. The repository records `sfpi`, `tenstorrent-dkms`, and `tenstorrent-tools` system versions separately; the Python installer does not install those system packages. See the [pinned runtime manifest](https://github.com/ModelCloud/GPTQModel/blob/e088f0d2309d04fd8fca90d1c381706277dd4ac6/requirements/tenstorrent-py312.txt) and [installation/compatibility notes](https://github.com/ModelCloud/GPTQModel/blob/e088f0d2309d04fd8fca90d1c381706277dd4ac6/docs/tenstorrent.md#install-and-versions), including the known maintenance-tool dependency conflicts.

## Load packed GPTQ on the cards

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

TT-Metal permits one runtime owner per chip. Querying PJRT's addressable devices initializes it and claims the chips; switching to native TTNN afterward fails with `TTNNUnavailable`. Use separate processes when changing runtimes. Native `GPTQ_TTNN` device resolution avoids PJRT probes. The experimental `GPTQ_TT_BF8` kernel should not be assumed to share that complete model-loader path.

The native mesh helper defaults to one device. Multi-card TTNN shards output features and gathers them over the fabric; `out_features` must divide evenly across the selected device count. Closing a native mesh through `release_device()` requests idle clocks. It returns `False` when there is no native mesh; it is not a PJRT shutdown API. Runtime thermal pacing defaults to a 5-second cooldown, an 80°C GDDR soft limit, and a 900-second maximum thermal wait. Unavailable telemetry skips the temperature guard. See the [runtime and hardware notes](https://github.com/ModelCloud/GPTQModel/blob/e088f0d2309d04fd8fca90d1c381706277dd4ac6/docs/tenstorrent.md) for mesh ownership and pacing details.

## Create a native block-float checkpoint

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
| `--calibration` / `--calibration-dataset` | Exactly one required: calibration text, or a supported local dataset file/Hub dataset ID |
| `--calibration-rows` | `0` (all records); restricts dataset records when positive |

The default source dtype follows checkpoint metadata; a BF16 source stays BF16 while Hessians accumulate in FP32. Loading a converted checkpoint likewise preserves its declared precision unless `dtype` explicitly requests another. Quantizing the source directly onto this grid is different from converting an existing INT4 GPTQ checkpoint to `bf4_b`; the latter introduces additional quantization error.

For the device-resident Llama path below, add `--block-axis out --act-order --sequential`. Out-axis GPTQ fixes shared exponents across output rows for each input column, then restores logical input-column order after solving. In-axis storage remains the historical default for CUDA/ROCm emulation. These layouts are not interchangeable by editing metadata: an in-axis matrix is requantized when uploaded as TTNN's transposed linear weight, whereas the out-axis grid matches that upload. Without `--sequential`, calibration observes the original dense model rather than each block's quantized predecessors.

## Device-resident Llama prefill and decode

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

`generate(prompts, max_new_tokens, eos_token_ids=(), use_trace=True)` accepts 1–32 token-ID prompts, prefills each separately in chunks, then runs batched greedy decode. Each prompt plus generation budget must fit the resolved context capacity; exhausted shared KV capacity raises `MemoryError`. Decode traces use active-row buckets 1, 2, 4, 8, 16, 32. This is not continuous batching or an OpenAI HTTP server. The pool is zero-filled and paged; its total capacity is shared rather than preallocating the maximum context for every user.

Host weights remain packed codes/exponents; each projection is expanded only for its upload to persistent device `bf4_b`/`bf8_b`. Embeddings gather only current token rows. There is no retained dense embedding or projection cache. See the [paged-serving design, limitations, and measured 8k–64k results](https://github.com/ModelCloud/GPTQModel/blob/e088f0d2309d04fd8fca90d1c381706277dd4ac6/docs/tt-llama-paged-serving.md), and `scripts/tt_llama_decode.py` for the native driver.

## Storage and portable loading

The saved model uses safetensors shards and `model.safetensors.index.json`, with `config.json` recording `quantization_config.quant_method="tt-blockfloat"`. Each quantized module owns `codes` (packed `uint8`), `exponents` (`int8`), and `code_shape` (`int64`). Code bytes round up for partial bytes. With block size 16, in-axis storage has logical stored shape `[out_features, in_features]` and exponents `[out_features, in_features/16]`; out-axis storage holds `W.T` as `[in_features, out_features]` with exponents `[in_features, out_features/16]`. The blocked dimension must be divisible by the block size. `code_shape` describes that stored orientation. `block_axis="out"` is recorded in the config; absence means legacy `in`. The loader rejects invalid axes or inconsistent shapes.

Mixed widths are recorded in `bits_per_layer`. Tied embeddings and output heads share packed storage. Non-quantized tensors remain in the checkpoint's safetensors payloads, and dense linear biases retain their source dtype rather than being narrowed to FP16.

The generated checkpoint modeling file subclasses the source model's Transformers causal-LM architecture, rather than a fixed Llama class. A wrapper/subclass can resolve through its declared `model_type`; export raises if no known Transformers causal-LM base can be identified. This preserves non-Llama architecture reconstruction on reload.

```python
import torch
from gptqmodel import GPTQModel

model = GPTQModel.load("/models/tt-blockfloat")
# The special loader builds on CPU. Move the underlying Torch model explicitly
# when selecting CUDA or ROCm emulation (both use Torch's cuda namespace).
if torch.cuda.is_available():
    model.model.to("cuda:0")
```

The block-float loader detects the method from `config.json` and rebuilds modules using the safetensors index. It takes this dedicated route before generic qlinear dispatch; setting `backend` or a device map does not turn it into a native TTNN/XLA load. Portable modules dequantize only for the current operation and retain no expanded weight cache.

## CUDA, ROCm, and standalone CPU execution

| Path | Selection and limits |
| --- | --- |
| HIP block-float kernels | On ROCm, `TTBlockfloatLinear`, embedding, and tied head use eligible packed `bf4_b`/`bf8_b` kernels. FP16/BF16/FP32 operands are supported; block size is 16. GPU extensions build from bundled sources. Unsupported calls use Torch. |
| CUDA block-float kernels | Automatically eligible on NVIDIA SM80+ with FP16/BF16/FP32 inputs, 4/8-bit storage, and block size 16. Fused packed GEMM and embedding gather avoid a persistent dense weight. An unavailable/failed extension build logs and uses the Torch reference path. |
| Portable Torch | CPU and other declared device families use current-call dequantization and Torch operators. The main package does not automatically dispatch CPU layers to `ttbfp`. |
| Standalone `gptqmodel_ext/ttbfp` | Separate C++17/OpenMP CPU library for `bf8_b`, `bf4_b`, `bf2_b`: scalar, AVX2+FMA, and AVX-512 runtime dispatch; packed GEMM, quantize/dequantize, and TT tile helpers. Its Python interface uses NumPy and optional Torch helpers. It is neither built by `setup.py` nor imported by `gptqmodel`. |

CUDA eligibility is checked on the actual activation or token-ID tensor's device, not whichever GPU is current. The extension build result is shared, but the SM80+ capability check runs for each target: probing an older GPU does not disable native execution on a supported GPU, and a successful build does not enable native execution on an unsupported GPU. Ineligible devices keep the operation-local Torch fallback.

Both GPU routes require block size 16 and **in-axis** storage: wider-block or out-axis linears and embeddings remain on the operation-local Torch path even when their device, storage bits, and dtype otherwise qualify. This also covers tied embedding/output-head storage. Out-axis Torch operations decode the stored transpose correctly; the native TT Llama path above consumes that layout directly on Tenstorrent instead.

Build the standalone library from the source checkout:

```bash
make -C gptqmodel_ext/ttbfp
make -C gptqmodel_ext/ttbfp test
```

The standalone CPU library's upstream-LLK-compatible quantizer and the Python grid-aware model converter are separate APIs. Consult their definitions before assuming identical encoding or rounding behavior. `bf2_b` has no TTNN dtype and no HIP/CUDA model-kernel route in this revision.

## Source files

- [Backend enum](https://github.com/ModelCloud/GPTQModel/blob/e088f0d2309d04fd8fca90d1c381706277dd4ac6/gptqmodel/utils/backend.py), [config definitions](https://github.com/ModelCloud/GPTQModel/blob/e088f0d2309d04fd8fca90d1c381706277dd4ac6/gptqmodel/quantization/config.py), [loader](https://github.com/ModelCloud/GPTQModel/blob/e088f0d2309d04fd8fca90d1c381706277dd4ac6/gptqmodel/models/loader.py).
- [XLA kernel](https://github.com/ModelCloud/GPTQModel/blob/e088f0d2309d04fd8fca90d1c381706277dd4ac6/gptqmodel/nn_modules/qlinear/tt_xla.py), [TTNN kernel](https://github.com/ModelCloud/GPTQModel/blob/e088f0d2309d04fd8fca90d1c381706277dd4ac6/gptqmodel/nn_modules/qlinear/ttnn.py), [GPTQ-to-bf8 runtime kernel](https://github.com/ModelCloud/GPTQModel/blob/e088f0d2309d04fd8fca90d1c381706277dd4ac6/gptqmodel/nn_modules/qlinear/ttnn_blockfloat.py).
- [Block-float modules](https://github.com/ModelCloud/GPTQModel/blob/e088f0d2309d04fd8fca90d1c381706277dd4ac6/gptqmodel/nn_modules/qlinear/tt_blockfloat.py), [checkpoint loader](https://github.com/ModelCloud/GPTQModel/blob/e088f0d2309d04fd8fca90d1c381706277dd4ac6/gptqmodel/models/tt_blockfloat_loader.py), [quantization script](https://github.com/ModelCloud/GPTQModel/blob/e088f0d2309d04fd8fca90d1c381706277dd4ac6/scripts/tt_quantize_blockfloat.py).
- [HIP emulation](https://github.com/ModelCloud/GPTQModel/blob/e088f0d2309d04fd8fca90d1c381706277dd4ac6/gptqmodel/utils/tt_blockfloat_hip.py), [CUDA emulation](https://github.com/ModelCloud/GPTQModel/blob/e088f0d2309d04fd8fca90d1c381706277dd4ac6/gptqmodel/utils/tt_blockfloat_cuda.py), [standalone CPU library](https://github.com/ModelCloud/GPTQModel/blob/e088f0d2309d04fd8fca90d1c381706277dd4ac6/gptqmodel_ext/ttbfp/README.md).

## See also

[Inference Backends](Inference-Backends) · [Kernel Backends Reference](Kernel-Backends-Reference) · [Packing Formats](Packing-Formats-and-Compatibility) · [QuantizeConfig Reference](QuantizeConfig-Reference)
