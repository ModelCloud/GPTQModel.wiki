# 🚀 Installation and Quickstart

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [Overview](#overview)
- [🧭 Choose your first win](#-choose-your-first-win)
- [✅ Before you begin](#-before-you-begin)
- [Workflow at a glance](#workflow-at-a-glance)
- [Install GPT-QModel](#install-gpt-qmodel)
- [Check the environment before downloading a model](#check-the-environment-before-downloading-a-model)
- [Inference only](#inference-only)
- [End-to-end quickstart: GPTQ W4A16](#end-to-end-quickstart-gptq-w4a16)
- [Calibration inputs accepted by the native text workflow](#calibration-inputs-accepted-by-the-native-text-workflow)
- [Choose method, format, and backend independently](#choose-method-format-and-backend-independently)
- [Apple Silicon: native MLX path](#apple-silicon-native-mlx-path)
- [🔬 Go deeper: requirements, formats, and APIs](#-go-deeper-requirements-formats-and-apis)
- [Requirements and platform selection](#requirements-and-platform-selection)
- [Public APIs and implementation internals](#public-apis-and-implementation-internals)
- [Troubleshooting and edge cases](#troubleshooting-and-edge-cases)
- [Source files](#source-files)
- [See also](#see-also)

</details>
<!-- navigation:end -->

<a id="installation-and-quickstart"></a>

Get from a clean Python environment to your first generated answer—or create your own smaller checkpoint. **For:** new users and engineers trying GPT-QModel on a new machine.

## Overview

Start with **inference** if you only want to use a smaller model. Quantize only when you need a new recipe, your own source model, or different quality/size trade-offs. Loading an existing quantized checkpoint needs no calibration dataset.

## 🧭 Choose your first win

| Your goal | Choose this when | Consider another path when | Start here |
| --- | --- | --- | --- |
| Run a ready-made model | A compatible quantized checkpoint already exists | You need to change its precision or recipe | [Inference only](#inference-only) |
| Create a GPTQ checkpoint | You have a dense source and representative calibration data | You cannot budget calibration and solver memory | [GPTQ quickstart](#end-to-end-quickstart-gptq-w4a16); compare RTN below |
| Try GPTAQ | You want GPTQ's additional asymmetric-calibration correction | You need the supported checkpoint/resume workflow; GPTAQ is excluded | [Recipe choices](#choose-method-format-and-backend-independently) · [GPTQ](GPTQ) |
| Convert without calibration | A calibration-free SINQ, RTN, GGUF, or BitsAndBytes workflow fits the target runtime | Your accuracy target needs activation-aware calibration | [Method choices](#choose-method-format-and-backend-independently) |
| Use Apple Silicon | You want native MLX quantization or a compatible MLX runtime | You are following a Torch CUDA/ROCm example unchanged | [Native MLX](#apple-silicon-native-mlx-path) |

Not sure what W4A16 means? [What is Quantization?](What-Is-Quantization) explains it. For a broader decision, use [Choosing a Method and Dtype](Choosing-a-Method-and-Dtype) and [Dtypes and Formats](Dtypes-and-Formats).

## ✅ Before you begin

- Use Python **3.11+** with a Torch **>=2.15.0** build matching your OS and hardware. Transformers is optional on main. See [the runtime safety gate](#pytorch-runtime-safety-gate) and [Transformers and model ports](#transformers-and-model-ports).
- Install the appropriate **NVIDIA CUDA** or **AMD ROCm** Torch build before judging GPU availability. ROCm uses Torch's `cuda:N` runtime spelling; that does not grant support for NVIDIA-only kernels. [Platform details](#hardware-and-operating-systems) cover CPU, Apple, Intel, Ascend, Windows, and Tenstorrent.
- Plan model/download access and disk space. Quantizing needs the source weights, calibration inputs, solver workspaces, and export/offload storage—not just the size of the final 4-bit weights.
- Native package extensions may JIT-compile at first use. A working compiler and matching CUDA/HIP development toolkit may be required even after pip succeeds. Dedicated serving engines should use separate environments.
- If you use sccache for JIT kernel builds, check `sccache --version` and use **0.18.0 or later**. Older versions break CUDA 13.3+ builds, so GPT-QModel skips them by default. See [compiler launcher settings](Troubleshooting-and-FAQ#compiler-launchers-and-remembered-build-failures).


Public source for this guide: [pyproject.toml](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/pyproject.toml) · [requirements.txt](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/requirements.txt) · [gptqmodel/version.py](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/version.py) · [docs/quantization-guide.md](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/quantization-guide.md). Examples and declarations target [revision `814e5240f`](https://github.com/ModelCloud/GPTQModel/tree/814e5240f2aa9b5c9015c2681931af5a9670d38d).

<!-- workflow:start -->
## Workflow at a glance

![Choose the starting lifecycle. Calibration, calibration-free quantization and inference are alternative entry paths.](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/installation-and-quickstart.svg)

**Reading the diagram:** These lanes are alternatives. RTN is one calibration-free example. A saved artifact is not a CheckpointConfig resume checkpoint.

<details>
<summary>Text version of the workflow</summary>

- **GPTQ calibration:** Load dense model → Quantize with data → Save model artifact → Reload and generate.
- **Calibration-free RTN:** Load dense model → Quantize weights → Save model artifact → Reload and generate.
- **Existing quantized model:** Choose a checkpoint → GPTQModel.load → model.generate.

</details>

[Open full-size SVG](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/installation-and-quickstart.svg)
<!-- workflow:end -->

## Install GPT-QModel

Use one environment per application or serving engine. In particular, vLLM and SGLang impose their own Torch/Transformers constraints; do not install every engine extra into one environment and assume their requirements are compatible.

The pip and uv commands below install the published package, currently [7.15.0 on PyPI](https://pypi.org/project/gptqmodel/7.15.0/). The pinned [source installation](#install-from-source) builds development version `8.0.0`. To build `7.15.0` from source, use `git checkout --detach v7.15.0` in place of the checkout command below.

### pip

The documented base install is:

```bash
pip install -v gptqmodel
```

For an explicit interpreter and an isolated environment on a POSIX shell:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -v gptqmodel
python -m pip check
```

On Windows, activate the environment using the activation script appropriate to your shell, or invoke its Python executable directly. A successful package installation does not establish accelerator availability or compile all JIT kernels.

### uv

The README also documents:

```bash
uv pip install -v gptqmodel
```

A complete environment setup is:

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -v gptqmodel
uv pip check
```

Use either pip or uv for the environment you are maintaining; the two base install commands are alternatives, not required sequential steps.

## Check the environment before downloading a model

Run the installed `gptqmodel doctor` command to check the Python runtime, PyTorch build, visible CUDA/ROCm devices, dependency versions, and native kernel artifacts.

```bash
gptqmodel doctor
```

If the console script is unavailable and the package imports successfully, run `python -m gptqmodel doctor`. For checkpoint metadata, JSON output, and exit codes, see [reporting options for `gptqmodel doctor`](Troubleshooting-and-FAQ#gptqmodel-doctor).

To query Torch directly, including MPS and XPU availability:

```python
import platform
import sys

import torch
import gptqmodel

print("Python:", sys.version)
print("Platform:", platform.platform())
print("GPTQModel:", gptqmodel.__version__)
print("Torch:", torch.__version__)
print("Torch CUDA build:", torch.version.cuda)
print("Torch HIP build:", torch.version.hip)
print("CUDA/HIP devices available:", torch.cuda.is_available())
if torch.cuda.is_available():
    for index in range(torch.cuda.device_count()):
        print(index, torch.cuda.get_device_name(index))
        if torch.version.hip is None:
            print("  compute capability:", torch.cuda.get_device_capability(index))
if hasattr(torch.backends, "mps"):
    print("MPS available:", torch.backends.mps.is_available())
if hasattr(torch, "xpu"):
    print("XPU available:", torch.xpu.is_available())
```

This reports availability; it does not prove that a particular model/backend combination is supported. `gptqmodel.__version__` is the public package version imported from `gptqmodel/version.py`. The startup banner also reports GPT-QModel, Transformers, and Torch versions. The GPT-QModel version in the banner includes a `+<commit>` suffix from the checkout containing the banner module, or from that package's build stamp when installed outside a checkout. [Build revision source](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/_build_info.py)

For package metadata without importing GPT-QModel's runtime:

```bash
python -m pip show GPTQModel torch
python -m pip check
```

In a source checkout, also record:

```bash
git rev-parse HEAD
```

Record the exact model revision, quantization configuration, dataset selection, Python and package versions, driver/toolkit, device, and backend with any quality or performance report.

## Inference only

After installation and the environment check, use a supported quantized model ID or local checkpoint. No calibration is required. This public checkpoint is also used by the repository README:

```python
from gptqmodel import GPTQModel

model = GPTQModel.load("ModelCloud/Llama-3.2-1B-Instruct-gptqmodel-4bit-vortex-v2.5", device="cuda:0")
tokens = model.generate("The capital of France is", max_new_tokens=16)[0]
print(model.tokenizer.decode(tokens, skip_special_tokens=True))
```

After completing the quantization recipe below, use its output directory, or replace it with a compatible quantized repository ID. Do not invent a repository suffix and assume that checkpoint exists. For batching, tokenized inputs, adapters, and device placement, see [Loading and Inference](Loading-and-Inference).

## End-to-end quickstart: GPTQ W4A16

This recipe uses the registered dense causal model `Qwen/Qwen3-0.6B` on one CUDA/HIP-visible GPU, following the repository's quantization guide. The explicit native GPTQ Torch backend favors a transparent baseline over maximum throughput. NVIDIA and AMD installations still need their appropriate Torch build and model/kernel compatibility. The example requires model/dataset download access; gated models additionally require access approval and authentication.

The configuration below uses the public `QuantizeConfig` factory. With the default method and format, it constructs a `GPTQConfig`. Constructing the config **before** loading the dense model tells the loader to prepare it for quantization; the reloaded quantized checkpoint supplies its own saved configuration.

```python
import gc

import torch
from datashoal.hf_compat import load_dataset
from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, QuantizeConfig

model_id = "Qwen/Qwen3-0.6B"
quant_path = "Qwen3-0.6B-GPTQ-W4A16"
device = ("cuda:0",)  # Constrain source quantization to this logical GPU.
model_dtype = torch.float16
backend = BACKEND.GPTQ_TORCH

quantize_config = QuantizeConfig(
    bits=4,
    group_size=128,
    sym=True,
    desc_act=False,
)

calibration = None
if quantize_config.requires_calibration_dataset():
    dataset = load_dataset(
        "allenai/c4",
        data_files="en/c4-train.00001-of-01024.json.gz",
        local_only=False,
        split="train",
        streaming=True,
    )
    calibration = [row["text"] for row in dataset.take(256)]

model = GPTQModel.load(
    model_id,
    quantize_config=quantize_config,
    device=device,
    dtype=model_dtype,
)
if calibration is not None:
    calibration = [
        model.tokenizer(text, truncation=True, max_length=512, return_tensors="pt")
        for text in calibration
    ]
model.quantize(CalibrationConfig(dataset=calibration, batch_size=1), backend=backend)
model.save(quant_path)

del model
del calibration
gc.collect()
torch.cuda.empty_cache()

loaded = GPTQModel.load(
    quant_path,
    device=device,
    dtype=model_dtype,
    backend=backend,
)
output_ids = loaded.generate(
    "The capital of France is",
    max_new_tokens=16,
    do_sample=False,
)[0]
print(loaded.tokenizer.decode(output_ids, skip_special_tokens=True))
```

The decoded sequence includes the prompt under the ordinary Transformers generation path. The sample disables sampling and uses the default tensor return, so indexing `[0]` selects the first generated sequence. Other generation options or external engines can return different objects; do not assume this exact indexing works with `return_dict_in_generate=True`.

Use `device="cuda:0"` for an explicitly single-device inference reload, or keep the one-element device tuple. On AMD ROCm the tuple still uses the HIP runtime spelling `cuda:0`; choose a backend that explicitly supports ROCm.

The 256 examples, each truncated explicitly to at most 512 tokens before quantization, are a bounded starting recipe, not a universal quality recommendation. Choose a finite representative dataset for your workload and hold out separate evaluation data. Use a new output directory for each recipe. A generated sentence confirms basic operation, not acceptable perplexity or downstream accuracy.

After validating the native checkpoint, try a compatible optimized backend. If continuing in the same process, release the previous runtime before loading another copy:

```python
del loaded
gc.collect()
torch.cuda.empty_cache()
```

Then reload with auto selection:

```python
from gptqmodel import BACKEND, GPTQModel

loaded = GPTQModel.load(
    "Qwen3-0.6B-GPTQ-W4A16",
    device="cuda:0",
    backend=BACKEND.AUTO,
)
```

Do not pass the dense-model quantization configuration again just to load the saved checkpoint. `GPTQModel.load` detects recognized saved quantization metadata and dispatches to quantized loading.

## Calibration inputs accepted by the native text workflow

`BaseQModel.quantize` delegates ordinary text preparation to `prepare_calibration_dataset` in `gptqmodel/utils/calibration.py`. Wrap the samples in `CalibrationConfig(dataset=...)`; the shared helper normalizes the supported dataset shapes below. See [all calibration fields and the migration table](Quantization-Lifecycle#calibrationconfig-data-and-policy).

| Input form | Example structure | Behavior / requirement |
| --- | --- | --- |
| List of strings | `["representative passage ...", ...]` | Tokenized with the model's tokenizer |
| List of text dictionaries | `[{"text": "representative passage ..."}, ...]` | Uses the `text` field |
| Token dictionaries | `[{"input_ids": [1, 2, ...], "attention_mask": [1, 1, ...]}, ...]` | Converts IDs to long tensors; a missing mask is filled with ones |
| List of token sequences | `[[1, 2, ...], [1, 8, ...]]` | Each inner integer list/tuple is one sample |
| Tensor samples | A list of 1D or 2D ID tensors | Converted to 2D long tensors; invalid ID ranks are rejected |
| Chat dictionaries | `[{"messages": [{"role": "user", "content": "..."}]}]` | Prefers `apply_template`; otherwise uses `apply_chat_template` only when a chat template is available. Without a usable template function, a supplied `text` field can be used as fallback |
| Hugging Face `Dataset` / `IterableDataset` | Rows with a supported structure | Materialized into a list; select a bounded subset before passing a large stream |
| Other finite iterables | Iterable yielding supported samples | Materialized before preparation; not an unbounded streaming quantizer |

Text examples, including chat examples, require a usable tokenizer. Pretokenized IDs must correspond to the model's tokenizer and intended prompt formatting.

```python
from gptqmodel import CalibrationConfig

# Example for a model already loaded with a quantization config.
texts = [
    "Use complete, representative passages from the target application here.",
    "Include the languages and prompt structures the deployed model will see.",
]
tokenized = [model.tokenizer(text, return_tensors="pt") for text in texts]
model.quantize(CalibrationConfig(dataset=tokenized, batch_size=1))
```

**API demo only:** these two tiny strings illustrate input structure, not an accuracy recipe or sufficient calibration set. Run quantization once on a freshly prepared model, not again on an already quantized instance.

Important edge cases:

- A single bare string is rejected as the dataset. Wrap samples in a collection.
- The ordinary normalization helper iterates samples and rejects scalar token IDs. Use `List[List[int]]` or dictionaries for token sequences, not a single flat dataset of integers.
- An empty dataset is rejected. With the default `CalibrationConfig.min_length=10`, samples with token length **<=10** are removed; filtering can leave no useful calibration data.
- Default `CalibrationConfig.sort="desc"` sorts by descending sample length. `"asc"` and `"shuffle"` are also implemented; `None` preserves the prepared order.
- `CalibrationConfig.concat_size` defaults to `None`. When configured, it controls sequence concatenation/block formation, not the number of calibration samples.
- `CalibrationConfig.batch_size=1` is the default. For standard calibrated quantization, opt in with `batch_size="auto"` to estimate a batch from free device memory; see [calibration settings](Quantization-Lifecycle#calibrationconfig-data-and-policy). Some model definitions force one. Batching counts outer dataset items, so prefer one sequence per item when controlling the number of token rows per batch.
- If hidden-state caching is the memory bottleneck, set `CalibrationConfig.spill_path` to a writable [scratch directory](Memory-Offload-and-Multi-GPU#spill-calibration-layer-inputs-to-disk).
- The helper trims rows exceeding the model-config context limit it detects, keeping the left or right end according to `tokenizer.truncation_side` (independently of padding side). Set an explicit tokenizer `max_length` and `truncation=True` to impose a smaller calibration budget; `batch_size` alone does not bound sequence length.
- Multimodal preparation is model-specific. Use the model's processor and required image/audio/video inputs rather than assuming the generic text forms cover every model.
- For configurations returning `requires_calibration_dataset() == False`, the supported weight-only lifecycle can use `calibration=None`.

See [Quantization Lifecycle](Quantization-Lifecycle) and [Multimodal and MoE Models](Multimodal-and-MoE-Models).

## Choose method, format, and backend independently

[MACaQ](MACaQ) adds calibrated MXFP4 W4A4/W4A16 through `MacaqConfig`, `FORMAT.MXFP4_MACAQ`, and `MACAQ_TORCH`/`MACAQ_TRITON`. Apple Silicon's `MLX` backend also accepts native MACaQ and NF12 packed checkpoints on compatible models. These formats are not interchangeable with ordinary GPTQ or generic MXFP4 files.

The **method** describes the quantization recipe, the **format** describes serialized tensors, and the **backend** selects a runtime implementation. A compatible combination must satisfy all three axes plus dtype, dimensions, and device.

| Starting recipe | Configuration | Calibration | Initial backend / layout guidance |
| --- | --- | --- | --- |
| GPTQ W4A16 | `GPTQConfig(bits=4, group_size=128)` | Required | Default `gptq` layout; `GPTQ_TORCH` baseline, then `AUTO` or a validated optimized GPTQ kernel |
| GPTAQ (GPTQ variant) | `GPTQConfig(bits=4, group_size=128, gptaq=GPTAQConfig(alpha=0.25))` | Required, including pristine-input capture | Same GPTQ storage family; extra calibration correction, not a separate dtype; no checkpoint/resume |
| AWQ W4A16 | `AWQConfig(bits=4, group_size=128, sym=False)` | Required | Default `gemm`; `AWQ_TORCH` baseline |
| Round-to-nearest | `RTNConfig(bits=4, group_size=128)` | Not required | Default GPTQ export; no Hessian compensation and potentially different quality |
| SINQ | `SINQConfig(bits=4, group_size=64)` | Not required | Native `sinq` layout, loaded with `GPTQModel.load` and `GPTQ_TORCH`. See [SINQ](SINQ). |
| QQQ W4A8 | `QQQConfig(bits=4, group_size=128, sym=True, desc_act=False)` | Required | `qqq` layout. Use native `QQQ` on compatible NVIDIA CUDA devices with FP16 or BF16 activations, or `QQQ_TORCH` for portable execution. |
| Existing FP8 weights (load-only) | Load the checkpoint without a fresh quantization config | Not applicable | `FP8_TORCH`; see [FP8 loading](FP8-and-NVFP4#load-and-select-a-backend) |
| NVFP4 weight-only | `QuantizeConfig(method="nvfp4")` | Required | `nvfp4` layout with fixed 16-column groups; `NVFP4_TORCH` on CPU, NVIDIA CUDA, or AMD ROCm. See [NVFP4 quantization](FP8-and-NVFP4#nvfp4-weight-only-quantization). |
| GGUF | `GGUFConfig(bits=4, format="q_k_m")` | Not required | GGUF block layout; `GGUF_TORCH` baseline, other GGUF engines subject to their own contract |
| BitsAndBytes NF4 | `BitsAndBytesConfig(bits=4, format="nf4", compress_statistics=False)` | Not required | `BITSANDBYTES`; see its reload caveat below |
| CPTC | `CPTCConfig(bits=4)` | Only with `yaqa=True` | Native NVIDIA SM80+ or ROCm RDNA4 kernels when available. CPU can use a JIT encoder when `trellis_depth > bits` and uses Torch for inference. See [CPTC](CPTC). |
| EXL3 | `EXL3Config(bits=4, codebook="mcg")` | Required | On NVIDIA CUDA, try `EXL3Config(bits=2.5, codebook="mul1")` or `EXL3Config(bits=3.5, codebook="q4nx")`. On RDNA4 with ROCm, try `EXL3Config(bits=4, codebook="r4nx", device="cuda:0")`. [Codebook rates and backend support](EXL3#trellis-widths-and-mixed-model-wide-bitrate) |
| VPTQ | `VPTQConfig(vector_lens=[-1, 8], num_centroids=[-1, 4096], num_res_centroids=[-1, 16])` | Required | `VPTQ_TORCH` baseline; codebook sizes determine nominal bits per weight |
| Paro | `ParoConfig(bits=4, group_size=128)` | Required, with optimization | `paro` layout; compatible CUDA/Triton runtime and optimization budget |

The configuration classes in the table are importable from `gptqmodel.quantization`:

```python
from gptqmodel import AWQConfig, GPTAQConfig, GPTQConfig, RTNConfig

qcfg = GPTQConfig(bits=4, group_size=128)
gptaq_cfg = GPTQConfig(bits=4, group_size=128, gptaq=GPTAQConfig(alpha=0.25))
# Or choose one of these instead, before loading a fresh model:
awq_cfg = AWQConfig(bits=4, group_size=128, sym=False)
rtn_cfg = RTNConfig(bits=4, group_size=128)
```

Choose one config for a **freshly loaded source model**. GPTQ uses activation statistics and error compensation; GPTAQ adds pristine-versus-quantized input correction; RTN rounds weights without that calibration replay. None promises the same quality, even if the exported layout is GPTQ. See the [GPTQ guide](GPTQ) for intuition, objectives, and advanced settings.

Use `qcfg.requires_calibration_dataset()` when sharing workflow code across methods. The term “weight-only lifecycle” in the code means calibration-free lifecycle, not every recipe that leaves inference activations in floating point.

## Apple Silicon: native MLX path

MLX is optional and is validated for Darwin/arm64 with Metal available. Install:

```bash
python -m pip install "gptqmodel[mlx]"
```

The README's direct dense-to-MLX quantization entry point is:

```python
from gptqmodel import GPTQModel

GPTQModel.quantize_mlx(
    "Qwen/Qwen3-0.6B",
    "./qwen3-mlx-gptq",
    method="gptq",  # "awq" is also supported by this entry point
    bits=4,
    group_size=64,
    num_samples=128,
)
```

The output is an MLX-LM checkpoint and can be loaded with `mlx_lm.load`. For this path GPTQ uses MLX calibration/weight updates, with Cholesky factorization on the CPU stream; AWQ uses MLX-LM's scale/clip search. A custom `calibration_data` MLX token array can be supplied; it must be a nonempty 2D array, not the Torch workflow's list of text strings. AWQ additionally requires a model type present in MLX-LM's `AWQ_MODEL_CONFIGS`. This entry point is separate from the ordinary Torch `model.quantize` quickstart. Native checkpoint conversion/inference through `BACKEND.MLX` has additional format/group/shape constraints. See [MLX Apple Silicon](MLX-Apple-Silicon).

## 🔬 Go deeper: requirements, formats, and APIs

The first examples are complete above. Use this reference when selecting a different platform, debugging a dependency/build issue, or adapting a recipe.

## Requirements and platform selection

On ROCm, package import defaults `ROCBLAS_USE_HIPBLASLT=0` **before the first BLAS operation** for cross-process quantization reproducibility on the tested ROCm 10.1/gfx1201 stack. An explicit caller value, including an empty string, is preserved; importing after BLAS initialization cannot change the established choice. The ROCm allocator default is `expandable_segments:False`, with no package-set split cap or garbage-collection threshold. See [allocator guidance](Memory-Offload-and-Multi-GPU#cuda-allocator-defaults-and-wide-layer-ooms) and [ROCm startup details](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/rocm-default-environment.md).

The per-run ROCm BLAS policy is separate. By default, Paro and any run with EoRA select rocBLAS for reproducibility, including AWQ with EoRA. Plain AWQ and RTN select hipBLASLt. See [ROCm quantization settings](QuantizeConfig-Reference).

### Python and core packages

`pyproject.toml` declares Python **>=3.11**. Its classifiers list Python 3.11 through 3.14; Python 3.10 is no longer supported. Python eligibility does not imply that every optional backend has wheels for the same versions.

For free-threaded multi-GPU MoE quantization and multi-core CPU packing, use **Python 3.14t** with **PyTorch >=2.15** and start Python with `PYTHON_GIL=0`. PyTorch >=2.15 supplies free-threaded wheels for 3.14t and has no 3.13t wheel. [Runtime recommendation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/__init__.py)

Runtime dependencies come from `requirements.txt`. DataShoal supplies the built-in dataset loaders and safetensors I/O. Tokenicer supplies the tokenizer engines, chat-template parsing and rendering, and the template renderer used to generate Marlin and Machete CUDA sources. GPT-QModel pins DataShoal to a compatible ABI. GPT-QModel's WeightLoader owns device placement and dtype policy. See [device placement](Loading-and-Inference#device-placement) for migration from Accelerate-style arguments.

| Dependency | Requirement |
| --- | --- |
| `torch` | `>=2.15.0` |
| `threadpoolctl` | `>=3.8.0` |
| `packaging` | `>=26.3` |
| `device-smi` | `>=0.5.9` |
| `pypcre` | `>=0.9.2` |
| `logbar` | `>=0.4.16` |
| `ninja` | `>=1.13.2` |
| `datashoal` | `==0.1.5` |
| `torchao` | `>=0.18.0` |
| `tqdm` | `>=4.60` |
| `tokenicer` | `>=0.1.14` |
| `tokenizers` | `>=0.23.1,<0.24` |

Device-SMI 0.5.9 collects macOS CPU metrics through native system APIs. The Tenstorrent Python 3.12 environment pins `device-smi==0.5.9`. [Base requirements](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/requirements.txt) · [Tenstorrent requirements](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/requirements/tenstorrent-py312.txt)

The package build uses `setuptools.build_meta` with `setuptools>=84.2.1,<85`. `setup.py` reads the version from `gptqmodel/version.py`, discovers packages, and includes extension sources. It does not compile every inference kernel during `pip install`; many native extensions are built on first use.

NumPy, Maturin, PyArrow, Dill, Hugging Face `datasets`, and `safetensors` are no longer direct base requirements. External integrations can install these packages transitively. The `gguf` and `mlx` extras still declare NumPy (Python <3.12: `>=2.4.6`; >=3.12: `>=2.5.4`). Core packing, tensor-byte extraction, and calibration conversion use Torch/Python without requiring NumPy. Transformers and the standalone `ttbfp` Python interface also use NumPy.

GPT-QModel ships expert defusing in `gptqmodel_torch.defusing`, including support for Granite MoE SWA, AFMoE, Bailing Hybrid, and Inkling 2 Mini. [Expert defusing implementation](https://github.com/ModelCloud/GPTQModel/tree/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/defusing)

The `gptqmodel` and `gptqmodel-torch` wheels built from this source can share an environment. The standalone wheel owns the top-level `gptqmodel_torch` package. The integrated wheel ships its copy under `gptqmodel/_vendor` and exposes it through `gptqmodel_torch_vendor.pth`. The standalone copy takes precedence while both wheels are installed. Uninstalling either wheel leaves the other wheel's runtime files in place. [Integrated wheel setup](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/setup.py) · [Standalone installation](Loading-and-Inference#standalone-4-bit-inference)

The [Gated DeltaNet chunked prefill solver](Kernel-Backends-Reference#gated-deltanet-chunked-prefill) builds its compiled extension on the first eligible NVIDIA CUDA or AMD ROCm call. The build uses the matching CUDA or ROCm toolchain, a C++ compiler, Ninja, and a writable extension cache. Set `TORCH_EXTENSIONS_DIR` to choose a cache directory. The compiled solver works without Triton. [Extension loader](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/unit_lower_solve_cuda.py)

On NVIDIA CUDA, `gptqmodel-torch[triton]` and `gptqmodel[triton]` provide the optional Triton fallback. Both extras declare `triton>=3.8.0` on Python versions below 3.15. Automatic selection uses the Torch solver when neither GPU path is usable. [Standalone wheel metadata](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/scripts/standalone-wheel.toml) · [Integrated wheel metadata](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/pyproject.toml)

The SentencePiece and tiktoken adapters in `gptqmodel_torch.tokenization` use Tokenicer's engines. The first native tokenizer load compiles Tokenicer's Cython engine and requires a C compiler and Python headers. Use `gptqmodel[moses]` for original XLM or BioGPT vocabularies and `gptqmodel[roformer]` for RoFormer segmentation. [Tokenizer normalization](HuggingFace-Integration#tokenizer-normalization)

GPT-QModel computes XXH3-128 cache checksums internally. The [disk-backed layer-output store](Memory-Offload-and-Multi-GPU#disk-backed-layer-output-sequences) and [EXL3 capture stores](EXL3#durable-capture-recovery-and-projection-checkpoints) no longer require the `xxhash` package.

GPT-QModel uses Python's standard library to lock checkpoint writers and the Marlin and Machete caches. `filelock` is no longer a direct dependency.

### Transformers and model ports

<a id="transformers-523-pin-and-model-ports"></a>

On main, native quantization and inference run without importing Transformers, even when it is installed. If you construct models concurrently in both frameworks, enable the [shared construction guards](HuggingFace-Integration#running-both-frameworks-in-one-process) before starting workers. `gptqmodel doctor` lists Transformers as optional. The optional parity tests use `transformers[chat-template]>=5.26.0` from `requirements/test.txt`. From the repository root, install the test dependencies with `python -m pip install -r requirements/test.txt`.

For example, the CPU tests load a local Llama checkpoint with `GPTQModel.load(..., backend=BACKEND.TORCH, device="cpu", dtype=torch.float32)`, tokenize text and run a forward pass. A separate test loads the dense model, sets `model.quantize_config` to a 4-bit `GPTQConfig` with `group_size=16`, then calls `model.quantize()` with token IDs in a `CalibrationConfig` and the Torch backend. The RTN test also saves a 4-bit checkpoint, reloads it on CPU and runs inference without Transformers. [Loading and inference checks](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_no_transformers_model_load.py) · [Import and quantization checks](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_optional_transformers_import.py)

Check the [supported models](Supported-Models) before choosing a reference checkpoint or a norm teacher. Both require a bundled model port. Required processors load through the model definition’s `LocalModelLoader`. These paths raise `ImportError` for a missing model loader even when Transformers is installed. [Model and processor loading](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/base.py)

GPT-QModel uses Tokenicer for its own chat-template parsing and rendering. The model ports target the Transformers 5.26 ABI. GPT-QModel maintains the modeling implementations for all 142 families in the native port directory. Some configuration, processor, and tokenizer files still come from Transformers 5.26.0. Supporting another Transformers minor release requires updating the ports and passing parity tests.

Every supported model loads through a package-owned `LocalModelLoader` whose config and modeling code live in `gptqmodel/models/ports/`, including models Transformers implements natively. Checkpoint `auto_map` cannot override that loader. Unsupported checkpoint Python needs both `trust_remote_code=True` and `GPTQ_BYPASS_SAFETY_CHECKS=1`. Load GPT-QModel checkpoints with `GPTQModel.load`. Plain `AutoModelForCausalLM.from_pretrained` supports only what Transformers itself supports. See [Hugging Face Integration](HuggingFace-Integration#-loader-contract-and-model-ports) and the [port policy](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/transformers5-model-ports.md).

### PyTorch runtime safety gate

Importing `gptqmodel` now runs `gptqmodel/_torch_safety.py` before package utilities, checkpoints, or kernels. It raises `UnsafeTorchVersionError` for runtimes in either recorded advisory range:

| Advisory | Affected / first patched release |
| --- | --- |
| `GHSA-rrmf-rvhw-rf47` (`CVE-2025-3000`), `torch.jit.script` memory corruption | Releases before `2.13.0` / `2.13.0` |
| `GHSA-v32g-mr63-3j83`, `torch.load(weights_only=True)` arbitrary file read | `2.14.x` / `2.15.0` |

The package requires `torch>=2.15.0`. The import gate applies the advisory ranges separately and also clears final 2.13.x releases. CUDA/ROCm local version suffixes do not hide an affected release. Prereleases of a patch boundary remain affected, and unparseable versions fail closed.

Upgrade to a patched runtime rather than disabling the check. `GPTQ_BYPASS_SAFETY_CHECKS=1` is an explicitly unsupported, pre-import override for controlled pinned environments; it does not repair vulnerabilities. The [isolated Tenstorrent vendor stack](Tenstorrent#install-the-tenstorrent-runtime) documents its required exception. See the [runtime gate and advisory details](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/torch-runtime-safety-gate.md).

### Hardware and operating systems

The README's platform matrix lists the following support. This is a **platform overview**, not a statement that every named kernel works on every device in a row. Each kernel validates its own dtype, bit width, layout, shape, architecture, and optional dependencies.

| Platform / device | Stated hardware or software baseline | Initial runtime guidance |
| --- | --- | --- |
| Linux / NVIDIA | Turing+ (`sm_75+`) in the general support matrix | Start with a matching CUDA Torch build and `BACKEND.AUTO`; use a method-specific Torch backend to diagnose compatibility. Some specialized kernels require newer architectures. |
| Linux / AMD | `7900XT+`, ROCm 10.1+, `gfx950` (CDNA4), `gfx1200`/`gfx1201`/`gfx1250` (RDNA4) | Install a matching ROCm Torch build. The Torch GPTQ backend runs fused Triton GEMV and small-M GEMM on gfx950 and the RDNA4 family. For AWQ, choose GEMM Triton or Torch for GEMM, explicit `AWQ_GEMV_TRITON` for GEMV, and AUTO or `AWQ_TORCH` for GEMV_FAST/LLM_AWQ. Other portable choices include QQQ_TORCH, FP8 Torch, and EXL3_TORCH. EXL3 AUTO can select [native HIP on gfx1200/gfx1201](EXL3#native-rocm-inference). Native AWQ GEMV-family kernels, native QQQ, VPTQ_CUDA, GPTQ_TRITON, GPTQ/AWQ ExLlama V2, Marlin/Machete/Swordfish/BitBLAS, and W4A-NVFP4 require NVIDIA CUDA. |
| Linux / Intel XPU | Arc or Datacenter Max | Use a Torch installation exposing XPU; available Torch/fused paths depend on method and shape. |
| Linux / Huawei Ascend | Ascend 910B with `torch-npu` / CANN | Native Torch methods are the documented route. Follow the device vendor's environment requirements. |
| Linux / Intel or AMD CPU | AVX/AMX entries in the support matrix | Portable Torch first; optimized INT8, ATen INT4, AVX512-BF16, and other paths have their own feature checks. |
| Linux / Tenstorrent | Qualified Blackhole p300c stack, isolated CPython 3.12 environment | Packed 4-bit GPTQ through `GPTQ_TT_XLA` or explicit native `GPTQ_TTNN`, BF16 activations. Use the [dedicated runtime manifest and installer](Tenstorrent#install-the-tenstorrent-runtime), whose CPU Torch/PJRT pins differ from the normal base requirements. |
| CPU / Tenstorrent block-float formats | `bf8_b`, `bf4_b`, `bf2_b` on ordinary CPUs | Packed block-float execution is separate from owning Tenstorrent hardware or a TTNN/PJRT runtime. See [Tenstorrent](Tenstorrent). |
| macOS / Apple Silicon | M1+ | Torch MPS/CPU, or optional MLX conversion/native MLX quantization. MLX requires Apple Silicon and Metal availability. |
| Windows 11 / NVIDIA or CPU | NVIDIA/CPU entries in the support matrix | The README lists Torch. Do not assume the Linux CUDA-kernel matrix applies unchanged. |

Install the Torch distribution appropriate to your driver, accelerator, OS, and Python version, following the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). GPT-QModel's base requirement is a Torch version lower bound, not a universal CUDA/ROCm wheel index or driver minimum. The repository's uv configuration sets `torch-backend = "auto"`; confirm the installed build instead of assuming that a resolver chose the desired accelerator.

On ROCm, PyTorch uses the `torch.cuda` API and device names such as `cuda:0`; inspect `torch.version.hip` to distinguish a HIP build from NVIDIA CUDA. **AMD support requires ROCm >= 10.1** (`MIN_ROCM_VERSION` in `gptqmodel/utils/rocm.py`, checked through `torch.version.rocm`); older releases are unsupported, and `import gptqmodel` or model loading logs a `warn_unsupported_rocm()` upgrade warning rather than hard-failing. ROCm 10.1 ships HIP 7.16, so `torch.version.hip` is the HIP runtime version, not the ROCm release. ROCm pip SDK installations exposing `_rocm_sdk_core` as `ROCM_HOME` need the matching `rocm-sdk-devel` package and `rocm-sdk init` before JIT builds, as documented in the README. `gptqmodel/utils/arch.py` classifies `gcnArchName` values per device (`cdna4`/`rdna4`/`rdna3`/`other`); never classify AMD hardware with `torch.cuda.get_device_capability()`, which returns an unrelated numeric pair on ROCm.

ROCm JIT builds keep HIP/Torch include discovery separate from NVIDIA wheel headers. NVIDIA Python-wheel headers are not appended to `hipcc` include paths even when NVIDIA packages are installed: mixing their `vector_types.h`/`cuda_runtime.h` with HIP headers causes conflicting vector-type aliases. Do not work around a HIP build error by adding CUDA wheel headers.

ExLlamaV2 GPTQ/AWQ and VPTQ CUDA availability/registry gates reject ROCm **before** attempting a JIT build. VPTQ additionally requires an available NVIDIA CUDA device for building/prewarming. A working hipcc toolchain cannot enable these CUDA-only kernels; use AUTO or the method-specific Torch backend instead.

AllSpark adds an explicit W8A16 route for NVIDIA compute capability 8.0–12.0 and ROCm **gfx1200/gfx1201**. This does not extend support to every RDNA4 GPU; see the group size, layout, and shape constraints in [Inference Backends](Inference-Backends).

Its CUDA JIT build resolves cuBLAS to an absolute library path from the toolkit or NVIDIA wheel directories, including versioned files such as `libcublas.so.13` when `libcublas.so` is absent. This avoids `cannot find -lcublas` on supported wheel-based installations; if no library resolves, the linker retains `-lcublas`. A compatible compiler/toolkit and the usual AllSpark hardware checks are still required. See the [linker helper](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/allspark.py).

The experimental W4A FP8 stream requires Linux CUDA SM89+ and Triton with the Gluon `mma_v2` FP8 GEMM (the API first appears in Triton 3.6.0); activation packing runs on older Triton builds, but the GEMM launch raises a named error. The NVFP4 stream documents the GB10/SM121 path; its validator requires compute capability >=12.1 and native Torch FP4/block-scaled GEMM APIs, and its plain-`tl.jit` packer does not need Gluon. These are **not** the requirements for ordinary GPTQ W4A16. See [FP8 and NVFP4](FP8-and-NVFP4).

### Install from source

```bash
git clone https://github.com/ModelCloud/GPTQModel.git
cd GPTQModel
git checkout --detach 814e5240f2aa9b5c9015c2681931af5a9670d38d
python -m pip install -v .
```

The checkout pins the source revision documented on this page; omit it only when intentionally installing another revision and checking that revision's API and requirements.

On Debian/Ubuntu systems where Python development headers are missing, the README lists the system package:

```bash
apt install python3-dev
```

Installing system packages requires the appropriate OS permissions. Other operating systems use their own compiler and Python-header installation procedures. Native JIT extensions additionally require the relevant C++/CUDA/HIP toolchain; installing Python headers alone is not a complete GPU build setup.

ROCm GPTQ and AllSpark HIP JIT builds stage their source trees into the writable build cache before hipification, so generated HIP files do not modify a checkout or require writable site-packages. Fingerprinting reads authoritative sources without staging writes; staging happens under the cross-process build lock and replaces the current tree, dropping deleted files instead of retaining stale headers. A waiter that times out does not modify another process's staged sources. Keep the configured build cache outside the source tree and writable; this does not remove compiler/SDK requirements. See [HIP JIT source staging](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/hip-jit-source-staging.md).

An optional dependency can be selected for a source installation in the same way as a wheel installation:

```bash
python -m pip install -v ".[triton]"
```

For developer tooling:

```bash
python -m pip install -v ".[test,quality]"
```

There is no need to copy older installation flags merely because an old release used setup-time CUDA compilation. In this revision, package installation and runtime JIT extension builds are distinct stages.

### Optional extras: exact names and requirements

Extras install Python packages; they do not promise that the backend accepts your model or hardware.

| Extra | Packages declared in `pyproject.toml` | Purpose / caveat |
| --- | --- | --- |
| `bitsandbytes` | `bitsandbytes>=0.50.2` | Native BitsAndBytes 4-/8-bit recipes |
| `gguf` | `gguf>=0.19.0`, `llama-cpp-python>=0.3.37` plus NumPy with Python-version-specific minimums | The `gguf` package supports [standalone GGUF packaging](GGUF#export-a-standalone-gguf-file-for-llamacpp) and Transformers' GGUF integration, and supplies the `MXFP4` and `NVFP4` types. Native ggml 1.0 uses the shared libraries bundled with llama-cpp-python. |
| `triton` | `triton>=3.8.0` on Python <3.15 | Triton kernels, including paths that explicitly require Triton |
| `mlx` | `mlx>=0.32.4`, `mlx_lm>=0.32.2` | Apple Silicon / Metal |
| `media` | `requests>=2.34.2`, `pillow>=13.0.0`, `torchvision>=0.29.2`, `timm>=1.0.22`, `einops>=0.8.1` | Image calibration, HTTP(S) media downloads through GPT-QModel's fetch helper, and vision components such as those in DeepSeek-VL2, LLaVA-Qwen2, legacy MiniCPM-V, OpenVLA, Phi-4 multimodal, ZDTaichu5 and InternS1. Install a torchvision build that matches your Torch. |
| `video` | `torchvision>=0.29.2`, `opencv-python-headless>=4.10.0.84`, `qwen-vl-utils>=0.0.14` | Video inputs for multimodal ports |
| `decord` | `decord>=0.6.0` | Optional decord video reader |
| `audio` | `librosa>=0.11.0`, `scipy>=1.15.0`, `soundfile>=0.13.1` | Audio inputs for multimodal ports |
| `minicpm-o` | `librosa>=0.11.0`, `soundfile>=0.13.1`, `vector-quantize-pytorch>=1.27.15` | MiniCPM-o 2.6 TTS codec |
| `pangu-alpha` | `jieba>=0.42.1` | PanGu-α tokenizer |
| `moses` | `sacremoses>=0.2` | Original XLM and BioGPT vocabularies |
| `roformer` | `rjieba` | RoFormer segmentation |
| `marlin-cuda12` | `nvidia-cuda-runtime-cu12==12.9.79`, `nvidia-cublas-cu12==12.9.2.10`, `nvidia-cusparse-cu12==12.5.10.65`, `nvidia-cusolver-cu12==11.7.5.82` | CUDA 12 wheel-provided runtime/developer headers; does not install a local `nvcc` |
| `marlin-cuda` | `nvidia-cuda-runtime>=13.2`, `nvidia-cublas>=13.4`, `nvidia-cusparse>=12.7`, `nvidia-cusolver>=12.2` | CUDA 13+ wheel-provided runtime/developer headers compatible with Torch 2.15's CUDA 13 pins. Install a matching local `nvcc` separately. |
| `hf` | `optimum>=2.3.0` | Hugging Face integration. Install `accelerate` for plain Transformers AWQ loads, Transformers `device_map` dispatch, or `Trainer`. Native `GPTQModel.load()` uses [WeightLoader placement](Loading-and-Inference#device-placement). See [Hugging Face Integration](HuggingFace-Integration#loading-through-gpt-qmodel-and-transformers). |
| `eval` | `Evalution>=0.0.22` | [Benchmark evaluation](Evaluation#evalution-the-current-benchmark-path) with native device placement |
| `openai` | `uvicorn>=0.54.0`, `fastapi>=0.161.1`, `pydantic>=2.14.1` | OpenAI-compatible serving dependencies |
| `test` | `pillow>=13.0.0`, `requests>=2.34.2`, `jieba>=0.42.1`, `pytest>=9.1.1`, `pytest-timeout>=2.4.0`, `parameterized>=0.9.0` | Tests |
| `quality` | `ruff==0.14.2` | Code quality tooling |

Examples:

```bash
python -m pip install -v "gptqmodel[bitsandbytes]"
python -m pip install -v "gptqmodel[triton]"
python -m pip install -v "gptqmodel[mlx]"
```

Run only the commands relevant to the chosen environment. The base Python lower bound is not an optional-backend support matrix. There is no `vllm` or `sglang` extra at this revision: an engine extra is published only when a release's Torch pin intersects the core requirements on a supported Python.

In 7.15.0, `media` replaces the `vision` and `remote-media` extras. Pillow and requests are optional for core text installs. In the [source checkout](#install-from-source), use `python -m pip install -v ".[media]"` for image inputs or GPT-QModel's HTTP(S) media downloads. For a PyPI install, use `python -m pip install "gptqmodel[media]"`. [Main-branch package metadata](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/pyproject.toml)

Some multimodal definitions load a processor when `GPTQModel.load()` constructs the wrapper, even for text-only prompts. For example, Kimi-K2.5 loads its processor at that point and needs torchvision. Importing the bundled Kimi-K2.5 config and model classes alone leaves that dependency unloaded. LFM3-VL, Nemotron Omni and UnlimitedOCR also defer torchvision-backed media imports until processor loading. See the [Kimi-K2.5 definition](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/definitions/kimi_k25.py) and [processor binding](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/kimi_k25/native.py).

You can import the dots.ocr config, model and tokenizer classes without `torchvision`, `timm` or `einops`. Install the `media` extra before calling `GPTQModel.load()` for dots.ocr. The wrapper loads `DotsVLProcessor`, which imports `torchvision` even for text-only prompts. See the [dots.ocr definition](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/definitions/dots_ocr.py) and [lazy processor imports](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/dots_ocr/__init__.py).

Phi-4 multimodal uses its bundled processor, which imports `torchvision` from the `media` extra at load time. Audio inputs that need resampling also require SciPy from the `audio` extra. [Phi-4 definition](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/definitions/phi4.py) · [Processor](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/phi4/processing_phi4.py)

Legacy MiniCPM-V, OpenVLA, and ZDTaichu5 check for `timm>=1.0.22` before building the vision tower and raise `ImportError` if the version is missing or too old. Install the `media` extra using a torchvision build that matches Torch. SGLang 0.5.10.post1 pins `timm==1.0.16` and needs its own environment if you also use these ports. [Vision dependency guard](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/dependency.py) · [Dependency compatibility](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/transformers5-model-ports.md#optional-dependencies)

Install `gptqmodel[media]` to load a multimodal Gemma 3n checkpoint (`gemma3n`). Its vision tower is constructed at model load and uses `timm`, including when the prompts are text-only. The `media` extra declares `timm>=1.0.22`. Importing the bundled Gemma 3n and TimmWrapper configs leaves `timm` unloaded. When loading a non-custom vision config that needs to infer ImageNet labels, GPT-QModel checks the minimum version before importing the label utilities. [Gemma 3n model](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/gemma3n/modeling_gemma3n.py) · [Gemma 3n config](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/gemma3n/configuration_gemma3n.py) · [TimmWrapper config](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/timm_wrapper/configuration_timm_wrapper.py)

### Backend-specific dependency and build notes

| Backend / integration | What to install or provide | Important distinction |
| --- | --- | --- |
| Portable GPTQ/AWQ Torch | Base GPT-QModel plus the correct Torch build | A baseline for diagnosing packed-layout/device issues; not necessarily the fastest path |
| BitBLAS | The `bitblas` extra was withdrawn | BitBLAS 0.1.0.post1 depends on CUDA 12's `libnvrtc.so.12` and fails to import on CUDA 13-only systems. For standard GPTQ or AWQ checkpoint layouts, see [compatible inference backends](Inference-Backends#format-specific-loader-branches). |
| ExLlama V2 | Bundled source integration plus C++/CUDA build prerequisites and Ninja | There is no `exllama` or `exllamav2` extra in this `pyproject.toml`. The integration uses first-use `torch.ops` JIT builds. Its GPTQ/AWQ kernel declarations exclude ROCm despite HIP-related build code. |
| ExLlama V3 / EXL3 | Bundled integration and compatible CUDA/HIP toolchain | There is no `exl3` extra in this revision. EXL3 quantization uses the ExLlama V3 integration; `EXL3_TORCH` is an inference alternative, not the EXL3 quantizer. The automatic compact 2-bit tile encoder fits GPUs with 64 KiB per-block shared memory, including RDNA4; other unsupported bitrates fail with required/available byte counts. |
| Marlin | GPTQ and AWQ require an NVIDIA GPU with compute capability **8.0 or newer**, matching CUDA headers and libraries, a local `nvcc`, a C++ compiler, and Ninja | CUDA runtime wheels supply only part of the build toolchain |
| AllSpark | Bundled CUDA or RDNA4 HIP sources plus the matching compiler/toolkit, C++ compiler, and Ninja | Explicit `BACKEND.ALLSPARK`; no separate extra. GPTQ/GPTQ_V2 or AWQ GEMM, 8-bit on both platforms. Use per-channel weights or groups of 32, 64 or 128 that divide the input width. CUDA and HIP repacking layouts differ. |
| vLLM | No bundled extra; install vLLM in a separate environment aligned with its own pins | Engine support for a method/layout is independent of native GPT-QModel support |
| SGLang | No bundled extra; check [engine version compatibility](Serving#installation-and-version-boundaries) | Adapter availability does not imply that the engine can share the core environment |
| MLX | `gptqmodel[mlx]` on Apple Silicon with Metal available | Converted/native MLX runtime, not a CUDA backend |

EXL3 quantization no longer needs `pydantic`: the memory-inspection helper imports it optionally inside `list_gpu_tensors()`. It remains a dependency of the separate `openai` serving extra, not an EXL3 base-install requirement.

Marlin's build helper chooses its missing-header hint from `torch.version.cuda`: CUDA major 12 maps to `marlin-cuda12`; major >=13 maps to `marlin-cuda`. Choose the matching command, not both:

```bash
# For a CUDA 12 Torch environment missing the relevant developer headers:
python -m pip install "gptqmodel[marlin-cuda12]"

# Alternative for a CUDA 13+ Torch environment:
python -m pip install "gptqmodel[marlin-cuda]"
```

The checked headers include `cuda_runtime_api.h`, `cusparse.h`, `cublas_v2.h`, `cublasLt.h`, and `cusolverDn.h`. The helper still requires a local `nvcc` on `PATH`. The shared `is_nvcc_compatible()` check tests for nvcc >=12.8 when choosing supported build flags; it is not a declaration that every backend, every Torch build, or every GPU has the same CUDA minimum. Use a mutually compatible Torch/toolkit/driver combination.

The shared Torch ops loader caches JIT builds under `torch_extensions/` in the GPT-QModel cache root. That root is `$GPTQMODEL_CACHE_DIR`, then `$XDG_CACHE_HOME/gptqmodel`, then `~/.cache/gptqmodel`. To move only the build directories, set `GPTQMODEL_TORCH_EXTENSIONS_DIR`. Extension-specific build overrides take precedence. The loader can use a compatible cached binary from a read-only cache. Builds acquire a cross-process lock and need write access. To deploy a read-only cache, populate it in a matching environment before mounting it. If the required binary is missing, use a writable cache or prebuild the extension. [Build, JIT and cache controls](Troubleshooting-and-FAQ#build-jit-and-cache-controls) · [Torch ops loader](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/cpp.py)

HIP extension cache identity includes the HIP version and effective gfx targets. An explicit `PYTORCH_ROCM_ARCH` is split on spaces/semicolons, sorted and deduplicated while preserving feature suffixes such as `:xnack+`; otherwise targets come from all visible devices' `gcnArchName`. A build without a discoverable target has a distinct marker. This avoids reusing a binary across different gfx targets that share the same coarse CUDA capability pair, and may cause a fresh first-use build for a newly distinguished target. See [JIT cache fingerprinting](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/cpp.py).

Common Torch JIT failure diagnostics include the resolved `ninja`/`cmake` paths and version probes. For Conda environments, check the reported `CONDA_PREFIX`/`PATH_hint`: an installed Ninja executable is unusable when the environment's `bin` (or Windows `Scripts`) directory is absent from `PATH`. Install Ninja or expose that directory in the same shell that launches Python.

See [Kernel Backends Reference](Kernel-Backends-Reference) and [Troubleshooting and FAQ](Troubleshooting-and-FAQ) for detailed contracts and diagnostics.

### 🧱 Tenstorrent formats: CPU helper versus package extensions

`bf8_b`, `bf4_b`, and `bf2_b` have CPU implementations; they are not generic IEEE FP8/FP4/INT2 names. Native Tenstorrent runtime installation is a separate route. The standalone **`ttbfp` Makefile helper** in the public source builds `libttbfp.so` with `make` (C++/OpenMP), with its NumPy Python interface; `make cuda` is optional. This is not the same build as the package's first-use JIT block-float extensions. Installing GPT-QModel does not run the standalone Makefile, and rebuilding that library does not rebuild a package JIT cache. Follow the [helper README](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_ext/ttbfp/README.md#5-build-and-test) for that path, or [Tenstorrent](Tenstorrent) for native devices and portable checkpoint loading.

### Defaults and compatibility decisions

| Setting | Current GPTQ default / rule | Why it matters |
| --- | --- | --- |
| `bits` | `4`; GPTQ accepts 2, 3, 4, 5, 6, 7, 8 | Optimized backends can accept narrower subsets. Five-/six-/seven-bit GPTQ automatically uses `gptq_p`. |
| `group_size` | `128` | Config accepts a positive value or `-1`; fresh GPTQ with `-1` requires `act_group_aware=False`. A backend can reject unsupported groups or shapes. |
| `sym` | `True` | Not every backend accepts asymmetric weights. AWQ examples commonly set `False` explicitly. |
| `desc_act` | Declared `None`, resolves to `False` for GPTQ | This is activation ordering, not activation precision. |
| `act_group_aware` | Resolves to `True` for GPTQ | Explicit `desc_act=True` disables the default group-aware policy; explicitly enabling both is rejected. |
| `pack_dtype` | `torch.int32` | A packed container dtype; it is not the effective weight width. |
| `format` | `gptq` | New quantization with legacy `FORMAT.MARLIN` is rejected. Use GPTQ output plus a Marlin runtime when supported. |
| `activation` | `None` | Ordinary GPTQ is not automatically the experimental FP8/NVFP4 activation path. |
| `backend` | `BACKEND.AUTO` in the public load and quantize APIs | Auto selection does not install optional packages or override format/hardware incompatibilities. |

`BACKEND.TORCH` is a legacy generic identifier normalized according to method. Prefer explicit `GPTQ_TORCH`, `AWQ_TORCH`, or another method-specific identifier when diagnosing a workflow. `AUTO_TRAINABLE` and `PROFILE` are separate runtime choices, not quantization methods. See [Inference Backends](Inference-Backends).

The repository's BitsAndBytes recipe warns that FP16 scale casting and compressed 4-bit statistics can cause reload issues. Its conservative NF4/FP4 recipe disables statistics compression and reloads with `dtype=torch.float32`; that reload is not W4A16. Do not silently substitute it into the FP16 quickstart above without retaining its dtype override. See [BitsAndBytes](BitsAndBytes).

For vLLM and SGLang, validate the engine's supported checkpoint method, format, bits, dtype, and hardware before deployment. A native GPT-QModel success does not establish external-engine compatibility. See [Serving](Serving), [HuggingFace Integration](HuggingFace-Integration), and [Packing Formats and Compatibility](Packing-Formats-and-Compatibility).

## Public APIs and implementation internals

### `GPTQModel.quantize_mlx`

The public forwarding signature in `gptqmodel/models/auto.py` is:

```python
@staticmethod
def quantize_mlx(model_id_or_path: str, output_path: str, method: str = "gptq", **kwargs):
    ...
```

It forwards to `gptqmodel/quantization/mlx_native.py`, whose signature supplies the additional defaults:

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

This path accepts `method="gptq"` or `method="awq"`. Native MLX GPTQ validates `bits` in 2, 4, 8 and requested `group_size` in 32, 64, 128. These are separate from the native Torch GPTQ defaults and from `BACKEND.MLX` checkpoint-conversion rules.

### `GPTQModel.load`

Signature copied from `gptqmodel/models/auto.py`:

```python
@classmethod
def load(
        cls,
        model_id_or_path: Optional[str],
        quantize_config: Optional[QuantizeConfig | Dict] = None,
        placement=None,
        device: Optional[Union[str, torch.device]] = None,
        backend: Union[str, BACKEND] = BACKEND.AUTO,
        profile: Union[str, int, PROFILE] = PROFILE.AUTO,
        trust_remote_code: bool = False,
        allow_remote_adapter: bool = False,
        adapter_revision: Optional[str] = None,
        adapter_sha256: Optional[str] = None,
        **kwargs,
):
    ...
```

This is a source-signature excerpt; the typing names are defined/imported in its source module. `dtype` in the quickstart is forwarded through `**kwargs`, not a separately declared argument here. A dict `quantize_config` is normalized through the factory. The loader normalizes backend/profile, detects recognized saved quantization metadata, and dispatches to `from_pretrained` for a dense source or `from_quantized` for a recognized quantized checkpoint.

`trust_remote_code=False` is the default. Model types in the registry use their bundled port, and checkpoint Python is subject to the [two-part permission check](HuggingFace-Integration#model-ports-and-checkpoint-python). Remote adapters use [separate loading controls](Loading-and-Inference#loading-adapters-safely). Use the `load()`, `from_pretrained()` or `from_quantized()` entry point.

### `model.quantize`

Signature copied from `gptqmodel/models/base.py`, with source comments omitted:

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

This mutates the prepared model into a quantized model and returns quantization logs; assign `model = GPTQModel.load(...)`, not `model = model.quantize(...)`. The lifecycle rejects ordinary re-quantization of an already quantized instance and requires a valid configuration. Method-specific processing, model module definitions, packing, and finalization are coordinated underneath this API. See [Quantization Lifecycle](Quantization-Lifecycle), [Looper Processors](Looper-Processors), and [Model Definitions and Module Tree](Model-Definitions-and-Module-Tree).

### Save and generation

`BaseQModel.save` dispatches to quantized saving when `self.quantized` is true; quantized writing is implemented in `gptqmodel/models/writer.py`. Use the save API rather than manually copying only one weight file: the checkpoint's configuration and associated files must remain consistent with its tensors.

The save signature in `gptqmodel/models/base.py` is:

```python
def save(
        self,
        save_dir: str,
        safetensors_metadata: Optional[Dict[str, str]] = None,
        max_shard_size: Optional[Union[int, str]] = DEFAULT_MAX_SHARD_SIZE,
        meta_quantizer: Optional[str] = None,
        eora_path: Optional[str] = None,
        split_by: Optional[str] = None,
        **kwargs,
):
    ...
```

`DEFAULT_MAX_SHARD_SIZE` is `"4GB"` in `gptqmodel/models/_const.py`. This is a checkpoint-sharding default, not a bound on quantization or inference memory.

Use `model.save(save_dir, split_by="layer")` to write per-layer safetensors directories for GPT-QModel. Keep the default `split_by=None` for SGLang deployments. [Checkpoint layouts](Packing-Formats-and-Compatibility#writer-behavior-and-container-files)

The public generation wrapper signature is:

```python
def generate(self, inputs=None, **kwargs):
    ...
```

The wrapper runs under `torch.inference_mode()`. For string inputs or a list of strings it requires a tokenizer, tokenizes with left padding, moves inputs to the underlying model's device, and delegates generation. It also accepts tokenized mappings and tensor inputs. A missing tokenizer makes string generation fail; tokenized inputs need correct device placement. Runtime-specific generation can be used when an external runtime hook is installed.

| Source component | Responsibility |
| --- | --- |
| `gptqmodel/models/auto.py` | Model-family selection and dense/quantized dispatch |
| `gptqmodel/models/base.py` | Quantization entry point, model lifecycle, generation wrapper, save dispatch |
| `gptqmodel/quantization/config.py` | Factory and concrete configs, defaults, method/format validation, calibration requirement query |
| `gptqmodel/utils/calibration.py` | Runtime text/token/chat normalization and batching |
| `gptqmodel/utils/backend.py` | Backend/profile values and compatibility-name normalization |
| `gptqmodel/extension.py` and `gptqmodel/utils/cpp.py` | Extension registry, shared first-use JIT loading and cache policy |
| `gptqmodel/utils/marlin.py`, `gptqmodel/utils/exllamav2.py`, `gptqmodel/exllamav3/ext.py` | Backend-specific native extension builds |
| `gptqmodel/nn_modules/qlinear/mlx.py` | Apple Silicon/Metal and packed-layout validation |

## Troubleshooting and edge cases

| Symptom | What to check first |
| --- | --- |
| Resolver cannot satisfy requirements | Confirm the installed release/source revision and Python markers; do not replace source-declared versions with guessed older pins. Keep external engines isolated. |
| CUDA/HIP device unavailable | Check the actual Torch build, driver/runtime visibility, and `torch.version.cuda` / `torch.version.hip`. A CPU Torch installation is not made GPU-capable by a backend enum. |
| First load is slow or fails to compile | Check Ninja, C++ compiler, Python headers, CUDA/HIP compiler and headers, target architecture, and compiler error output. Distinguish a fresh JIT build from model download time. |
| Marlin missing headers | Install matching local developer headers or the matching CUDA extra; still provide `nvcc`. Marlin does not run on ROCm. |
| “No compatible kernel” or backend validation error | Inspect method, format, bits, group size, symmetry, activation ordering, pack dtype, floating dtype, dimensions, and device together. Try the matching native Torch backend if that combination is supported. |
| `act_group_aware=True` requires `group_size > 0` | For per-output-channel GPTQ, use `GPTQConfig(group_size=-1, act_group_aware=False)`. Config acceptance of `-1` alone does not disable ordering. |
| Calibration empty or too short | Pass a collection of supported samples, not one string or a flat integer sequence; check length-filter logs and finite dataset selection. |
| Quantization OOM | Begin with batch size 1, shorten calibration sequences, and inspect offload/multi-GPU controls. Quantization working memory can exceed inference memory. |
| Saved model generates poor answers | Establish an unquantized baseline with identical tokenizer/prompt formatting and evaluate on held-out data; do not diagnose quality solely from one generated sentence. |
| A native model fails in an external engine | Check that engine's exact format/method/dtype/hardware support, not merely the native backend table. |

`device` and `placement` control where weights run. `backend` selects the implementation. See [device placement](Loading-and-Inference#device-placement). Do not confuse either with a format conversion. Never “fix” incompatibility by changing only saved `format`, `bits`, `group_size`, `sym`, or `desc_act` metadata: packed tensors must match their metadata.

For memory placement and offload, see [Memory Offload and Multi-GPU](Memory-Offload-and-Multi-GPU). For broad diagnostics, see [Troubleshooting and FAQ](Troubleshooting-and-FAQ).

## Source files

Paths are relative to the [verified source revision](https://github.com/ModelCloud/GPTQModel/tree/814e5240f2aa9b5c9015c2681931af5a9670d38d):

- `README.md` — installation commands, hardware matrix, optional-engine isolation, JIT cache notes, and direct MLX example.
- `pyproject.toml` — Python/build-system declarations, extras, dependency markers, and uv Torch backend setting.
- `requirements.txt` — exact base runtime requirements.
- `setup.py` — package discovery, package data, version lookup, and build revision stamping.
- `gptqmodel_cli.py` and `gptqmodel/cli/` — console launcher, argument parsing, and environment diagnostics.
- `gptqmodel/__init__.py` and `gptqmodel/version.py` — public exports and version.
- `gptqmodel/_banner.py` and `gptqmodel/_build_info.py` — startup banner and revision lookup.
- `gptqmodel/models/auto.py` — `GPTQModel.load`, `from_pretrained`, `from_quantized`, `quantize_mlx`, and checkpoint detection.
- `gptqmodel/models/base.py` — `quantize`, `prepare_dataset`, `generate`, and `save`.
- `gptqmodel/models/_const.py` — default checkpoint shard size.
- `gptqmodel/quantization/gptq.py` — group-aware ordering's positive-group-size requirement.
- `gptqmodel/quantization/mlx_native.py` — native MLX entry-point defaults, calibration and GPTQ validation, CPU-stream Cholesky, and MLX-LM AWQ dispatch.
- `gptqmodel/models/writer.py` — quantized checkpoint writing.
- `gptqmodel/quantization/config.py` — concrete configs, factory dispatch, defaults, export-format contracts, and `requires_calibration_dataset`.
- `gptqmodel/utils/calibration.py` — accepted data forms, context-limit trimming, filtering, sorting, concatenation, and batching.
- `gptqmodel/utils/data.py` — row flattening and padding during calibration batching.
- `gptqmodel/utils/hf.py` — bundled model support detection and remote-code trust normalization.
- `gptqmodel/utils/backend.py` — method-specific backend normalization and profile selection.
- `gptqmodel/extension.py` and `gptqmodel/utils/cpp.py` — native extension registry/JIT loader and toolchain support.
- `gptqmodel/utils/marlin.py` and `gptqmodel/utils/exllamav2.py` — native backend requirements and sources.
- `gptqmodel/exllamav3/ext.py` and `gptqmodel/exllamav3/util/memory.py` — bundled ExLlama V3 extension and optional memory-inspection imports.
- `gptqmodel/nn_modules/qlinear/mlx.py` — MLX hardware/runtime validation.
- `docs/quantization-guide.md` — complete recipes and method-specific caveats.

## See also

- [What is Quantization?](What-Is-Quantization)
- [QuantizeConfig Reference](QuantizeConfig-Reference)
- [Quantization Lifecycle](Quantization-Lifecycle)
- [Loading and Inference](Loading-and-Inference)
- [Inference Backends](Inference-Backends) and [Kernel Backends Reference](Kernel-Backends-Reference)
- [Packing Formats and Compatibility](Packing-Formats-and-Compatibility)
- [MLX Apple Silicon](MLX-Apple-Silicon)
- [Serving](Serving) and [HuggingFace Integration](HuggingFace-Integration)
- [Evaluation](Evaluation)
- [Developer Guide](Developer-Guide)
- [Troubleshooting and FAQ](Troubleshooting-and-FAQ)
