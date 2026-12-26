# Inference backends ⚡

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

Select and tune execution with `backend=BACKEND.MARLIN` or a typed configuration such as `backend=MarlinConfig(fp32=False)`. Shared quantizer/worker controls use `runtime=RuntimeConfig(...)`; legacy `kernel=...` remains supported with enum/string selectors. See [typed backend configurations](#typed-backend-configurations) and [policy ownership](QuantizeConfig-Reference#kernel-policy). These settings are not environment variables.

<a id="inference-backends"></a>

Choose the runtime that executes an already-quantized model. This page is for people loading checkpoints, selecting a backend for their hardware, and diagnosing why a seemingly compatible kernel is rejected.

## 🧭 Choose and understand

A backend is an execution choice. It does not replace the quantization algorithm or redefine the saved tensor layout. If those are still undecided, start with [Choosing a Method and Dtype](Choosing-a-Method-and-Dtype) and [Dtypes and Formats](Dtypes-and-Formats).

| Path | Choose this when | Consider another path when |
| --- | --- | --- |
| `BACKEND.AUTO` | You want compatibility validation plus the source’s declared priority order. | You require a particular validated kernel for a controlled comparison; AUTO does not time alternatives. |
| A method-specific Torch backend | You need a portable reference or to isolate an optional-extension failure. | You require a feature or layout that its own validator rejects. |
| An explicitly named optimized kernel | You have checked its exact device, shape, format, dtype, and dependency contract. | You only know that the GPU supports CUDA or that Triton is installed. |
| MLX / vLLM / SGLang | You deliberately want that runtime’s conversion or serving integration. | You expect every local qlinear option to apply unchanged to an external engine. |

**Before you begin:** record the checkpoint’s method, format, bits/group size, activation dtype, actual device family/ordinal, and whether loading is sharded or uses CPU offload. Those inputs determine compatibility together.

| Hardware family | How to read the support claims |
| --- | --- |
| NVIDIA CUDA | `DEVICE.CUDA` declares the family; architecture restrictions still apply. |
| AMD ROCm | Require `DEVICE.ROCM` explicitly. Torch HIP may use `cuda:N` at the runtime boundary. GPTQ Triton is not a ROCm path merely because AWQ/GGUF have some ROCm Triton implementations. |
| CPU, Intel XPU, Apple Silicon, Tenstorrent | Use the specific backend and layout contract below; a family name alone cannot select a compatible consumer. |

| Reading level | Start here |
| --- | --- |
| Choose / understand | [Concepts](#concepts), [hardware/format requirements](#hardware-dependency-and-format-requirements) |
| Use it | [Load and select](#loading-and-selecting-a-backend), then [diagnose rejections](#pitfalls-and-diagnosis) |
| Go deeper | [AUTO selection](#how-auto-selection-works), [full enum reference](#complete-backend-enum-reference), [initialization](#packing-conversion-and-runtime-initialization), and [kernel contracts](Kernel-Backends-Reference) |

Declared support, a successful import, and an actual-device numerical/performance qualification are different kinds of evidence. The tables below document source contracts.

Guide source: [backend.py](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/backend.py), [importer.py](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/importer.py).

### Overview

GPT-QModel separates the **quantization method**, the **checkpoint format**, and the **inference backend**. A method describes how the weights were quantized; a format describes the tensors stored on disk; a backend selects the implementation that consumes those tensors. Choosing a different backend does not, by itself, turn an AWQ checkpoint into GPTQ or change its quantization quality.

This reference describes the source at commit [`cef22713c`](https://github.com/ModelCloud/GPTQModel/tree/cef22713c6af31a04abb8496cb2306f64e67479e). Hardware gates below are implementation requirements, not general claims about what an architecture could theoretically execute. In particular, Machete is **Hopper-only**, Swordfish checks specific Blackwell targets, and W4A NVFP4 has its own different capability floor.

Use `BACKEND.AUTO` for normal local loading unless a particular kernel is required. AUTO selects the first compatible kernel in a declaration-derived ordering. It does **not** benchmark the model or guarantee the fastest backend for every batch size, prompt length, or device.

## 🚀 Use it

### Loading and selecting a backend

Start with one known checkpoint, an understood device placement, and `BACKEND.AUTO`. Load it successfully before trying a forced backend. For GPTQ, `BACKEND.GPTQ_TORCH` is a method-specific diagnostic path; for AWQ, use `BACKEND.AWQ_TORCH`. Neither is a universal fallback for every format.

After a successful load, use the checkpoint’s tokenizer/processor for generation and compare a short representative task. An available backend is not a quality or throughput measurement; benchmark only after checking output correctness and memory behavior.

```python
from gptqmodel import BACKEND, GPTQModel

# Replace with a compatible, already-quantized checkpoint.
# To diagnose a native-kernel issue, change this to BACKEND.GPTQ_TORCH.
backend = BACKEND.AUTO
model = GPTQModel.load(
    "/models/my-gptq-checkpoint",
    backend=backend,
)
```

The model-level loading signature is:

```python
def load(
        cls,
        model_id_or_path: Optional[str],
        quantize_config: Optional[QuantizeConfig | Dict] = None,
        placement=None,
        device: Optional[Union[str, torch.device]] = None,
        backend: Backend = BACKEND.AUTO,
        profile: Union[str, int, PROFILE] = PROFILE.AUTO,
        trust_remote_code: bool = False,
        allow_remote_adapter: bool = False,
        adapter_revision: Optional[str] = None,
        adapter_sha256: Optional[str] = None,
        fuse: bool = False,
        p2p: Optional[Union[P2PConfig, Dict]] = None,
        kernel: Optional[Union[KernelConfig, Dict]] = None,
        module_tree: Optional[Union[str, List[Any], tuple]] = None,
        runtime: Optional[RuntimeConfig] = None,
        **kwargs,
):
    ...
```

String names can be normalized by `normalize_backend`. Prefer method-specific enum members in new code: `GPTQ_TORCH` or `AWQ_TORCH` is less ambiguous than the legacy `TORCH` spelling. In generic local qlinear selection, explicit selection is a requirement, not a hint: a failed hardware, format, dtype, or dependency check raises an error instead of silently choosing a different backend. Model-level loader branches can take a different path before this selector runs; the native Q1_0 GGUF FAST profile described below is one such exception.

### Typed backend configurations

The `Backend` annotation accepts a string, `BACKEND` member, or concrete `BackendConfig`. A configuration selects a fixed backend and validates its tuning options before loading. `BackendConfig` itself is abstract; concrete configurations are frozen dataclasses. Import them from `gptqmodel.backend` or `gptqmodel`.

```python
from gptqmodel import CalibrationConfig, GPTQModel, QuantizeConfig
from gptqmodel.backend import MarlinConfig, RuntimeConfig

# A compatible GPTQ checkpoint on supported NVIDIA hardware.
model = GPTQModel.load("/models/my-gptq-checkpoint", backend=MarlinConfig(fp32=False))

qcfg = QuantizeConfig(bits=4, runtime=RuntimeConfig(max_packers=2))
source = GPTQModel.load(
    "/models/source-model", quantize_config=qcfg, backend=MarlinConfig(),
)
# source.quantize(CalibrationConfig(dataset=calibration_dataset)) uses the default GPTQ packer.
```

`MarlinConfig()` uses the same execution defaults as `BACKEND.MARLIN`. The same typed `backend=` argument is accepted by `from_pretrained()`, `from_quantized()`, and `model.quantize()`.

With the default `backend=BACKEND.AUTO`, `quantize()` reuses a typed, enum, or string backend selected during source loading if packing selection accepts it. An unavailable or incompatible retained backend, including `AUTO_TRAINABLE` when it finds no compatible packer, triggers a warning and the method's default packing backend. Weight-only export to AWQ GEMM also requires the retained packer to support every requested bit width. Setting `backend=` explicitly on `quantize()` overrides the load choice and goes directly through packing validation. See the [packing backend resolver](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/models/base.py).

| Configuration | Fixed backend | Options and defaults |
| --- | --- | --- |
| `MarlinConfig` | `MARLIN` | `fp32=True` |
| `TorchConfig` | `GPTQ_TORCH` | `streaming=False`, `stream_tile=512`, `triton_dequant=None`, `rocm_gemv=True`, `rocm_gemm=True` |
| `AwqTorchConfig` | `AWQ_TORCH` | Default selection; no tuning fields |
| `AwqGemmConfig` | `AWQ_GEMM` | `fp32_accum=True`, `fused_splitk_reduce=True` |
| `AwqTritonConfig` | `AWQ_GEMM_TRITON` | `fp32_accum=True`, `schedule="auto"` (`"legacy"` also accepted) |
| `SwordfishConfig` | `SWORDFISH` | `dense_m=0`, `deterministic=False` |
| `GGUFTorchConfig` | `GGUF_TORCH` | [GGUF fused controls](GGUF#runtime-controls-and-edge-cases), with the `gguf_` prefix omitted |
| `GGUFCPPConfig` | `GGUF_CPP_CPU` | GGUF fused controls plus `native_matmul=None`, `threads=None` |
| `GGUFCUDAConfig` | `GGUF_CPP_CUDA` | Default selection; no tuning fields (ggml-cuda does not use Torch fused-forward controls) |
| `EXL3CUDAConfig` | `EXL3_EXLLAMA_V3` | `fp16_gemv=False`, `fused_gemm=False`, `int8_gemv=0`. The INT8 GEMV setting also applies to [native RDNA4 inference](EXL3#native-rocm-inference). See [native CUDA execution options](EXL3#native-cuda-execution-options). |
| `ParoCUDAConfig` | `PARO_CUDA` | `fp32_accum=True`, `fused_splitk_reduce=True`, `cache_runtime_dtype=False`, `auto_cache_bf16_runtime_dtype=True`, `cache_rotation_dtype=False`, `auto_cache_bf16_rotation_dtype=True`, `cpu_avx512=True` |
| `ParoTritonConfig` | `PARO_TRITON` | Paro options plus `autotune=True`, `autotune_warmup=2`, `autotune_iters=4`, `autotune_margin=0.05`, `decode_max_rows=8` |
| `BitsAndBytesConfig` | `BITSANDBYTES` | `cpu_packed=False`, `cpu_int8_dense=True`, `triton=False` |
| `TTBlockFloatConfig` | `TT_BLOCKFLOAT` | `cublas=True` |

Backends without a typed configuration still use enum/string selectors. All existing method, layout, device, dtype, and shape checks remain in force; tuning an option does not widen hardware support.

Use `runtime=RuntimeConfig(...)` on a loader, or `QuantizeConfig(runtime=...)`, for shared controls such as `max_packers`, `cpu_workers`, `cuda_workers`, `pool_intraop_threads`, and `gptq_fused_block_update`. It must be a `RuntimeConfig` instance, not a dictionary. Typed `backend=` plus caller-supplied legacy `kernel=` raises `ValueError`, including a legacy policy on the quantization config. `runtime=` plus legacy `kernel=` also raises. Existing `kernel=KernelConfig(...)` and dictionaries remain valid with enum/string backend selectors.

Each quantized linear snapshots a fresh policy at construction. Later loads and changes to the caller's legacy policy do not retune existing modules. Shared quantizer/host utilities still have a process fallback; this API does not isolate concurrent quantizations using different shared runtime settings. See [policy lifetime](QuantizeConfig-Reference#kernel-policy) and the [source reference](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/backend-selection.md).

Reusing a `QuantizeConfig` with a typed backend keeps caller-supplied `kernel`/`runtime` settings separate from the generated execution policy. An implicit typed policy is not written into `QuantizeConfig.kernel` or mistaken for a conflicting legacy policy on the next load. Explicit loader settings replace the matching config field; conflicts still raise across both arguments and config fields. Replacing a retained typed backend with an enum/string selection clears the retained typed choice.

For a dense source load, `quantize(backend=BACKEND.AUTO)` inherits an explicit load-time backend whether supplied as a typed config, enum, or string. An explicit quantize-time enum/string backend is a one-call override; it does not replace the remembered enum/string load choice. Loading with AUTO clears that remembered explicit load choice. If the inherited backend is unselectable for packing, AUTO uses the method default. Explicit quantize-time backend requests use normal packing validation. See [backend selection](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/backend-selection.md).

Forward dispatch also uses the module snapshot: BitsAndBytes passes its own `bitsandbytes_triton` policy into the fused-path eligibility check, and Paro Triton passes its own `fp32_accum` into decode/prefill GEMM. Constructing another model with a different global policy therefore does not change those decisions for an existing module. Low-level calls without an explicit policy retain the process fallback; shape/device/dtype gates still apply.

For projections that use `BaseQuantLinear.empty_linear_output()`, including `SinqLinear` and `QQQTorchLinear`, `out_features=0` returns an empty tensor of shape `x.shape[:-1] + (0,)` even when rows are present. The helper checks the input width, skips weight decoding and applies any attached adapter once. Backpropagation gives a trainable input a zero gradient of its original shape.

`GPTQ_TORCH` accepts empty batches when the last dimension equals `in_features` and returns an empty result with the same batch dimensions and `out_features` as the last dimension. An input with a zero-width feature dimension raises a shape error.

On CPU, the ATen, fused Torch and AVX512 linears for GPTQ and AWQ skip weight decoding and multiplication for zero rows or zero output columns. The first eligible inference call still prepares the packed layout. The result keeps the input dtype and leading dimensions, with `out_features` as the last dimension. An attached adapter runs once, and backward supplies zero gradients for trainable inputs, scales and bias. With rows present and a positive output width, the input width must be positive. [Empty CPU projections](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/kernel-dispatch-cpu.md#empty-cpu-projections)

`GPTQ_TRITON` uses the same empty-batch path as `GPTQ_TORCH` in both training and evaluation. When an expert receives no tokens, both backends skip weight decoding. With autograd enabled, backward produces zero gradients for trainable scales, bias and LoRA parameters even when the input is frozen. [TorchLinear forward](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/torch.py#L877-L910) · [TritonV2Linear forward](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/tritonv2.py#L176-L183)

`SinqLinear` and `TorchFP8Linear` also skip dense weight decoding for inputs with zero rows and the expected feature width. They preserve the leading dimensions, apply any attached adapter and return an empty output of width `out_features`. Backward produces zero gradients for trainable scales and bias, as well as trainable SINQ offsets or FP8 weights. [Empty-batch tests](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/tests/test_empty_batch_sinq_fp8_10336.py)

For zero-row inputs, `FITQLinear`, `MacaqLinear`, `TetraLinear`, `VPTQLinear` and `VPTQCudaLinear` call an attached adapter exactly once per forward and return an empty tensor of shape `x.shape[:-1] + (out_features,)`. [Adapter call-count tests](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/tests/test_empty_batch_adapter_once_10337.py)

For an AWQ GEMM checkpoint, the portable alternative is `BACKEND.AWQ_TORCH`, not `GPTQ_TORCH`. For GGUF, EXL3, FP8, VPTQ, QQQ, or bitsandbytes, use the matching family in the tables below. See [Loading and Inference](Loading-and-Inference) for generation and [Packing Formats and Compatibility](Packing-Formats-and-Compatibility) for serialization.

Legacy `KernelConfig` requests are copied at backend resolution, not only when a quantized linear is constructed. Mutating the caller's object after `resolve_backend_config()` / `resolve_quantize_backend()` has returned no longer changes the resolved policy used by the loader, quantization, or modules built later from it. See [policy resolution](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/kernel-config.md).

### Pitfalls and diagnosis

#### CPU-offload and compiled execution

Accelerator support alone does not imply CPU-offload-safe initialization. `SUPPORTS_CPU_OFFLOAD` defaults to False; GPTQ `TritonV2Linear` and AWQ `AwqGEMMTritonLinear` opt in. When a native quantized map places layers on CPU (including budget-generated maps), AUTO skips kernels needing accelerator tensors in `post_init`; explicit incompatible kernels fail during selection. This does not make Triton a CPU execution backend.

For a compatible checkpoint loaded through plain Transformers, the GPT-QModel bridge handles Accelerate-dispatched layers and can reselect eligible offloaded Marlin layers. Use `GPTQModel.load(..., placement=...)` for native placement and backend selection. See [Transformers bridge placement](HuggingFace-Integration#placement-with-transformers-and-gpt-qmodel) and [native placement](Loading-and-Inference#device-placement).

CPU ATen/fused INT4 validates the effective group size against 32/64/128/256 as well as each class's declared set. A per-channel group resolves to `in_features`; group size 16 or a wider unsupported row falls through to another AUTO candidate. CPU int4pack also requires `out_features` divisible by 16. Explicit incompatible requests fail before forward; XPU fused keeps its separate group-size contract and output-width multiple of 8. These gates do not apply to the distinct AVX512-BF16 packed kernel.

GPTQ/AWQ Torch fused, ATen, and AVX512 CPU layers preserve gradients in `eval()` mode for inputs, scales, and bias. With autograd enabled, an input, scale, or fused bias that requires gradients triggers differentiable matmul even after a no-grad forward. A layer already in its packed inference layout decodes a temporary weight matrix without reverting that layout. This leaves packed buffers available to concurrent and later eligible no-grad calls. A gradient call before the first no-grad forward does not prevent the layer from selecting the packed path later. See [CPU ATen INT4](Kernel-Backends-Reference#cpu-aten-int4).

CPU `optimize()` overrides accept and forward `backend`, `mode`, and `fullgraph`. CPU Inductor coverage includes packed GPTQ/AWQ AVX512-BF16 GEMMs, GPTQ embeddings, and the portable NF12, Paro, and QQQ layers. ATen/fused INT4 stays in the graph even when int4pack needs an operand cast. Biased Paro can trace with full-graph Inductor after an eager warmup prepares the ATen int4pack layout for the same FP16 or BF16 activation dtype. Automatic static-cache compilation remains opt-in per kernel. See [kernel capabilities](Kernel-Backends-Reference#compile-and-cuda-graph-capabilities).


For bias up to FP32, the portable low-precision bias path uses a compiler-lowerable FP32-output `mm` plus FP32 bias while tracing; eager rounding remains unchanged. `W4AFP8Linear.forward` deliberately runs eagerly inside a compiled model, avoiding unsupported Gluon namespace/pointer tracing. These are execution fixes, not new flags. [Dispatch source contract](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/kernel-dispatch-cpu.md).

The shared extension loader now reports the **current** load failure rather than reusing an older JIT error after a later load attempt. On ROCm, `extension.load("all")` skips CUDA-only AWQ/QQQ/Marlin extensions; requesting one explicitly still fails. Building all RDNA4 family targets does not qualify AllSpark's unimplemented `gfx1250` WMMA path. Native NF12 does have a non-packed-dot fallback there; see [NF12](NF12).

| Symptom / assumption | What to check |
| --- | --- |
| Explicit backend fails but AUTO loads | The explicit class may require a different architecture, format, dtype, group size, extension, or unsharded checkpoint. Read the validation error before reinstalling the package. |
| A newer GPU cannot run Machete | Current Machete kernels target Hopper `sm_90a`, not an open-ended SM90+ range. Use a compatible alternative on Blackwell. |
| NVFP4 fails on a Swordfish-compatible GPU | W4A NVFP4 checks capability 12.1+, while Swordfish targets 10.x/11.0 variants. These are different kernels. |
| `W4AFP8 native FP8 GEMM needs Triton >= 3.6.0 (Gluon mma_v2)` | The grouped FP8 GEMM uses the Gluon `mma_v2` API; upgrade Triton or select a different backend. Activation packing and pure W4A-NVFP4 do not need it. |
| `AWQ_TORCH_INT8` raises immediately | This backend is retired intentionally, not a missing optional dependency. |
| A class appears to support the bit width but loading fails | Check checkpoint format, tensor qtype, shapes, group size, symmetry, desc_act, dtype, pack dtype, and loader-specific restrictions. |
| A class can load but cannot pack | Loading/repacking and raw float-weight packing have different contracts. Inspect `SUPPORTS_RAW_PACKING` and the pack API. |
| A sharded model fails with Swordfish | Its classes explicitly set `SUPPORTS_SHARDED_LOAD=False`. |
| Optional backend absent from AUTO | The module may not import, have priority zero, fail runtime validation, or be excluded by the active format/device. |
| A custom mutation produces stale results | Invalidate the owning module's weight cache and re-run any required post-initialization; inference-tensor mutation cannot always be detected automatically. |
| Multi-GPU inference works differently from multi-GPU quantization | Inference `placement` and quantization dense/MoE calculation pools are different mechanisms. |

<!-- workflow:start -->
## Workflow at a glance

![Backend selection boundaries. Local selection and external engines enforce different contracts.](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/inference-backends.svg)

**Reading the diagram:** Alternative routes. Format-specific loader branches can precede local selection; AUTO is priority-based, not benchmarking. MLX has its own conversion route.

<details>
<summary>Text version of the workflow</summary>

- **Local AUTO:** Method and format → Rank declarations → Validate candidates → Select a valid class.
- **Explicit local backend:** Named BACKEND → Validate selection → Initialize or reject.
- **vLLM or SGLang:** Engine requested → Check engine format → Engine initialization → Engine generation.

</details>

[Open full-size SVG](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/inference-backends.svg)
<!-- workflow:end -->

## 🔬 Go deeper

Follow this order when debugging: hardware and layout → availability → shape/dtype validation → initialization → output/memory checks. For class-level constraints, continue to [Kernel Backends Reference](Kernel-Backends-Reference).

### Concepts

| Concept | Source representation | Meaning |
| --- | --- | --- |
| Quantization method | `METHOD` | GPTQ, AWQ, QQQ, and other method families used to interpret quantization configuration. |
| Checkpoint format | `FORMAT` | The serialization contract: for example GPTQ, GPTQ_V2, GPTQ_P, GEMM, MARLIN, GGUF, or EXL3. |
| Backend | `BACKEND`, in `gptqmodel/utils/backend.py` | A local qlinear implementation or a model-level engine/conversion path. |
| Kernel declaration | `SUPPORTS_BACKENDS`, `SUPPORTS_METHODS`, `SUPPORTS_FORMATS` | Connects a class to supported method/format/backend combinations; format values also carry AUTO priorities. |
| Runtime packing | Kernel `post_init()`, `repack_from_gptq()`, or `repack_from_awq()` | Converts loaded packed tensors into a kernel's private execution layout where required. |
| Profile | `PROFILE.AUTO = "auto"`, `FAST = "fast"`, `LOW_MEMORY = "low_memory"` | A separate loading/runtime strategy selector, not a checkpoint format or backend name. |

Portable device declarations are still subject to operator and dtype availability. `DEVICE.ALL` means the class declares a general implementation; it is not evidence that every PyTorch operation used by that class is implemented on every installed accelerator runtime.

Hardware families are explicit: `DEVICE.CUDA` declares NVIDIA support and `DEVICE.ROCM` declares AMD support. On a HIP build, `normalize_device()` resolves `"cuda"`, `"cuda:N"`, Torch CUDA devices, integer accelerator ordinals, and even `DEVICE.CUDA` to `DEVICE.ROCM`; automatic selection and quantization config retain that AMD family. Runtime placement translates it back to Torch's `cuda` namespace only at execution boundaries, preserving concrete ordinals and current-device behavior for indexless families. Neither `torch.cuda.is_available()`, a synthetic HIP capability tuple, nor Triton availability enables a CUDA-only kernel on AMD. In particular, `GPTQ_TRITON` (`TritonV2Linear`) is NVIDIA-only; portable `GPTQ_TORCH` has separate eligible ROCm Triton fast paths.

In particular, native AWQ and QQQ declarations that mention ROCm are not proof of CUDA/PTX kernel portability. Check the method-specific [AWQ](AWQ) and [QQQ](QQQ) runtime caveats before choosing a native backend.

### Hardware, dependency, and format requirements

MACaQ is a calibrated MXFP4 W4A4/W4A16 method with native `mxfp4_macaq` and transform-free `mxfp4` formats (both retain `method="macaq"`). `MACAQ_TORCH` is portable; `MACAQ_TRITON` requires NVIDIA CUDA or qualified ROCm gfx1201 plus Triton. `MLX` additionally accepts native MACaQ and NF12 checkpoints on compatible Apple Silicon models through packed transfer, not a Torch MPS forward. Transform-free MACaQ W4A16 uses stock MLX `QuantizedLinear`; W4A4 or enabled transforms use the custom MACaQ runtime. See [MACaQ](MACaQ) and [MLX native inference](MLX-Apple-Silicon#native-macaq-and-nf12-inference).

#### NVIDIA CUDA kernels

| Family | Actual requirement / important restriction |
| --- | --- |
| GPTQ Marlin | NVIDIA CUDA with compute capability **8.0 or newer**. Supports 4/8-bit weights and FP16/BF16 activations. Asymmetric weights require no effective activation order. Extension availability and per-layer shape checks apply. |
| AWQ Marlin | CUDA, not ROCm; **compute capability 8.0 or newer**; Marlin/AWQ shape, type, and packing checks still apply. |
| Machete | CUDA, not ROCm; capability exactly **9.0**; at least **204800 bytes** of opt-in shared memory per block; generated CUTLASS kernels target `sm_90a`. A newer Blackwell GPU is not accepted as a Hopper substitute. The helper pins CUTLASS **4.7.1** and verifies its source archive. |
| Swordfish | CUDA, not ROCm; supported capability targets derived from its build flags include **10.0, 10.3, and 11.0**, rather than every device with capability at least 10.0. The runtime checks the Torch stable ABI requirement as well as extension availability. GPTQ supports 4/8-bit; AWQ supports 4-bit. Both require input/output widths divisible by 64 and reject sharded loading. |
| ExLlama v2 | The GPTQ/AWQ classes declare NVIDIA CUDA and 4-bit weights with FP16/BF16/FP32 activation dtypes. Validation, availability helpers, and registry loading reject ROCm before attempting JIT compilation, with guidance to use AUTO or the method-specific Torch backend (`TORCH` for GPTQ, `AWQ_TORCH` for AWQ). FP16 uses native quantized GEMM; BF16/FP32 use a transient dense fallback. The extension preserves the activation/output interface dtype and uses FP32 accumulation. Scales remain FP16 checkpoint/runtime metadata. Native extension availability, dimension constraints, and scratch initialization are required. AWQ has its own GEMM-to-ExLlama adaptation class. |
| BitBLAS | The CUDA runtime integration remains in source. The `bitblas` extra was withdrawn because BitBLAS 0.1.0.post1 links `libnvrtc.so.12` and fails to import on CUDA 13-only systems. GPTQ declares 2/4/8-bit and AWQ declares 4-bit. BitBLAS uses a transformed checkpoint layout. |
| AllSpark | Explicit `BACKEND.ALLSPARK` / `"allspark"`; W8A16 only (`bits=8`), int32 packing, K/N divisible by 16, FP16/BF16 activations. GPTQ requires `sym=True`, `desc_act=False`; AWQ supports packing and loading GEMM layout and permits symmetric/asymmetric zeros. CUDA gate is compute capability **8.0–12.0 inclusive**; the separate ROCm path accepts only **gfx1200/gfx1201**, not all RDNA4/CDNA devices. No sharded loading, training, or adapters. The GPTQ path loads and repacks existing checkpoints. |
| Native AWQ GEMM | Native CUDA AWQ extension. `validate_once()` explicitly rejects ROCm even though several other AWQ implementations have ROCm declarations. |
| W4A FP8 | NVIDIA only; ROCm is rejected before compilation/launch. `W4AFP8Linear.MIN_COMPUTE_CAPABILITY = (8, 9)`; Triton with the Gluon `mma_v2` FP8 GEMM (first shipped in Triton 3.6.0). The class still imports and validates on older Triton builds — activation packing works — but the GEMM launch raises `native_fp8_gemm_error()`. This is more precise than the broad SM12x comment beside the backend enum. |
| W4A NVFP4 | NVIDIA only; ROCm is rejected before compilation/launch. `W4ANVFP4Linear.MIN_COMPUTE_CAPABILITY = (12, 1)`; native `torch.float4_e2m1fn_x2`, `torch.nn.functional.scaled_mm`, `ScalingType`, `SwizzleType`, and the activation-packing Triton module (plain `tl.jit` — no Gluon needed for pure NVFP4; a mixed recipe's FP8 attention lane reports the Triton 3.6.0 floor when it runs). Do not infer support from Swordfish's SM100 support. |

Extension importability is not proof that the selected device is supported. Marlin, Machete, and Swordfish retain device-sensitive checks; the selector preserves exact GPU ordinals so the currently active CUDA device cannot stand in for another GPU in the requested placement.

For AllSpark GPTQ, GPTQ_V2 and AWQ GEMM checkpoints, use `group_size=-1` for per-channel weights on CUDA or ROCm. Both platforms support `group_size` values of `32`, `64` and `128` when the group size divides the input width K. For example, with K = 4096 and `group_size=128`, each output channel has 32 scales. AWQ also stores a zero point for each group.

AllSpark keeps the original packed checkpoint tensors registered after CUDA/HIP repacking, so `state_dict()` and `get_state_dict_for_save()` remain exportable after inference. Native packed buffers are non-persistent derived state and rebuild after checkpoint loads, device/dtype moves, or ordinary versioned source changes. Call `clear_weight_cache()` after unversioned inference-tensor edits. Bias joins the FP32 accumulator before the final FP16/BF16 cast on both device paths, and FP32 checkpoint bias remains FP32 through loading and module dtype moves. A derived kernel bias narrows to the activation dtype only when an FP32 round trip is exact; otherwise it stays wide. This preserves the half-precision fast path for representable bias without losing range or cancellation precision. See the [checkpoint-layout contract](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/allspark-checkpoint-layout.md) and [bias epilogue](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/allspark-bias-epilogue.md).

AllSpark selects CUDA tile sizes automatically for Ada (SM 8.9) and Blackwell (SM 12.0). For layers without bias, the default cuBLAS fallback on Ada starts above 16,384 input rows for both per-channel and grouped weights. On other supported CUDA devices, it starts above 1,024 rows for per-channel weights and at 2,048 rows for grouped weights. A single group spanning the full input width K follows the per-channel rule. Layers with bias use the fused kernel at every batch size.

The CUDA AllSpark path uses 64-bit workspace sizing and offsets for large output grids. It allocates no reduction workspace when the fused route runs with a single K slice. This fixes size overflow without changing the W8A16 eligibility rules. See the [CUDA implementation](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_ext/allspark/allspark_qgemm_w8a16.cu).

Device-validation errors retain a kernel's specific `NotImplementedError` reason, for example an unsupported compute capability, missing kernel image, or CUDA-only implementation on HIP. A generic family mismatch is not duplicated; on ROCm it gains portable-backend guidance. Swordfish, Machete, and BitBLAS explicitly reject HIP with method-appropriate alternatives. Read the full rejection reason before changing checkpoint metadata or rebuilding extensions; this improves diagnostics, not hardware support.

#### Humming CUDA GEMM

Humming is an opt-in backend for dense quantized linear layers. It requires Linux, NVIDIA CUDA with compute capability **7.5 or newer**, FP16/BF16 compute, and the optional `humming-kernels` package. Install it with `pip install humming-kernels` in the CUDA environment. Humming JIT-compiles kernels on first use for a layer shape and dtype. Select it explicitly with `BACKEND.HUMMING` or `backend="humming"`.

```python
from gptqmodel import BACKEND, GPTQModel

model = GPTQModel.load("/models/compatible-checkpoint", backend=BACKEND.HUMMING)
```

| Method and checkpoint format | Supported weights and restrictions |
| --- | --- |
| GPTQ `gptq` or `gptq_v2` | 2/4/8-bit with int32 packing, symmetric or asymmetric, and `desc_act=False`. Asymmetric checkpoints require `qzeros`. |
| AWQ `gemm` | Interleaved 4-bit with int32 packing, symmetric or asymmetric. AWQ accepts and ignores `desc_act`. |
| FP8 `fp8` | Weight-only E4M3 with tensor, per-output-channel, or block scales. For block scales, both weight dimensions must be multiples of the corresponding block dimensions in `weight_block_size`. |
| MACaQ `mxfp4` | Plain OCP MXFP4 (E2M1 weights and E8M0 scales), with `rotation="none"`, `pre_mode="none"`, and 32-element input blocks. Input width must be divisible by 32. |

GPTQ and AWQ accept group sizes `-1`, `32`, `64`, and `128`. For a positive group size the input width must be divisible by it. Humming converts the checkpoint tensors into its private packed layout during `post_init()`. If you need to save or repack a GPTQ/AWQ checkpoint, reload it with a backend that preserves the checkpoint layout. [Backend guide](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/humming.md) · [Layer implementations](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/humming.py)

#### CPU, Intel XPU, ROCm, and Apple Silicon

| Target | Selection considerations |
| --- | --- |
| CPU INT4, AVX512-BF16 | `GPTQ_TORCH_CPU_AVX512` / `AWQ_TORCH_CPU_AVX512` use the native `int4_qzero_group_scaled_cpu` implementation and require AVX512-BF16 support. An AVX512-branded CPU without the required BF16 feature is not enough. |
| CPU ATen INT4 | `GPTQ_TORCH_ATEN` / `AWQ_TORCH_ATEN` require `_convert_weight_to_int4pack_for_cpu` and `_weight_int4pack_mm_for_cpu`. GPTQ group sizes are 32, 64, 128, or 256; the backend can validate on hosts that lack the specialized AVX512 path. |
| CPU Torch fused | The fused family declares CPU and XPU. Availability depends on the installed Torch/torchao/operator path; its runtime layout differs from checkpoint GPTQ/AWQ. |
| CPU native 8-bit | `GPTQ_TORCH_INT8` is explicit-only and declares **8-bit**, not 4-bit-to-8-bit expansion. It uses `_weight_int8pack_mm` per source GPTQ group, preserving original group scales/zero offsets and FP32 reduction rather than requantizing channels. Checkpoint tensors remain persistent; derived INT8 operands are non-persistent. Raw packing is disabled. |
| Retired AWQ INT8 | `AWQ_TORCH_INT8` remains in the enum only to issue an actionable migration error. Its constructor and `validate_once()` reject use; select AUTO or AWQ_TORCH. |
| ROCm AllSpark W8A16 | Explicit `ALLSPARK` has separate HIP kernels for gfx1200/gfx1201 only (not gfx1250 or gfx950). Each selected target is validated; an indexless family selector checks every visible accelerator, not just the current GPU. On mixed AMD architectures, select an eligible indexed device explicitly. Warmup runs on the selected device. For grouped GPTQ/GPTQ_V2 and AWQ GEMM, HIP packs scales and any zero points into `(K / group_size, N128)`, where N128 is the output width rounded up to a multiple of 128. Per-channel metadata uses a single vector. |
| Intel XPU | Torch fused is an explicit declared XPU candidate; generic Torch can provide a portable path. Do not read XPU-aware code in a module as proof that the module's selector declaration accepts XPU. The full declaration table is in [Kernel Backends Reference](Kernel-Backends-Reference). |
| ROCm | PyTorch uses the `cuda` device namespace for HIP; selection distinguishes `DEVICE.ROCM`, and ROCm >= 10.1 is the supported floor (older runtimes log an upgrade warning). `gptqmodel/utils/arch.py` classifies the device `gcnArchName` into `cdna4` (gfx950) and `rdna4` (gfx1200/gfx1201/gfx1250); only those registered families enable the fused GPTQ Triton GEMV/small-M GEMM, each with a per-architecture launch table (`KernelConfig.torch_rocm_gemv`/`KernelConfig.torch_rocm_gemm` opt-outs). Native Marlin, Machete, Swordfish, AWQ GEMV-family, QQQ, and VPTQ CUDA kernels require NVIDIA CUDA. ROCm options include generic Torch, AWQ GEMM Triton, explicit AWQ GEMV Triton, the portable AWQ GEMV_FAST/LLM_AWQ readers, Paro Triton (preferred by AUTO when eligible), GGUF_TRITON, GGUF_TORCH, VPTQ_TORCH, QQQ_TORCH, FP8 Torch, and EXL3_TORCH. BitsAndBytes also uses the HIP CUDA-facing device namespace, with eligible RDNA4 four-bit calls accelerated by Triton. |
| Apple Silicon / MLX | MLX is a model conversion/execution path with checkpoint-holder classes, not an ordinary Torch MPS qlinear forward. Holders must be converted into method-specific MLX modules before inference. Loader-level AUTO may choose MLX separately from the generic zero-priority holder declarations. |

ROCm **quantization-time** BLAS policy is separate from inference-backend selection. GPTQ, QQQ, VPTQ, MACaQ, EXL3, and EoRA run plans pin rocBLAS for Hessian/Gram reproducibility. An AWQ primary with an EoRA adapter therefore requests the pin for the whole run, including calibration forwards that feed the adapter's FP32 Gram. Paro also requests that whole-run pin for reproducible rotation-optimization GEMMs, despite having no Hessian. AWQ and RTN without those processors retain guarded hipBLASLt. Same-backend runs may overlap; different-backend runs wait because the Torch BLAS preference is process-global. Disabling the guard with `KernelConfig.rocm_quant_blas` can lose reproducibility and does not enable CUDA-only inference kernels. See the [full policy and timeout caveat](Kernel-Backends-Reference#rocm-quantization-blas-is-not-an-inference-backend) and [RDNA4 matrix](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/rocm-rdna4.md).

#### Tenstorrent and native block-float checkpoints

Packed GPTQ has two distinct Tenstorrent runtimes: `GPTQ_TT_XLA` uses Torch/XLA → Tenstorrent PJRT, while explicitly selected `GPTQ_TTNN` opens native TTNN devices and leaves the wrapper/activations on CPU. Both use the `DEVICE.XLA` selector family, symmetric 4-bit GPTQ/GPTQ_V2, BF16 activations, int32 pack words, Linux, and input/output widths divisible by 8. Neither supports training or adapters. AUTO normally selects the higher-priority XLA class. `GPTQ_TORCH` and the other portable Torch classes enumerate their supported families and do not implicitly admit XLA.

PJRT and TTNN cannot own the same chips in one process; use separate processes when changing runtime. Explicit `GPTQ_TTNN` and experimental `GPTQ_TT_BF8` both avoid PJRT device probes and stage packed weights on CPU by default. `model.release_device()` drops that model's [TTNN mesh leases](Tenstorrent#load-packed-gptq-on-the-cards); the shared mesh closes only when the last lease is released. `GPTQ_TT_BF8` consumes GPTQ rather than native block-float checkpoint files.

Native `tt-blockfloat` checkpoints are separate: `scripts/tt_quantize_blockfloat.py` converts a dense source model with calibration, `TTBlockfloatConfig` describes the inference/export layout, and the loader restores packed codes/exponents at the checkpoint's own declared precision by default. Eligible CUDA SM80+ and ROCm HIP kernels emulate 4/8-bit block floats; unsupported calls/builds use Torch. The separate `gptqmodel_ext/ttbfp` CPU library also supports `bf2_b` but is not automatically imported. See [Tenstorrent](Tenstorrent) for installation pins, conversion flags, ownership, and placement limits.

The CUDA and HIP extensions use in-axis, block-16 storage. For out-axis block-16 checkpoints, Triton runs eligible linears and tied output heads on NVIDIA SM80+. Out-axis embedding lookup and ineligible projections use operation-local Torch decoding. See [block-float GPU dispatch](Tenstorrent#cuda-rocm-and-standalone-cpu-execution).

The explicit `TTLlama` native TTNN path requires `block_axis="out"` and supported tied-head Llama geometry. It provides paged KV, chunked prefill, and greedy decode for up to 32 prompts. See [native Llama execution](Tenstorrent#device-resident-llama-prefill-and-decode).

#### Ada and RDNA4 inference dispatch

The tuned GPTQ GEMV/GEMM/dequant, AWQ GEMV, and Paro GEMM helpers have separate Ada (SM 8.9) and RDNA4 launch tables. `tuning_family()` in `utils/arch.py` separates NVIDIA compute capability from AMD gfx architecture; this does not make CUDA-only native extensions portable.

* `GPTQ_TORCH` can use fused Triton GEMV on Ada and registered ROCm families. Ada's small-M GEMM is gated to **2–16 rows, K <= 2048, N <= 2048**, FP16/BF16, plus the packed-word/alignment/no-gradient checks. RDNA4 uses FP16 for fused GEMM. On `gfx1201`, selected 4-bit GPTQ projections also qualify at 17–32 flattened rows. See the [shape limits](Kernel-Backends-Reference#rdna4-extended-gemm). `KernelConfig.torch_rocm_gemv` and `KernelConfig.torch_rocm_gemm` default to `True` and now also control Ada's paths; `KernelConfig.torch_triton_dequant=False` disables their shared prerequisite.
* AWQ GEMM `auto` scheduling uses exact measured RTX 4090 or gfx1201 R9700 device/shape/FP16 rules, not a blanket family-wide performance threshold. `AWQ_GEMV_TRITON` is a separate, explicit-only GEMV-layout backend optimized for decode; see [AWQ](AWQ).
* `GGUF_TRITON` now validates on ROCm with generic/autotuned launches and can win AUTO selection (priority 45 vs Torch 15). NVIDIA SM 8.9 fixed Q4_K/Q5_K/Q6_K launches remain capability/shape-gated; they never run on HIP.
* BitsAndBytes NF4/FP4 uses fused Triton by default on eligible RDNA4 calls with **M >= 16** and FP16/BF16 compute. Ada keeps the vendor default; `KernelConfig.bitsandbytes_triton=True` enables forced A/B use without removing row/dtype gates. See [BitsAndBytes](BitsAndBytes).

These are dispatch policies, not promises of equal speed or coverage. Source-pinned [hardware parity](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/hw-tuning-parity.md) and [RDNA4 measurements](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/rocm-rdna4.md) describe the tested configurations.

#### Triton versions

The GPTQ Triton v2, AWQ GEMM Triton, Paro Triton, and GGUF Triton validators check Triton availability/version. Their shared minimum is **2.0.0**; on free-threaded Python with the GIL disabled, the validators require **3.4.0 or newer**. W4A validators additionally check the particular modules/operators needed by their FP8/FP4 paths; separately, the grouped FP8 GEMM needs the Gluon `mma_v2` API introduced in Triton **3.6.0**, checked at launch rather than at import. The name `TritonV2Linear` does not pin installation to Triton 2.x.

GPTQ Triton v2 checks its runtime imports during backend selection. If Triton or its required modules are unavailable, AUTO can continue to another compatible backend, and explicit selection surfaces the validation error. [GPTQ Triton validation](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/tritonv2.py)

#### Installation metadata versus runtime validation

The package declares Python **3.11 or newer**. Optional dependency requirements in `pyproject.toml` are separate from the minimum checks embedded in individual kernel validators; passing an older validator threshold does not mean it satisfies the current installation extra.

| Optional extra | Requirement declared at this revision |
| --- | --- |
| `triton` | `triton>=3.8.0` when Python is below 3.15. The extra has no applicable Triton requirement on Python 3.15 or newer; that is not a runtime-support guarantee. |
| `bitsandbytes` | `bitsandbytes>=0.50.2`. |
| `gguf` | `gguf>=0.19.0`, `llama-cpp-python>=0.3.37` (bundles ggml 1.0) and NumPy with Python-version-specific minimums. See [GGUF requirements](GGUF#installation-and-requirements). |
| `mlx` | `mlx>=0.32.4`, `mlx_lm>=0.32.2`. Apple Silicon/Metal validation still applies. |

Use a dedicated environment for each engine and check its Torch and Transformers requirements. There is no `vllm` or `sglang` extra at this revision; see [Serving](Serving#installation-and-version-boundaries). Installing an extra does not waive architecture, operator, checkpoint-format, or native-build requirements.

#### Format-specific loader branches

| Checkpoint / path | Loader behavior |
| --- | --- |
| Serialized Marlin, local loader | AUTO becomes `MARLIN`; method and format select its GPTQ/AWQ sub-kernel. Explicit local selection must use `MARLIN`, or use MLX conversion. A class declaring Marlin-format support does not bypass this loader restriction. |
| Serialized BitBLAS, local loader | AUTO selects `GPTQ_BITBLAS` or `AWQ_BITBLAS` according to the method and requires a working BitBLAS runtime. Explicit local selection must match that backend or use supported [MLX conversion](MLX-Apple-Silicon). On CUDA 13-only systems, use a standard GPTQ or AWQ artifact to select a Torch or Marlin backend. |
| EXL3 | Accepts `AUTO`, `EXL3_EXLLAMA_V3`, `EXL3_TORCH`, or `MLX`. With GPU execution available, AUTO selects native EXL3 on NVIDIA CUDA or when every selected ROCm device is an eligible `gfx120x` target and the extension passes a non-compiling availability probe. Otherwise it selects `EXL3_TORCH`. See [native ROCm inference](EXL3#native-rocm-inference) for dispatch limits. |
| bitsandbytes | Accepts AUTO, BITSANDBYTES, or MLX. AUTO becomes BITSANDBYTES in this branch. The local class explicitly declares CPU, CUDA, and ROCm, 4/8-bit. |
| Native GGUF Q1_0 | Loader restricts selection to AUTO, GGUF_TORCH, GGUF_TRITON, or MLX. A generic GGUF class's broad bit list is not sufficient to override this qtype-level rule. |
| Native GGUF Q2_0 | AUTO becomes GGUF_TORCH; explicit selection must be GGUF_TORCH or MLX. |
| AWQ GEMV / GEMV_FAST / LLM_AWQ | AUTO resolves inferred dtypes to FP16. CPU targets use layout-specific `AWQ_TORCH` readers, including when PyTorch is a HIP build. ROCm AUTO uses those readers for compatible GEMV_FAST/LLM_AWQ checkpoints, which require 4-bit INT16, FP16, group size 128, and K/N divisible by 64/128. For ordinary GEMV targeting ROCm, explicitly select `AWQ_GEMV_TRITON` and meet its shape and dtype checks. The native GEMV-family kernels require NVIDIA CUDA. |
| vLLM | External-loader format allowlist: GPTQ and GEMM. Runtime support also depends on the installed vLLM version and its own kernels. |
| SGLang | External-loader format allowlist: GPTQ, GPTQ_V2, GEMM, and MARLIN. Engine initialization and generation are delegated to the SGLang integration. |

The external-engine paths return a wrapper with `qlinear_kernel=None` before the local Marlin/BitBLAS restrictions above. They use their own format allowlists, not generic local qlinear selection; selecting them does not promise that the engine implements every GPT-QModel local format. See [Serving](Serving).

#### Profiles and native Q1_0 GGUF loading

`normalize_profile()` accepts enum members, case-insensitive names/values, and the integer aliases below. String names may use spaces or hyphens in place of underscores. `None` and an empty/whitespace string resolve to AUTO; an unknown integer/name or an unsupported type raises an error.

| Profile | Value | Integer alias | Native Q1_0 behavior in `from_pretrained()` with no quantization configuration |
| --- | --- | --- | --- |
| `PROFILE.AUTO` | `"auto"` | `0` | Resolves to FAST. |
| `PROFILE.FAST` | `"fast"` | `1` | Uses the dense Hugging Face GGUF import path. A non-AUTO backend is logged as ignored on this path. |
| `PROFILE.LOW_MEMORY` | `"low_memory"` | `2` | Does not take the dense FAST branch; native GGUF detection redirects to quantized loading. |

This is a loader-path decision, not a universal speed/memory switch on every qlinear class. `GPTQModel.load()` forwards `profile` through its `from_pretrained()` branch; its already-quantized `from_quantized()` branch does not forward this parameter. In particular, Q1_0 FAST can materialize dense weights even though the source file is quantized. Use LOW_MEMORY when entering the native GGUF detection path to request packed execution, and still obey the qtype-specific backend restrictions above. See [GGUF](GGUF).

#### 🧰 Tenstorrent CPU helper versus package extensions

The standalone `gptqmodel_ext/ttbfp` library provides CPU encode/decode and matmul support for **`bf8_b`, `bf4_b`, and `bf2_b`**, built with its own Makefile and Python binding package. Its `make cuda` target is optional; the public helper README separates CUDA compilation from runtime qualification. This is distinct from GPT-QModel’s package-managed `torch.utils.cpp_extension` JIT modules and from the TTNN/XLA accelerator backends. A helper dtype existing on CPU does not add that dtype to `TTBlockfloatConfig`, whose decoder `bits` are 4 or 8 at this source revision.

Sources: [standalone ttbfp helper](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_ext/ttbfp/README.md), [package extension registry](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/extension.py), [TTBlockfloatConfig](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/quantization/config.py).

### How AUTO selection works

#### Discovery and priority construction

`gptqmodel/utils/importer.py` imports non-private modules under `gptqmodel.nn_modules.qlinear`. Import failures caused by `ImportError` or `OSError` can exclude optional modules. AUTO selection, explicit backend lookup, and portable fallback use the classes returned by `get_kernel_inventory()`. To add a downstream `BaseQuantLinear` subclass, call `gptqmodel.utils.importer.register_kernel()` with the class before selecting it. Registration validates its capabilities and checks that each backend/method/format combination is unclaimed after method-specific alias resolution. See [registering a downstream kernel](Developer-Guide#declare-support-then-register-the-backend-identifier).

The importer builds these maps from that inventory:

| Mapping | Purpose |
| --- | --- |
| `AUTO_BACKEND_KERNEL_MAPPING` | Method → format → backend/class candidates in AUTO order. |
| `BACKEND_TO_METHOD_FORMAT_MAPPING` | Method/format/backend support lookup, including explicit-only declarations. |

`SUPPORTS_FORMATS` maps format enums to integer priorities. Positive priorities participate in AUTO; zero or negative priorities do not. Candidates are sorted by descending priority and backend string value; duplicate backend entries are removed in the resulting order. AUTO is therefore **format-specific**, not one global ranking of backend names.

At selection time, `auto_select_priority(format, dtype)` can lower a candidate's declared rank for the requested activation dtype; equal ranks retain their existing order. GPTQ `ExllamaV2Linear` keeps its declared priority for FP16 but lowers it to at most **1** for BF16/FP32, below compatible native kernels. Its non-FP16 extension route reconstructs temporary dense weights on each forward. Explicit ExLlamaV2 selection and its declared dtype support remain available; AUTO uses the requested dtype to avoid preferring that fallback.

For example, CPU AVX512 has GPTQ priority 120 and CPU ATen 110, while Swordfish has GPTQ priority 101, Machete 100, Marlin 90, ExLlama v2 80, Torch fused 50, Triton 40, BitBLAS 30, and Torch 20. Device, dtype, shape, and availability checks eliminate incompatible candidates. These numbers do not say that a CPU backend runs on CUDA, or that any candidate is a measured speed winner. The complete declarations, including AWQ, GGUF, and method-specific priorities, are in [Kernel Backends Reference](Kernel-Backends-Reference).

#### Selector API and validation

```python
def select_quant_linear(
        bits,
        group_size: int,
        desc_act: bool,
        sym: bool,
        device: Optional[SelectorDevices],
        backend: BACKEND = BACKEND.AUTO,
        format: FORMAT = FORMAT.GPTQ,
        quant_method: METHOD = METHOD.GPTQ,
        pack: bool = False,
        allow_marlin: bool = True,  # TODO: remove this after marlin padding is fixed
        dynamic=None,
        pack_dtype: Optional[torch.dtype] = None,
        dtype: Optional[torch.dtype] = None,
        multi_select: bool = False, # return all valid kernels
        adapter: Optional[Adapter] = None,
        is_sharded: bool = False,
) -> Union[Type[BaseQuantLinear], List[Type[BaseQuantLinear]]]:
    ...
```

The selector performs the following operations:

1. Normalize format and method strings to enums, resolve the default pack dtype, resolve method-dependent backend names, normalize devices without losing ordinals, and normalize the requested bit width.
2. Reject unknown method/format combinations and incompatible device-family/capability combinations.
3. For AUTO or AUTO_TRAINABLE, iterate the generated candidates. Respect `allow_marlin`, declared device families, and sharded-load restrictions.
4. Validate each candidate against bits, group size, symmetry, activation ordering, pack dtype, activation dtype, dynamic overrides, trainability, and adapter support. Exact targets in a multi-device selector are checked individually.
5. When `pack=True`, additionally require a supported raw packing API. `SUPPORTS_RAW_PACKING=False` excludes classes even if they can load an already-packed checkpoint.
6. Return the first valid AUTO candidate, or collect qualifying candidates when `multi_select=True`. If AUTO finds no usable kernel, check the declared portable readers for the requested method, format, and every target device family. Validate them in descending effective AUTO priority for the requested dtype, preserving registry order for ties. Return the first valid reader, as a one-element list when `multi_select=True`.
7. If every checked portable reader rejects the contract, raise a single `ValueError` listing each reader and its reason for rejection. If there are no portable readers to check, raise the last validation error if available or `No valid quant linear`. [Portable fallback selection](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/backend-selection.md#auto-portable-fallback-draining)

When `pack_dtype` is omitted or `None`, AWQ `gemv_fast` and `llm-awq` use `torch.int16`. Tenstorrent block-float (`FORMAT.TT_BLOCKFLOAT`) and MACaQ `mxfp4` use `torch.uint8`. Other method/format pairs default to `torch.int32`. The selector validates an explicit `pack_dtype` as supplied. The HF v2 bridge uses the same defaults when loading metadata and forces `torch.int16` for `llm-awq`. [Selector implementation](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/importer.py)

For multi-select with dynamic overrides, the code enumerates effective base/dynamic contracts and retains a class if it can handle an effective contract. This allows different classes to serve different layer contracts later; it does **not** mean every returned class supports every layer. Single-select retains a model-wide validation contract with the full dynamic map.

Adapter validation has an implementation asymmetry: AUTO forwards `adapter` into candidate validation, but the explicit-backend branch of `select_quant_linear()` does not forward it to `validate_candidate()`. A successful explicit selector call alone therefore does not establish adapter compatibility; check the class's adapter declarations and construction/runtime checks.

`AUTO_TRAINABLE` sets `trainable=True` during validation. It selects implementations that declare training support; it does not make packed integer weights trainable. Check the [trainable kernels and device declarations](Kernel-Backends-Reference#trainable-kernels-and-device-declarations) and the adapter's compatibility separately.

On CPU-only GPTQ/AWQ checkpoint loads, plain `AUTO` prefers a trainable kernel and falls back to an inference-only kernel if none validates. This preference does not apply to raw packing, accelerator targets, or other methods. If `model.train()` rejects an inference-only kernel, it raises `NotImplementedError` before changing any child module's mode. Reload with `backend="auto_trainable"` or explicitly choose a compatible trainable backend.

`hf_select_quant_linear` and `hf_select_quant_linear_v2` are integration-facing wrappers around this selection machinery. Use the wrapper signature appropriate to the integration; do not maintain a separate hard-coded backend ranking in external code.

#### Validation caching and multiple devices

`validate_quant_linear()` uses a bounded, thread-safe cache with a maximum of **1024** entries. Keys incorporate the class's validation implementation, immutable contract values, and device descriptors/capability. Cached failures retain exception type/message metadata rather than mutable exception instances with traceback references; callers receive newly constructed exceptions.

The selector deduplicates exact device ordinals in first-seen order and validates each concrete accelerator target. Native placement specifies execution devices separately from offload storage. Mixed accelerator families and mixed CUDA/ROCm compute capabilities can fail validation. See [placement rules](Loading-and-Inference#device-placement).

For native quantized loading with `Placement.budget(...)`, kernel validation uses the accelerator ordinals named in the budget. A CPU-only budget selects CPU kernels. An explicit accelerator `device` must agree with the funded targets. See [placement budgets](Memory-Offload-and-Multi-GPU#multi-gpu-inference-is-a-different-operation).

### Complete BACKEND enum reference

The following two tables together include **every enum member**. Values are exact strings from `backend.py`. Format numbers shown beside local classes are their declared AUTO priorities, not bit widths or version numbers. A priority of zero means explicit selection remains possible but that format/backend combination does not participate in generic AUTO selection. Device entries describe declarations; additional runtime gates are documented afterward.

#### Current method-specific members and engine selectors

| Member | String value | Dispatch / declared checkpoint support and device families |
| --- | --- | --- |
| `AUTO` | `auto` | Local candidate selection in descending declared format priority; then validation. |
| `AUTO_TRAINABLE` | `auto_trainable` | AUTO plus the trainable validation requirement. |
| `GPTQ_TT_XLA` | `gptq_tt_xla` | `XLALinear`: `GPTQ`: 20, `GPTQ_V2`: 20; `XLA`; symmetric 4-bit, BF16, Linux. |
| `GPTQ_TTNN` | `gptq_ttnn` | `TTNNLinear`: `GPTQ`: 15, `GPTQ_V2`: 15; `XLA` selector family, native TTNN mesh; request explicitly. |
| `GPTQ_TT_BF8` | `gptq_tt_bf8` | Experimental `TTNNBlockFloat8Linear`: `GPTQ`: 15, `GPTQ_V2`: 15; `XLA`; converts GPTQ INT4 to TT `bf8_b` runtime weights. |
| `TT_BLOCKFLOAT` | `tt_blockfloat` | `TTBlockfloatLinear`: `TT_BLOCKFLOAT`: 100; `CPU`, `CUDA`, `ROCM`, `XPU`, `NPU`, `MPS`. Native 4/8-bit checkpoint family with a dedicated model-loader route; no XLA declaration. |
| `GPTQ_TORCH_FUSED` | `gptq_torch_fused` | `TorchFusedLinear`: `GPTQ`: 50, `GPTQ_V2`: 50; `CPU`, `XPU` |
| `GPTQ_TORCH_INT8` | `gptq_torch_int8` | `TorchInt8Linear`: `GPTQ`: 0, `GPTQ_V2`: 0; `CPU` |
| `GPTQ_TORCH` | `gptq_torch` | `TorchLinear`: `GPTQ`: 20, `GPTQ_V2`: 20, `GPTQ_P`: 20; `CPU`, `CUDA`, `ROCM`, `XPU`, `NPU`, `MPS`. `TorchQuantEmbeddings` is role-specific. `SinqLinear`: `SINQ`: 20; FP16 or BF16 on `CPU`, `CUDA`, and `ROCM`. See [SINQ](SINQ). |
| `GPTQ_TRITON` | `gptq_triton` | `TritonV2Linear`: `GPTQ`: 40, `GPTQ_V2`: 40; `CUDA` |
| `BITSANDBYTES` | `bitsandbytes` | `BitsAndBytesLinear`: `BITSANDBYTES`: 40; `CPU`, `CUDA`, `ROCM` |
| `GPTQ_EXLLAMA_V2` | `gptq_exllama_v2` | `ExllamaV2Linear`: `GPTQ`: 80, `GPTQ_V2`: 80; `CUDA` |
| `MACHETE` | `machete` | GPTQ `MacheteLinear`: `GPTQ`: 100; AWQ `AwqMacheteLinear`: `GEMM`: 100, `MARLIN`: 100; `CUDA` |
| `HUMMING` | `humming` | `HummingLinear`: `GPTQ` / `GPTQ_V2`; `AwqHummingLinear`: `GEMM`; `HummingFP8Linear`: `FP8`; `HummingMXFP4Linear`: `MXFP4`. All have priority 0 (explicit only); `CUDA`. |
| `SWORDFISH` | `swordfish` | GPTQ `SwordfishLinear`: `GPTQ`: 101; AWQ `AwqSwordfishLinear`: `GEMM`: 101; `CUDA` |
| `MARLIN` | `marlin` | GPTQ `MarlinLinear`: `GPTQ`: 90, `GPTQ_V2`: 90, `MARLIN`: 90; AWQ `AwqMarlinLinear`: `GEMM`: 90, `MARLIN`: 90; `CUDA` |
| `ALLSPARK` | `allspark` | GPTQ `AllSparkLinear`: `GPTQ`: 0, `GPTQ_V2`: 0; AWQ `AllSparkAwqLinear`: `GEMM`: 0; `CUDA`, `ROCM`; explicit-only W8A16 |
| `GPTQ_W4AFP8` | `gptq_w4afp8` | `W4AFP8Linear`: `GPTQ`: 0, `GPTQ_V2`: 0; `CUDA` |
| `GPTQ_W4A_NVFP4` | `gptq_w4a_nvfp4` | `W4ANVFP4Linear`: `GPTQ`: 0, `GPTQ_V2`: 0; `CUDA` |
| `GPTQ_BITBLAS` | `gptq_bitblas` | `BitblasLinear`: `BITBLAS`: 30, `GPTQ`: 30, `GPTQ_V2`: 30; `CUDA` |
| `GPTQ_TORCH_ATEN` | `gptq_torch_aten` | `TorchAtenLinear`: `GPTQ`: 110, `GPTQ_V2`: 110; `CPU` |
| `GPTQ_TORCH_CPU_AVX512` | `gptq_torch_cpu_avx512` | `TorchCpuAvx512Linear`: `GPTQ`: 120, `GPTQ_V2`: 120; `CPU` |
| `QQQ` | `qqq` | `QQQLinear`: `QQQ`: 100; `CUDA`; native QQQ rejects ROCm. |
| `QQQ_TORCH` | `qqq_torch` | `QQQTorchLinear`: `QQQ`: 90; `CPU`, `CUDA`, `ROCM`, `XPU`, `NPU`, `MPS` |
| `AWQ_GEMM` | `awq_gemm` | `AwqGEMMLinear`: `GEMM`: 60; `CUDA` |
| `AWQ_GEMM_TRITON` | `awq_gemm_triton` | `AwqGEMMTritonLinear`: `GEMM`: 50 for FP16, 0 for BF16 (explicit-only); `CUDA`, `ROCM` |
| `AWQ_GEMV` | `awq_gemv` | `AwqGEMVLinear`: `GEMV`: 40; `CUDA` |
| `AWQ_GEMV_TRITON` | `awq_gemv_triton` | `AwqGEMVTritonLinear`: `GEMV`: 0; `CUDA`, `ROCM`; explicit-only, Linux, FP16 |
| `AWQ_GEMV_FAST` | `awq_gemv_fast` | `AwqGEMVFastLinear`: `GEMV_FAST`: 30; `CUDA`; `LLMAwqLinear`: `LLM_AWQ`: 100; `CUDA` |
| `AWQ_TORCH_INT8` | `awq_torch_int8` | `TorchInt8AwqLinear`: `GEMM`: 0; `CPU` |
| `AWQ_TORCH_FUSED` | `awq_torch_fused` | `TorchFusedAwqLinear`: `GEMM`: 20; `CPU`, `XPU` |
| `AWQ_TORCH_ATEN` | `awq_torch_aten` | `TorchAtenAwqLinear`: `GEMM`: 110; `CPU` |
| `AWQ_TORCH_CPU_AVX512` | `awq_torch_cpu_avx512` | `TorchCpuAvx512AwqLinear`: `GEMM`: 120; `CPU` |
| `AWQ_TORCH` | `awq_torch` | `AwqTorchLinear`: `GEMM`: 10; `CPU`, `CUDA`, `ROCM`, `XPU`, `NPU`, `MPS`. `AwqGEMVTorchLinear`: `GEMV`: 0; CPU-only fallback. `AwqGEMVFastTorchLinear` and `LLMAwqTorchLinear`: `GEMV_FAST` and `LLM_AWQ`: 0; `CPU`, `CUDA`, `ROCM`. |
| `AWQ_BITBLAS` | `awq_bitblas` | `AWQBitBlasKernel`: `GEMM`: 0, `BITBLAS`: 30; `CUDA` |
| `AWQ_EXLLAMA_V2` | `awq_exllama_v2` | `AwqExllamaV2Linear`: `GEMM`: 80; `CUDA` |
| `PARO_CUDA` | `paro_cuda` | `ParoLinear`: `PARO`: 55 (0 on ROCm); `CPU`, `CUDA`, `ROCM`, `XPU`, `NPU`, `MPS` |
| `PARO_TRITON` | `paro_triton` | `ParoTritonLinear`: `PARO`: 10 on ROCm, 0 on CUDA; `CUDA`, `ROCM` |
| `FP8_TORCH` | `fp8_torch` | Load-only `TorchFP8Linear`: `FP8`: 15; `CPU`, `CUDA`, `ROCM`, `XPU`, `MPS`. Not the MLX backend. |
| `NVFP4_TORCH` | `nvfp4_torch` | `NVFP4Linear`: `NVFP4`: 100. Fused Triton for eligible FP16/BF16 inference on `CUDA` and `ROCM`. Torch tile decoding on `CPU`, for FP32, and when the fused path is unavailable. See [NVFP4 weight-only inference](FP8-and-NVFP4#nvfp4-weight-only-inference). |
| `NF12` | `nf12` | `NF12Linear`: `NF12` (`nf12`): 100; `CPU`, `CUDA`, `ROCM`, `XPU`, `NPU`, `MPS`. BF16 native CUDA/RDNA4 HIP or portable codec/matmul fallback. See [NF12](NF12) for geometry and dependencies. |
| `CPTC` | `cptc` | `CPTCLinear`: `CPTC` (`cptc`): 100; `CPU`, `CUDA`, `ROCM`. Native CUDA SM80+ or ROCm `gfx1200`/`gfx1201` with a Torch fallback. See [CPTC dispatch](CPTC#backend-selection). |
| `MACAQ_TORCH` | `macaq_torch` | `MacaqLinear`: `MXFP4_MACAQ`, `MXFP4`: 100; all declared device families, portable current-call reconstruction. |
| `MACAQ_TRITON` | `macaq_triton` | `MacaqTritonLinear`: `MXFP4_MACAQ`, `MXFP4`: 100; NVIDIA CUDA or ROCm gfx1201 with Triton; selected-device validation. |
| `VPTQ_TORCH` | `vptq_torch` | `VPTQLinear`: `VPTQ`: 100; `CPU`, `CUDA`, `ROCM`, `XPU`, `NPU`, `MPS` |
| `VPTQ_CUDA` | `vptq_cuda` | `VPTQCudaLinear`: `VPTQ`: 110; `CUDA`; AUTO prefers it over Torch when the native runtime probe succeeds |
| `LLVQ_TORCH` | `llvq_torch` | `LLVQLinear`: `LLVQ`: 100. CPU, NVIDIA CUDA, and AMD ROCm with FP16, BF16, or FP32 input. CUDA and ROCm use Triton for shell decoding when available. [LLVQ inference](LLVQ#checkpoint-and-inference) |
| `TETRA_TORCH` | `tetra_torch` | `TetraLinear`: `TETRA`: 100; `CPU`, `CUDA`, `ROCM`, `XPU`, `NPU`, `MPS`; FP16, BF16, and FP32. [Tetra](Tetra) |
| `TETRA_TRITON` | `tetra_triton` | `TetraTritonLinear`: `TETRA`: 0 (explicit only); `CUDA`, `ROCM`; FP16, BF16, and FP32. Requires Triton. [Tetra inference](Tetra#checkpoint-and-inference) |
| `FTQ` | `ftq` | `FTQModelLinear` with priority 100. Uses Triton on NVIDIA GB10 when available and Torch otherwise. [FTQ](FTQ) |
| `FTQ_TORCH` | `ftq_torch` | Forces portable Torch inference on CPU, CUDA, ROCm or XPU. |
| `FITQ_TORCH` | `fitq_torch` | `FITQLinear`: `FITQ`: 100. Portable eager inference on CPU, CUDA, ROCm, XPU, and MPS. Decodes FP32 row tiles during each forward and keeps weights packed between forwards. [FITQ inference](FITQ#inference-backends) |
| `FITQ_CPU` | `fitq_cpu` | `FITQCpuLinear`: `FITQ`: 105. AUTO prefers it on CPU. Uses a JIT-built native decoder for FP32 row tiles in eager inference, with Torch decoding as a fallback. [FITQ inference](FITQ#inference-backends) |
| `FITQ_CUDA` | `fitq_cuda` | `FITQCudaLinear`: `FITQ`: 110. Native eager inference on Linux CUDA SM80+ and ROCm `gfx1200`/`gfx1201`, with automatic GB10 launch tuning. Uses Torch when native execution is unavailable. [FITQ inference](FITQ#inference-backends) |
| `TWLA_TORCH` | `twla_torch` | `TwlaTorchLinear`: `TWLA`: 100. Supports `CPU`, `CUDA`, and `ROCM` with FP16, BF16, or FP32 input. [TWLA](TWLA) |
| `GGUF_TORCH` | `gguf_torch` | `GGUFTorchLinear`: `GGUF`: 15; `CPU`, `CUDA`, `ROCM`, `XPU`, `NPU`, `MPS` |
| `GGUF_TRITON` | `gguf_triton` | `GGUFTritonKernel`: `GGUF`: 45; `CUDA`, `ROCM` |
| `GGUF_CPP_CPU` | `gguf_cpp_cpu` | `GGUFCppKernel`: `GGUF`: 25; `CPU` |
| `GGUF_CPP_CUDA` | `gguf_cpp_cuda` | `GGUFCudaKernel`: `GGUF`: 35; `CUDA` |
| `EXL3_EXLLAMA_V3` | `exl3_exllama_v3` | EXL3 loader branch; ExllamaV3Linear; NVIDIA CUDA or eligible ROCm `gfx1200`/`gfx1201`. [Native ROCm inference](EXL3#native-rocm-inference). |
| `EXL3_TORCH` | `exl3_torch` | EXL3 loader branch; ExllamaV3TorchLinear; portable Torch implementation. |
| `VLLM` | `vllm` | External vLLM loader, not a local qlinear class. |
| `SGLANG` | `sglang` | External SGLang loader, not a local qlinear class. |
| `MLX` | `mlx` | MLX conversion path on Apple Silicon. Supports packed FITQ and EXL3 Q4NX/R4NX inference on compatible MLX-LM architectures. Select MLX explicitly for EXL3. The public checkpoint converter rejects CPTC, LLVQ, Tetra, NVFP4, SINQ, TWLA, and VPTQ. Native `tt-blockfloat` checkpoints take a dedicated CPU loader path. [MLX kernel table](Kernel-Backends-Reference#mlx-checkpoint-holders-and-executable-modules) · [EXL3 rates and shapes](EXL3#mlx-quantization-and-inference-components) |

#### Legacy compatibility members

These are distinct enum values retained for old call sites and saved arguments, not Python enum aliases with the same string value. `_LEGACY_BACKEND_BY_METHOD` rewrites them only when the corresponding quantization method is known. A legacy member not mapped for a method is not automatically a valid backend for that method.

| Legacy member | String value | Method-dependent normalization |
| --- | --- | --- |
| `TORCH_FUSED` | `torch_fused` | `gptq` → `GPTQ_TORCH_FUSED`; `awq` → `AWQ_TORCH_FUSED` |
| `TORCH_INT8` | `torch_int8` | `gptq` → `GPTQ_TORCH_INT8`; `awq` → `AWQ_TORCH_INT8` |
| `TORCH` | `torch` | `gptq` → `GPTQ_TORCH`; `awq` → `AWQ_TORCH`; `fp8` → `FP8_TORCH`; `nvfp4` → `NVFP4_TORCH`; `exl3` → `EXL3_TORCH`; `vptq` → `VPTQ_TORCH`; `llvq` → `LLVQ_TORCH`; `tetra` → `TETRA_TORCH`; `twla` → `TWLA_TORCH`; `nf12` → `NF12`; `cptc` → `CPTC`; `ftq` → `FTQ_TORCH`; `fitq` → `FITQ_TORCH` |
| `TRITON` | `triton` | `gptq` → `GPTQ_TRITON`; `tetra` → `TETRA_TRITON` |
| `EXLLAMA_V2` | `exllama_v2` | `gptq` → `GPTQ_EXLLAMA_V2`; `awq` → `AWQ_EXLLAMA_V2` |
| `EXLLAMA_V3` | `exllama_v3` | `exl3` → `EXL3_EXLLAMA_V3` |
| `BITBLAS` | `bitblas` | `gptq` → `GPTQ_BITBLAS`; `awq` → `AWQ_BITBLAS` |
| `GEMM` | `gemm` | `awq` → `AWQ_GEMM` |
| `GEMM_TRITON` | `gemm_triton` | `awq` → `AWQ_GEMM_TRITON` |
| `GEMV` | `gemv` | `awq` → `AWQ_GEMV` |
| `GEMV_TRITON` | `gemv_triton` | `awq` → `AWQ_GEMV_TRITON` |
| `GEMV_FAST` | `gemv_fast` | `awq` → `AWQ_GEMV_FAST` |
| `TORCH_INT8_AWQ` | `torch_int8_awq` | `awq` → `AWQ_TORCH_INT8` |
| `TORCH_FUSED_AWQ` | `torch_fused_awq` | `awq` → `AWQ_TORCH_FUSED` |
| `TORCH_AWQ` | `torch_awq` | `awq` → `AWQ_TORCH` |
| `BITBLAS_AWQ` | `bitblas_awq` | `awq` → `AWQ_BITBLAS` |
| `PARO` | `paro` | `paro` → `PARO_CUDA` |

`MARLIN`, `MACHETE`, `SWORDFISH`, and `ALLSPARK` are shared canonical backends: method and checkpoint format choose the GPTQ or AWQ sub-kernel. Old strings `gptq_marlin`/`awq_marlin`, `gptq_machete`/`awq_machete`, `gptq_swordfish`/`awq_swordfish`, and `gptq_allspark`/`awq_allspark` normalize to the corresponding shared backend. They are string compatibility aliases, not method-qualified enum members; use `BACKEND.MARLIN`, for example, rather than the removed `BACKEND.GPTQ_MARLIN`.

`normalize_backend(None)` returns `None`; a blank or whitespace-only string also returns `None`. The selector resolves the absence of an explicit backend to AUTO. Nonempty strings are stripped and can match enum values case-insensitively, member names, or the shared-backend string aliases above. Unknown backend names raise `ValueError`; non-string, non-enum inputs raise `TypeError`. Method-aware normalization is why a legacy `"torch"` can mean GPTQ Torch, AWQ Torch, FP8 Torch, EXL3 Torch, or VPTQ Torch rather than one universal kernel.

The strings `"gptq_humming"` and `"awq_humming"` both normalize to the shared `BACKEND.HUMMING` selector. The checkpoint method and format select its sub-kernel.

### Packing, conversion, and runtime initialization

#### Optional projection fusion preserves backend selection

[Projection Fusion](Projection-Fusion) combines eligible post-quantization QKV
or gate/up calls only after backend selection. It is disabled by default; use
`plan = model.fuse()` or `GPTQModel.load(..., fuse=True)` with a qualified
definition. AUTO's selected exact native class is preserved, not replaced by
Torch to make a group eligible. Standalone backend support is broader than
fusion support: native layout, architecture, dtype, effective per-module
settings, and parent-forward checks still apply. See the fusion guide's
[native backend limits](Projection-Fusion#native-backends-and-limits) and pinned
complete inventory for tested classes and explicit exclusions.

#### Backend selection and packing entry points

`utils/importer.py` selects the backend. `utils/packing.py` and the selected kernel's methods pack raw weights or repack quantized tensors. The model loader runs the bundled expert defusing pass for registered architecture conversions.

#### Pack raw quantized weights

`hf_pack_layer()` receives an already-instantiated kernel module and the quantizer's original linear layer, scales, zeros, and optional activation-order index. It dispatches the module's `pack`, `pack_original`, `pack_block`, or `pack_gpu` implementation. [AWQ](AWQ#saved-formats-and-packing) uses `pack_gpu()` when GPU packing is selected and calls `pack()` directly otherwise. QQQ always uses `pack()`.

| Packing control | Behavior |
| --- | --- |
| `pack_impl=None` | Normalizes to `"original"` for this API. |
| `"original"`, `"pack_original"` | Original packer. |
| `"auto"`, `"default"` | Prefer GPU packing when CUDA/HIP is available and the module has `pack_gpu`; otherwise block packing when present, then original. GPTQ embeddings use the original packer so packing follows the vocabulary axis. |
| `"cpu"`, `"block"`, `"pack_block"` | Block packer where implemented; otherwise log a warning and fall back to original. |
| `"gpu"` | GPU packing where available; otherwise warn and use original. Packed output buffers are registered on CPU; this option accelerates packing math rather than setting the final inference placement. |
| Missing `zeros` | Symmetric modules can synthesize `2 ** (bits - 1)`; asymmetric packing without zeros raises. |

Explicit block or GPU packing requests for GPTQ embeddings also fall back to the original packer; those two entry points only handle the linear layout.

When `PackableQuantLinear` uses the original packer inside `torch.inference_mode()`, it registers mutable checkpoint buffers. Before the first forward, you can copy a compatible state dict into the freshly packed layer with `load_state_dict(..., assign=False)` outside inference mode. [Original packer](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/__init__.py)

The generic `PackableQuantLinear.pack_gpu()` reads weights already on the target device in place, avoiding a second full copy of the layer. It caps input-axis blocks using `PACK_GPU_MAX_BLOCK_ELEMS = 4 << 20` (4,194,304 elements). The derived width is rounded to a packing-word boundary and keeps at least one word, so wide projections avoid the former whole-matrix rounding/shift temporaries. This automatic block sizing preserves packed `qweight`/`qzeros` output and does not select inference placement or change `pack_impl`.

The CPU `pack_block()` path uses a separate `PACK_BLOCK_MAX_BLOCK_ELEMS = 1 << 20` (1,048,576 elements) budget, rounded down to a 32-input boundary with a one-word minimum. It quantizes in input-major blocks and batches the shift/reduce over the whole block, including continuous 3-bit and planar packing. The automatic cap bounds per-block temporaries without changing checkpoint words or the selected packing API. It is not a total-memory or all-worker budget. See [CPU block packing](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/cpu-block-packing.md).

#### Repack an existing quantized layer

`hf_repack_layer()` selects the destination class using the source method/format and either calls a native repack hook or copies a shared checkpoint layout before destination `post_init()`. It returns the source unchanged when the requested backend/class already matches. A source already transformed into certain private runtime ABIs is rejected; repack from the checkpoint-layout holder instead.

Runtime initialization can allocate workspace, prepack tiles, shuffle scales/zeros, establish native handles, or create hardware operand buffers. This is why directly copying `qweight` into a different class and immediately calling `forward()` is not a supported general conversion procedure. ExLlama v2 initialization additionally needs its scratch-space arguments.

### Numeric epilogues and input gradients

Portable Torch GPTQ evaluates its packed-weight range before choosing a decode dtype. Its dense fallback decodes in the activation dtype when the reconstructed weights fit, including FP32 and FP64 activations with FP16 checkpoint scales. When decoded weights would overflow the activation dtype, it bypasses fused routes that require narrow operands and keeps the reconstruction and reduction wide until the final output cast. See [Portable GPTQ and AWQ](Kernel-Backends-Reference#portable-gptq-and-awq).

The shared linear helper preserves wider or incomparable stored bias for FP16/BF16 activations by reducing and adding bias with autocast disabled. It uses at least FP32 and promotes both the product and sum to FP64 for FP64 bias. This preserves small residuals when the bias nearly cancels the product. The result rounds once to the activation dtype. A narrower bias can be promoted losslessly. Portable FP4 and VPTQ can use narrower bias when the stored values are exactly representable. Packed CUDA VPTQ reads its stored FP32 bias directly in the epilogue. See [VPTQ CUDA dispatch](VPTQ#cuda-dispatch).

On ROCm, batched FP16/BF16 Torch linear calls with bias flatten to a 2D fused matmul/bias epilogue before restoring the leading shape. Bias is no longer added after an already-rounded matmul result, preserving cancellation and avoiding premature output overflow. Unbiased dispatch and packed checkpoint representation are unchanged.

CPU portable GPTQ with FP16/BF16 input and bias uses `addmm` rather than a separately rounded matmul followed by bias addition. When decoded weights or bias have a wider dtype, the epilogue uses FP32 or FP64 for FP64 operands and disables CPU autocast before the final activation-dtype cast. Native 8-bit `GPTQ_TORCH_INT8` similarly adds bias to its FP32 reduction before output rounding. GGUF CPU dense fallback and the C++ wrappers finish bias before narrowing too; low-precision ggml output with bias can require a corrective FP32-decode/matmul. FP8 requests FP32 biased scaled-mm output on NVIDIA; biased ROCm layers bypass scaled-mm and use W8A16. See [GGUF arithmetic](GGUF#inference-backends-and-arithmetic) and [FP8 storage and forward contracts](FP8-and-NVFP4#torchfp8linear-contract).

On NVIDIA CUDA, portable GPTQ, Torch AWQ, Torch FP8, and Torch GGUF paths keep biased matmul output in at least FP32 through bias addition before rounding to the activation dtype. GPTQ streaming also keeps **unbiased** tile reductions in FP32 so a narrow split reduction cannot overflow prematurely. The shared `matmul_fp32_reduce` helper supplies a custom first-order backward when gradients are required. With FP64 bias, the backward pass also uses FP64 for gradient products and bias reduction. This restores activation/adapter training through these paths, not floating-point training of packed integer codes.

Portable edge cases also retain wide intermediates: FP8 fallback decodes FP32 weights for low-precision activations on non-CUDA devices, under autocast, or when decoded weights cannot safely narrow. Range-safe CUDA/HIP calls retain activation-dtype reconstruction with FP32 GEMM reduction and a wide bias epilogue even when bias dtype differs; biased CPU Paro requests the child ATen product in FP32 before adding the parent's bias; native INT8 decode/reduction locally disables ambient autocast, including the asymmetric matmul. The portable Mamba state update forms input/B products and the C readout in FP32, keeps the D term wide, then casts the final output to the input dtype. These avoid overflow or early rounding before cancellation; they do not change packed formats or remove output-dtype range limits.

| Backend path | Bias and gradient behavior |
| --- | --- |
| `GPTQ_TRITON` (`TritonV2Linear`) | Passes bias into the shared wide dequantize/matmul epilogue; its custom backward returns the correct argument count for input gradients. |
| `AWQ_GEMM` | Preserves input and bias autograd in evaluation mode, including empty-row gradients. Packed integer weights remain non-trainable. |
| Native AWQ GEMM / Marlin | Biased AWQ GEMM requests FP32 native reduction; its large-row dense path also uses the wide helper. Marlin applies channel scale and bias in FP32 before conversion. |
| Native AWQ GEMV / GEMV_FAST / LLM_AWQ | Keeps split-K partials in FP32. With bias, decode and prefill keep the reduced output in FP32 through bias addition before casting once. Work operands remain FP16. |
| ExLlamaV2 (GPTQ and AWQ) | Biased FP16 calls request FP32 output for bias addition. The large-row prefill fallback uses FP16 operands with FP32 accumulation and output, without copying activations or decoded weights to FP32. |
| `GPTQ_TTNN` | Uses the fused BF16 output path when scales and any bias round-trip through BF16 exactly. Otherwise it adds any bias to the FP32 matmul result before the BF16 output cast. [Tenstorrent scale and bias handling](Tenstorrent#load-packed-gptq-on-the-cards) |
| `AWQ_GEMM_TRITON` | Fused calls add bias in FP32 for FP16 inputs and scales, or FP64 for BF16 inputs or BF16/FP32 scales, before casting to the activation dtype. This also applies with `fp32_accum=False`. Backward supplies input and bias gradients, including zero bias gradients for empty rows. |
| `AWQ_GEMV_TRITON` | Adds bias to an FP32 kernel output before casting. When input or bias gradients are needed, uses differentiable temporary dequantization plus matmul rather than the inference-only fused kernel. |
| `PARO_TRITON` | Decode/prefill fused kernels add bias before final conversion. Input/rotation or bias gradient requirements force the dense differentiable plan instead of autotuning a detached fused route. |
| `QQQ_TORCH` | Adds bias inside the shared wide epilogue after its existing activation quantize/dequantize step; this does not remove QQQ's activation quantization. |
| QQQ / BitsAndBytes INT8 | Native QQQ supports FP16 and BF16 on compatible NVIDIA CUDA devices. Use QQQ Torch or AUTO for FP32 activations. BNB's BF16/FP32 INT8 activation quantizer and scale/bias epilogue stay FP32. See [QQQ](QQQ#dynamic-activation-quantization) and [BitsAndBytes](BitsAndBytes). |
| `GGUF_TRITON` | BF16/FP32 inputs use row-scaled FP16 staging when unbiased, or FP32 activations/dots and wide K-quant metadata when biased. Bias and restored row scales apply before output conversion; see [GGUF arithmetic](GGUF#triton). The class remains inference-only. |

With autograd enabled, `GPTQ_TORCH` and `GPTQ_TRITON` use differentiable Torch decoding when `scales.requires_grad` is true, even in `eval()` with a frozen input. SINQ also checks `sinq_scale.requires_grad`. Running a previous forward under `torch.no_grad()` does not lock subsequent calls into the inference path.

Raw inference launches now yield to differentiable alternatives when autograd is active: `GGUF_TRITON` uses its Torch parent if the activation or bias requires gradients; BitsAndBytes four-bit Triton acceleration uses the vendor path if input gradients are required. This preserves those gradients without claiming backward support for the raw kernels or expanding their training declarations.

These are backend-specific changes: final results still must fit the requested dtype, and temporary dense fallback weights are not retained between forwards. The [source arithmetic guide](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/cuda-quantized-bias-epilogue.md) contains flows and recorded device measurements for the portable CUDA paths.

Native and Triton AWQ GEMM do not enter internal inference mode when input/bias gradients are needed or an adapter is attached. Built-in `Lora.apply()` returns a new sum instead of updating the base output in place, preserving custom-autograd views and adapter gradients. This does not make every adapter-compatible backend trainable; the backend's own gradient contract still applies. See [EoRA runtime loading](EoRA#runtime-loading).

### Strided tensor operands

Selected low-level helpers now preserve logical values for non-contiguous views rather than assuming every supplied tensor has dense storage. This is operand normalization, not a new backend, packed format, or expansion of hardware/shape eligibility.

| Helper / path | Strided operand handling |
| --- | --- |
| GPTQ `triton_utils/dequant.py::dequant()` | Makes `qweight`, `scales`, `qzeros`, and `g_idx` contiguous before dense-offset decoding. |
| Paro Triton dequantization / GEMM | Normalizes packed weights, scales, and zero points; fused GEMM also normalizes activations. |
| BitsAndBytes Triton NF4/FP4 | Normalizes packed bytes, absmax scales, codebook, GEMM activations, and bias. Global nibble parity still handles odd input widths. |
| BitsAndBytes direct INT8 | Packs flattened activation rows and quantized INT8 rows contiguously before native vectorwise quantization/matmul, including last-token row-strided views. |
| GPTQ/AWQ Marlin | Makes activations contiguous when the last dimension has non-unit stride, including transposed prefill views; existing unit-stride inputs avoid that copy. |
| GPTQ/AWQ CPU ATen and fused INT4 | Makes activation rows contiguous before CPU int4pack matmul, including strided row and column views. |
| QQQ direct Triton `dynamic_quant()` | Normalizes activation rows. The public class still selects Triton only for already-contiguous eligible inputs. |
| W4A-FP8 prepacked GEMM | Normalizes activation codes, token scales, weight operands, group scales, and bias. |
| W4A INT4-to-E4M3 unpack | Uses the actual packed-input and destination row/column strides rather than forcing a contiguous destination. |
| W4A-NVFP4 pack / decode | Normalizes input activations for every packing recipe, and packed codes/swizzled scales for decoding. |
| NF12 HIP linear | Normalizes flattened activation rows and restores all caller leading dimensions on every execution route. |
| EXL3 activation paths | The Torch helper handles FP32 and BF16 inputs that fail the initial finiteness probe, including non-contiguous views. After the probe passes, CUDA BF16 uses the native FP16 bridge with on-device row scaling. See [EXL3 dispatch](EXL3#inference-implementations). |

Contiguous copies can add transient memory and work for a strided input; they do not authorize retaining expanded weights between forwards. Helpers that require contiguous input and are not listed here retain their existing contracts. See [kernel utilities](Kernel-Backends-Reference#triton-v2-and-triton-utilities), [W4A transport](FP8-and-NVFP4#triton-packing-and-encoded-transport), and [NF12](NF12#inference-and-native-dependencies) for method-specific details.

### Runtime cache lifetime

Cached kernel-validation failures retain error type/message data and construct a fresh exception for each caller; GGUF optional-library failures retain text. These caches no longer keep the first caller's traceback and model alive after a failed probe. See [validation cache lifetime](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/kernel-validation-and-cache-lifecycle.md).

GPTQ reorder metadata derives `ret_idx` with one stable argsort; fused Torch inference skips the input gather when that permutation is identity. This does not change activation-order semantics or introduce a user flag.

Runtime availability is checked before shape validation, including Machete. ExLlama v2 handles and GGUF CUDA execution plans are invalidated when their packed source tensors change; the latter uses an eight-plan LRU with immediate native-plan release on eviction. Fused CPU training/device transitions restore the saved packed checkpoint state before leaving the transformed inference layout. See [availability and runtime-state lifecycle](Kernel-Backends-Reference#availability-and-runtime-state-lifecycle).

Native 8-bit GPTQ INT8 releases its in-memory checkpoint `qweight` after `post_init()` when an exact round trip from the derived layout is possible. Exports recover the original GPTQ words as needed. The derived centered INT8 codes and group metadata are non-persistent and refresh after source edits, loads, or moves. Call `clear_weight_cache()` after unversioned inference-tensor mutation. ExLlama v2 keys act-order handles after native permutation metadata is populated so unchanged forwards reuse the completed handle. Paro cache clear also recomputes the identity-rotation shortcut, and EXL3 tracks sign/codebook metadata edits while keeping its wide-input helper out of checkpoint keys. See [native INT8 lifecycle](Kernel-Backends-Reference#native-int8-and-the-retired-awq-expansion), [Paro](ParoQuant#backend-reference), and [EXL3](EXL3#inference-implementations).

Current inference paths also protect intermediate numeric range: CUDA FP16/BF16 Torch matmul/linear helpers request FP32 reduction output before casting back; FP8/FP4 scale application and VPTQ residual/normalization arithmetic widen before the final cast. CPU ATen INT4 paths retain FP32 scale/offset metadata when narrowing would lose range or affine identity. Marlin avoids atomic partial-output reduction when FP32 reduction is selected. These are backend-specific fixes, not a new quantization format or a guarantee that an unrepresentable final output becomes finite. See [GGUF chunk precision](GGUF#inference-backends-and-arithmetic) and [QQQ activation scaling](QQQ#implementation-internals) for method-specific behavior.

The Triton dequantize-plus-matmul helper uses the same CUDA FP32-reduction helper, including transpose mode. On HIP, batched low-precision Torch linear calls with bias flatten to a 2D fused epilogue so the matmul is not rounded before a cancelling bias is added.

`TorchFusedLinear` and `TorchAtenLinear` refresh activation-order indexing when `g_idx` changes and rebuild derived scale/zero metadata after checkpoint loads, device/dtype moves, or observable source-buffer changes. They keep the transformed packed-weight layout rather than reconstructing dense weights. ExLlama v2 GPTQ/AWQ handles no longer retain dense-weight scratch (`temp_dq_size()` returns zero); row-count fallback reconstruction is temporary for the current call, so peak memory can still include it.

`gptqmodel/nn_modules/qlinear/_runtime_cache.py` supplies `tensor_cache_key()` for safely identifying tensor-backed cached state. The key accounts for tensor identity, version where available, data pointer, device, dtype, shape, and inference-tensor status. A shape/data-pointer-only key would miss in-place updates or allocator reuse.

The helper is not a global model cache and is not a disk checkpoint cache. Its source documents invalidation on state-dict load, device/dtype movement, and training transitions in the classes that own packed-weight caches. Inference tensors can be mutated inside `InferenceMode` without a normal version counter; callers that do so must call the module's `clear_weight_cache()` explicitly. Kernel-specific buffers and initialization rules still apply; the helper does not rebuild a private runtime ABI automatically.

For kernel development, distinguish permitted packed quantized state from a dense or expanded weight cache. The repository's storage policy forbids retaining expanded/dequantized weights between operations; an implementation using temporary dequantization must release it after its consuming operation. Inspect a backend's actual memory behavior rather than assuming that `persistent=False` means it occupies no memory. W4A FP8 and NVFP4's mixed FP8 lane now materialize their E4M3 weight operands per forward; NVFP4 retains only its packed alternate FP4 planes and their scales. Checkpoint INT4 size alone is still not a runtime memory estimate; see [W4A storage details](FP8-and-NVFP4#runtime-staging-and-exact-int4-representation).

### Source files

- [`gptqmodel/utils/arch.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/arch.py) and [`gptqmodel/nn_modules/qlinear/torch.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/torch.py) — architecture families and fused GPTQ gates.
- [`gptqmodel/nn_modules/qlinear/gemv_awq.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/gemv_awq.py) and [`gptqmodel/quantization/awq/modules/triton/gemv.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/quantization/awq/modules/triton/gemv.py) — explicit portable GEMV layout reader.
- [`gptqmodel/nn_modules/qlinear/bitsandbytes_triton.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/bitsandbytes_triton.py) — fused four-bit inference and opt-in/default dispatch.
- [`gptqmodel/nn_modules/qlinear/allspark.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/allspark.py), [`allspark_awq.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/allspark_awq.py) — AllSpark method contracts and repacking.
- [`gptqmodel/utils/allspark.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/allspark.py), [`allspark_hip.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/allspark_hip.py) — device gates and extension dispatch.
- [`pyproject.toml`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/pyproject.toml)
- [`gptqmodel/utils/backend.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/backend.py)
- [`gptqmodel/utils/importer.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/importer.py)
- [`gptqmodel/models/auto.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/models/auto.py)
- [`gptqmodel/models/loader.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/models/loader.py)
- [`gptqmodel/nn_modules/qlinear/__init__.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/__init__.py)
- [`gptqmodel/nn_modules/qlinear/_numerics.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/_numerics.py) — operation-local FP32 reduction helpers.
- [`gptqmodel/nn_modules/qlinear/_runtime_cache.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/_runtime_cache.py)
- [`gptqmodel/utils/packing.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/packing.py)
- [`gptqmodel/utils/marlin.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/marlin.py)
- [`gptqmodel/utils/machete.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/machete.py)
- [`gptqmodel/utils/swordfish.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/swordfish.py)
- [`gptqmodel/nn_modules/qlinear/torch_int8_awq.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/torch_int8_awq.py)
- [`gptqmodel/nn_modules/qlinear/w4a_floatx.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/w4a_floatx.py)
- [`gptqmodel/nn_modules/qlinear/w4a_nvfp4.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/w4a_nvfp4.py)
- [`docs/torch_fused_int4_transformations.md`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/torch_fused_int4_transformations.md)
- [`docs/rocm-quant-blas-backend.md`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/rocm-quant-blas-backend.md)

### See also

- [Kernel Backends Reference](Kernel-Backends-Reference)
- [Loading and Inference](Loading-and-Inference)
- [Packing Formats and Compatibility](Packing-Formats-and-Compatibility)
- [Memory, Offload, and Multi-GPU](Memory-Offload-and-Multi-GPU)
- [FP8 and NVFP4](FP8-and-NVFP4)
- [MLX and Apple Silicon](MLX-Apple-Silicon)
- [Serving](Serving)
- [Troubleshooting and FAQ](Troubleshooting-and-FAQ)
