# Kernel backends reference 🔩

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

Runtime tuning below uses [KernelConfig](QuantizeConfig-Reference#kernel-policy): pass `kernel=...` through the quantization/load API. Kernel-policy fields are not environment variables; build/cache and diagnostic controls remain separate.

<a id="kernel-backends-reference"></a>

Find the exact class, packed layout, and runtime conditions behind a backend name. This reference is for integrators and kernel developers; if you only want to load a model, begin with [Inference Backends](Inference-Backends).

## 🧭 Choose and understand

Read a kernel’s contract as a conjunction: **method + checkpoint format + dimensions + quantization controls + activation dtype + device + available implementation**. Matching one column never establishes the rest.

| Task | Choose this when | Consider another path when |
| --- | --- | --- |
| Find the class behind a backend | You need its layout owner and declared support. | You just need a first model load; use [Inference Backends](Inference-Backends). |
| Diagnose a rejected layer | You have its shape, group size, format, dtype, and device. | You only know its nominal bit width. Inspect checkpoint metadata first. |
| Pack or repack a layer | You own the raw-weight or packed-source lifecycle and can preserve metadata. | You expect the helper to calibrate or discover a full model. |
| Implement or change a kernel | You can check independent numerics, storage lifetime, and exact-device behavior. | A declaration/import is your only evidence of correctness. |

**Before you begin:** distinguish raw packing, checkpoint loading, runtime repacking, and forward execution. They can be supported independently. NVIDIA CUDA and AMD ROCm declarations remain separate; Triton is an implementation tool, not a hardware support guarantee.

| Reading level | Start here |
| --- | --- |
| Choose / understand | [Storage concepts](#packed-storage-and-execution-concepts), [backend/class/layout map](#backend--class--layout--device) |
| Use it | [First compatibility probe](#-first-compatibility-probe), [packing utilities](#packing-utilities-and-extension-packers) |
| Go deeper | [Exact contracts](#exact-declared-quantization-contracts), the kernel-family sections, and [implementation validation](#kernel-implementation-and-validation-checklist) |

See [Dtypes and Formats](Dtypes-and-Formats) before comparing integer codes, FP8, GGUF qtypes, and lossless BF16 encoding as if they were interchangeable weight representations.

Guide source: [__init__.py](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/__init__.py), [packing.py](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/packing.py).

### Overview

This page describes the quantized linear implementations, packing boundaries, support declarations, and native extension sources in GPT-QModel. Use [Inference Backends](Inference-Backends) to choose a backend; use this reference to understand exactly which class executes a layer, what it stores, and why validation can reject a seemingly compatible checkpoint.

The detailed inventory retains public source citations at commit [`cef22713c`](https://github.com/ModelCloud/GPTQModel/tree/cef22713c6af31a04abb8496cb2306f64e67479e). Optional dependencies, installed Torch operators, target architecture, tensor qtype, and per-layer dimensions remain part of the executable contract. Declaration tables are not a promise that every declared combination works without runtime validation.

## 🚀 Use it

### 🔎 First compatibility probe

This layer-level **API demo** checks raw-weight packing feasibility for a concrete GPTQ INT4 contract on NVIDIA CUDA. It does not load a model, execute a kernel, benchmark it, or prove that an existing checkpoint can be repacked.

```python
from gptqmodel.utils.packing import hf_check_packing_feasibility

can_pack = hf_check_packing_feasibility(
    bits=4,
    group_size=128,
    desc_act=False,
    sym=True,
    format="gptq_v2",
    quant_method="gptq",
    device="cuda:0",  # NVIDIA CUDA example; preserve the target ordinal.
    in_features=4096,
    out_features=4096,
)
print(can_pack)
```

`False` means this contract has no feasible raw packer; invalid arguments/enums can raise `ValueError`. For AMD ROCm, use a target that resolves to the ROCm family and verify a consumer that explicitly declares `DEVICE.ROCM`. Do not treat this CUDA example as a cross-vendor qualification. When starting from packed tensors instead of dense weights, inspect the helper’s `repack=True` path and the source layout restrictions in [Packing Formats](Packing-Formats-and-Compatibility#usage-probe-pack-initialize-repack).

For model loading, use `GPTQModel.load(..., backend=BACKEND.AUTO)` as shown in [Inference Backends](Inference-Backends#loading-and-selecting-a-backend); a layer probe is not a full-model loader. [Probe source](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/packing.py).

### Packing utilities and extension packers

#### Stable layer APIs

```python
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
```

The scales/zero inputs use quantizer-native `[out_features, num_groups]` layouts. For symmetric modules, omitted zeros can be synthesized; asymmetric modules require zeros. `pack_impl=None` means original packing; `auto` prefers GPU packing where implemented, then block, then original. [AWQ](AWQ#saved-formats-and-packing) uses the GPU selection to stage its own packer. QQQ ignores `pack_impl`. GPU packing returns CPU-registered packed buffers; final module placement is separate.

```python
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

Repacking selects the destination kernel by source method/format, then uses a native repack hook or copies compatible checkpoint tensors and performs destination initialization. Sources already converted to certain private runtime ABIs are rejected. An initialized runtime matrix is not necessarily a valid checkpoint-layout source.

`hf_check_packing_feasibility()`, `hf_check_best_packing_format()`, and `hf_post_init()` support integration checks and initialization. `hf_select_quant_linear` and `hf_select_quant_linear_v2` are in `gptqmodel/utils/importer.py`.

#### Planar packing

`utils/planar_packing.py` implements GPTQ_P split-plane packing. It requires int32 words and aligned groups of 32 logical codes for its row/column helpers.

| Logical bits | Plane widths, low to high |
| --- | --- |
| 2 | 2 |
| 3 | 2 + 1 |
| 4 | 4 |
| 5 | 4 + 1 |
| 6 | 4 + 2 |
| 7 | 4 + 2 + 1 |
| 8 | 8 |

Each plane width divides 32; a field never straddles a word boundary. For every 32 codes, the plane words are adjacent in low-to-high order. Single-plane 2/4/8-bit layouts are bit-identical to continuous packing; planar 3-bit is **not** the same as the continuous cross-word 3-bit layout. The helpers are `planar_pack_rows`, `planar_unpack_rows`, `planar_pack_cols`, and `planar_unpack_cols`.

#### CPU block packing

`qlinear/pack_block_ext.py::pack_block_cpu` loads the block-packing extension and calls `torch.ops.gptqmodel.pack_block_cpu` with weight, scales, zeros, g_idx, bit width, word width, input block size, and worker count. Its native source is `gptqmodel_ext/pack_block_cpu.cpp`. This wrapper raises if the extension cannot load; higher-level pack selection determines whether an alternative is available.

<!-- workflow:start -->
## Workflow at a glance

![Packed-layer state lifecycle. Raw packing, repacking, and state changes have different initialization needs.](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/kernel-backends-reference.svg)

**Reading the diagram:** Independent entry routes. Initialization is kernel-specific; scratch is not universal. Dense or expanded weight caches may not survive their consuming operation.

<details>
<summary>Text version of the workflow</summary>

- **Raw packing:** Quantizer outputs → hf_pack_layer → Initialize if required → Layer forward.
- **Existing packed source:** Checkpoint-layout layer → hf_repack_layer → Initialize target → Layer forward.
- **Changed packed state:** State changes → Invalidate owned state → Reinitialize as needed → Next forward.

</details>

[Open full-size SVG](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/kernel-backends-reference.svg)
<!-- workflow:end -->

## 🔬 Go deeper

| Reference area | Jump to |
| --- | --- |
| Compilation / CUDA graphs | [Capability declarations](#compile-and-cuda-graph-capabilities) |
| Fused/native integer kernels | [Marlin](#marlin-and-caller-owned-scratch), [Machete](#machete), [Swordfish](#swordfish), [ExLlama](#exllama-v2-and-v3) |
| Portable / compiler-backed paths | [Torch](#torch-families), [Triton](#triton-v2-and-triton-utilities), [BitBLAS](#bitblas-and-target-detection) |
| Other representations | [GGUF](#gguf-family), [FP8/FP4](#fp8-fp4-and-w4a-activation-families), [NF12](#nf12-lossless-bf16-encoding), [MACaQ](#macaq-packed-kernels) |
| Alternative execution stacks | [MLX](#mlx-checkpoint-holders-and-executable-modules), [Tenstorrent](#tenstorrent-kernels-and-native-block-floats) |
| Build / lifecycle / correctness | [Native source map](#native-ccuda-source-map), [runtime state](#availability-and-runtime-state-lifecycle), [validation checklist](#kernel-implementation-and-validation-checklist) |

### Compile and CUDA-graph capabilities

Quantized kernels declare compilation and eager graph-capture capabilities separately from the static-cache generation policy:

| Declaration | Meaning | Base default |
| --- | --- | --- |
| `SUPPORTS_COMPILE_LEVEL` | Highest declared `torch.compile` level for the kernel's forward in its default runtime state on its primary device. | `COMPILE_LEVEL.EAGER` |
| `SUPPORTS_COMPILE_LEVEL_BY_DEVICE` | Optional override keyed by `torch.device.type`, e.g. `"cpu"`. Applies only if declared on that class, never via inheritance or for `NOT_APPLICABLE` kernels. | None |
| `SUPPORTS_GRAPH_CAPTURE` | Whether its eager forward can run inside explicit `torch.cuda.graph(...)` capture. | `False` |
| `SUPPORTS_COMPILE` | Whether full-graph tracing is clean and compiled decoding has measured faster on the claimed hardware. Native static-cache generation uses this policy. | `False` |
| `SUPPORTS_COMPILE_EAGER_REASON` | Reason to keep static-cache generation eager for a kernel that declares `INDUCTOR` or higher. | `None` |

`COMPILE_LEVEL` is an ordered enum in `gptqmodel.nn_modules.qlinear._compile_support`:

| Level | Contract |
| --- | --- |
| `NOT_APPLICABLE` (`-1`) | MLX, TTNN, or XLA owns execution through its own compiler/runtime. |
| `EAGER` (`0`) | Eager forward is the declared level; no full-graph compile capability is claimed. |
| `DYNAMO` (`1`) | `torch.compile(fullgraph=True, backend="eager")` traces without graph breaks. |
| `AOT_EAGER` (`2`) | Adds `backend="aot_eager"` with fake/meta tensors and AOT Autograd. |
| `INDUCTOR` (`3`) | Adds lowering through `backend="inductor"`. |
| `CUDAGRAPH` (`4`) | Adds compiled CUDA-graph capture through `mode="reduce-overhead"`. |

Each higher compile level includes the lower levels. Eager graph capture is independent. For example, `TorchLinear` declares `INDUCTOR` on CPU and `EAGER` by default for its CUDA streaming path, with eager CUDA capture enabled. `TorchFP8Linear`, `AwqTorchLinear`, `BitsAndBytesLinear`, `MacaqLinear`, `QQQTorchLinear`, and `VPTQLinear` opt into compiled generation. A kernel that reaches `INDUCTOR` on CPU or by default can still leave automatic static-cache compilation off, with a recorded reason. See [static-cache generation](Loading-and-Inference#static-cache-generation-and-compilation) for model-level behavior and overrides.

To inspect an already loaded native quantized model without guessing from backend names:

```python
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.nn_modules.qlinear._compile_support import describe_kernel

native_model = getattr(model.model, "_orig_mod", model.model)
for name, layer in native_model.named_modules():
    if isinstance(layer, BaseQuantLinear):
        print(name, describe_kernel(layer))
```

`describe_kernel()` returns `kernel`, `module`, `compile_level`, `compile_level_cpu`, `graph_capture`, `compiled_generation`, and `compiled_generation_reason`. Use `compile_level(kernel, device_type="cpu")` to query the CPU declaration explicitly. If no device is given, a loaded instance uses its packed-buffer device when available; a class uses its default declaration. A level is not a device support check or a guarantee for every dtype, shape, Torch version, or full-model graph.

For a loaded `GGUFTorchLinear` or `GGUFTritonKernel`, `graph_capture_safe(layer)` checks the stored qtype against that kernel's own `GRAPH_CAPTURE_QTYPES` through `supports_graph_capture()`. Passing the class returns its general declaration. An instance hook can only narrow a class declaration of `True`. The ggml-backed `GGUFCppKernel` and `GGUFCudaKernel` declare `False`. The Torch GGUF CPU Inductor measurement is separate; it does not extend the CUDA-capture qtype list. See capture and warmup for [Torch GGUF](GGUF#torch-execution) and [Triton GGUF](GGUF#triton).

The [complete kernel matrix](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/kernel-compile-matrix.md) lists class-specific declarations. The [protocol](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/_compile_support.py) defines their meaning; [registry tests](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/tests/kernels/test_kernel_compile_protocol.py) check explicit declarations and matrix consistency, and the `test_kernel_compile_levels_*.py` suites measure constructed instances on hardware. See [generation policy and explicit overrides](Loading-and-Inference#static-cache-generation-and-compilation) before enabling compiled decoding.

Current declarations include these measured cases:

| Kernel family | Compile level | Eager graph capture | Scope of the recorded measurement |
| --- | --- | --- | --- |
| Native Marlin, ExLlamaV2, AllSpark (GPTQ/AWQ), AWQ GEMM/GEMV/GEMV_FAST/LLM_AWQ, Paro CUDA, VPTQ CUDA | `EAGER` | `True` | sm_80: eager capture/replay matched eager output; custom-op or tracing limitations still block higher compile levels. |
| `BitsAndBytesLinear` | `CUDAGRAPH` | `True` | sm_89, sm_120, gfx1201. Permits automatic static-cache compilation. |
| `MacaqLinear` | `CUDAGRAPH` | `False` | `MACAQ_TORCH` permits automatic static-cache compilation. The eager forward copies a table from host to device. |
| `QQQTorchLinear` | `CUDAGRAPH` | `False` | Portable QQQ opts into static-cache compilation; native QQQ and MLX QQQ do not. |
| `VPTQLinear` | `CUDAGRAPH` | `True` | Portable VPTQ opts into static-cache compilation; `VPTQCudaLinear` remains opted out even though it supports eager graph capture. |
| `ParoTritonLinear` | `CUDAGRAPH` | `True` | Non-identity rotation measured in a full-graph Inductor trace and CUDA-graph execution on RTX 5090. Automatic static-cache compilation stays off. [Paro runtime](ParoQuant#backend-reference) |
| `GGUFTritonKernel` | `EAGER` | `True` | On RTX 5090, replay matched eager bitwise with same and changed inputs for `Q1_0`, `Q1_0_g128`, `Q4_K`, `Q5_K`, and `Q6_K`, including wide-scale `Q6_K`. Automatic static-cache compilation stays off. |
| `AwqTorchLinear` | `CUDAGRAPH` | `True` | Eager graph capture and replay measured on sm_89 with Torch 2.15.0+cu132. The CPU compile level is `INDUCTOR`. |
| `AwqGEMVFastTorchLinear`, `LLMAwqTorchLinear` | `INDUCTOR` | `False` | CPU full-graph probes on Torch `2.16.0.dev20261021+cpu`; automatic static-cache compilation stays off. |
| `FTQModelLinear` | `EAGER` | `False` | FTQ dispatches packed projections outside the compiled graph. [FTQ declarations](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/ftq.py#L568-L570) |
| `TwlaTorchLinear` | `INDUCTOR` | `False` | CPU probes with `kotms=True` and `act_bits=16` passed without graph breaks. Automatic static-cache compilation stays off. [TWLA runtime](TWLA#checkpoint-and-inference) |

These declarations do not certify every shape or device. In particular, FP8 eager capture depends on a native-FP8 execution path; sm_80's host-round-trip fallback is not capturable.

The following CPU paths declare `INDUCTOR` and were probed with `fullgraph=True`. Reaching that level alone does not opt a kernel into automatic static-cache compilation.

| Kernel | CPU path |
| --- | --- |
| `TorchCpuAvx512Linear`, `TorchCpuAvx512AwqLinear` | Inductor calls the native packed AVX512-BF16 INT4 GEMM when the hardware and layer qualify. Tracing takes the output width from the scales, which keeps non-square AWQ projections shaped correctly. |
| `NF12Linear` | `post_init()` resolves the exponent base before tracing. The compiled decoder handles escape rows with a fixed-shape gather. |
| `ParoLinear` | Non-identity rotations are traceable. `optimize()` or an eager warmup prepares the eligible AVX512-BF16 or ATen packed layout. A cold `fullgraph=True` trace skips setup and uses a traceable fallback if no packed path qualifies. AVX512 and ATen can both trace with bias when the prepared layout is eligible. The packed ATen path needs the same FP16/BF16 activation dtype as the prepared layout and adds bias before narrowing the FP32 product. Automatic static-cache compilation stays off. |
| `QQQTorchLinear` | Eager warmup prepares the packed QQQ operands and native kernel. If that cache is absent when tracing, the portable INT8 path uses `torch._int_mm`. |
| `VPTQLinear` | Portable codebook lookup and reconstruction are traceable; the CPU declaration is separate from native CUDA VPTQ. |
| `TorchQuantEmbeddings` | Tracing supports whole-table lookup and eligible row decoding with metadata from an eager forward. Without the row metadata, tracing dequantizes the table for the current lookup. |

See the [CPU layer probes](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/tests/kernels/test_kernel_compile_levels_cpu.py) and [NF12 escape-row decoder test](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/tests/test_nf12_codec.py).

After a CPU inference warmup, compiled calls that need an activation gradient on `TorchFusedLinear`, `TorchAtenLinear`, `TorchFusedAwqLinear`, or `TorchAtenAwqLinear` use a differentiable matmul instead of the no-grad int4pack kernel. The trace decodes a temporary from the live runtime layout without restoring or mutating checkpoint buffers. GPTQ applies its activation order to the input when needed. Subsequent eligible no-grad calls can still use the fused kernel. See the [compiled CPU int4pack fallback](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/cpu-int4pack-compiled-grad.md).

### Packed storage and execution concepts

When restoring a checkpoint, GPT-QModel constructs packed layer templates under `torch.device("meta")`. FITQ, MACaQ and Tetra respect the default device for packed buffers, so these templates reserve no CPU storage for the weights. [Packed buffer placement tests](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/tests/test_meta_packed_module_buffers.py)

| Term | Meaning |
| --- | --- |
| Checkpoint layout | Serialization of quantized codes and metadata. GPTQ, AWQ GEMM, QQQ, VPTQ, GGUF, and EXL3 do not share one universal packed layout. |
| Runtime ABI | A kernel-private representation created after loading: tiled/prepacked matrices, scale permutations, native handles, or specialized INT4 operator inputs. |
| Group size `-1` | Channelwise grouping represented by the class's full input dimension rather than a fixed finite group length. |
| `desc_act` / `g_idx` | Activation-order grouping and input-to-group mapping. Some kernels reorder operands; others reject activation ordering. |
| `pack_dtype` | Integer word storage dtype, not the logical quantization bit width or activation dtype. |
| `SUPPORTS_FORMATS` priority | Positive values enter AUTO ordering; zero retains explicit support without generic AUTO selection. `auto_select_priority(format, dtype)` can lower the effective rank for a requested dtype. |
| `post_init()` | Runtime initialization after packed checkpoint buffers have been populated; not a substitute for loading missing weights. |
| Raw packing | Encoding quantizer outputs from an original layer; requires a pack API and is distinct from loading/repacking existing codes. |

For standard aligned GPTQ INT4 with int32 words, input width `I`, output width `O`, and `G` groups, `qweight` is `[I/8, O]`, `qzeros` is `[G, O/8]`, `scales` is `[G, O]`, and `g_idx` is `[I]`. These are checkpoint-side shapes; a runtime-transformed class may no longer expose that ABI after initialization. GPTQ v1/v2 zero-point interpretation must be preserved when converting; a raw copy of `qzeros` is not always a semantic conversion.

### Backend → class → layout → device

Paths in this table are relative to `gptqmodel/nn_modules/qlinear/`. Portable classes enumerate their device families; an `ALL` declaration, where present, does not prove that every runtime implements every required operation. Device-sensitive validators can narrow declarations. MLX rows are **checkpoint holders**, not directly executable Torch layers. EXL3 classes live outside qlinear and are listed separately afterward. The [Tenstorrent kernel table](#tenstorrent-kernels-and-native-block-floats) adds XLA/TTNN and the native block-float family.

`CUDA` in a support declaration means NVIDIA; AMD must be declared as `ROCM`. The selector normalizes HIP's `cuda` spellings to `DEVICE.ROCM`, keeps concrete target ordinals, and translates back to Torch devices only for execution. CUDA availability and HIP's synthetic SM tuples cannot admit a CUDA-only kernel. Thus `TritonV2Linear` is not a ROCm GPTQ backend; use `TorchLinear` and its independently gated ROCm fast paths. AllSpark's ROCm validator checks gfx1200/gfx1201 on every requested target (all visible GPUs for an indexless family selector), and warms up on the selected GPU.

These are layer-level contracts, not a model-loader allowlist. For example, `AwqMacheteLinear` declares Marlin-format support, but the local model loader requires the matching Marlin backend or MLX for a serialized Marlin checkpoint. The same boundary applies to serialized BitBLAS checkpoints; see [format-specific loader branches](Inference-Backends#format-specific-loader-branches).

Native AWQ/QQQ device metadata also does not establish that CUDA/PTX extension sources run on ROCm. The [AWQ](AWQ) and [QQQ](QQQ) pages distinguish declarations from the native implementation's portability constraints.

| BACKEND | Class and qlinear source | Checkpoint / runtime packing relationship | Declared device families |
| --- | --- | --- | --- |
| `ALLSPARK` | `AllSparkLinear`<br>`allspark.py` | GPTQ/GPTQ_V2 W8 → device-specific W8A16 packed layout | `CUDA`, `ROCM` |
| `ALLSPARK` | `AllSparkAwqLinear`<br>`allspark_awq.py` | AWQ GEMM W8 → device-specific W8A16 packed layout with zeros | `CUDA`, `ROCM` |
| `GPTQ_BITBLAS` | `BitblasLinear`<br>`bitblas.py` | GPTQ/BitBLAS → BitBLAS transformed weight/scales/zeros | `CUDA` |
| `AWQ_BITBLAS` | `AWQBitBlasKernel`<br>`bitblas_awq.py` | AWQ GEMM/BitBLAS → BitBLAS transformed weight/scales/zeros | `CUDA` |
| `BITSANDBYTES` | `BitsAndBytesLinear`<br>`bitsandbytes.py` | bitsandbytes codes plus QuantState / INT8 state | `CPU`, `CUDA`, `ROCM` |
| `GPTQ_EXLLAMA_V2` | `ExllamaV2Linear`<br>`exllamav2.py` | GPTQ packed buffers → extension matrix handle | `CUDA` |
| `AWQ_EXLLAMA_V2` | `AwqExllamaV2Linear`<br>`exllamav2_awq.py` | AWQ GEMM → ExLlama v2-compatible packed buffers | `CUDA` |
| `FP8_TORCH` | `TorchFP8Linear`<br>`fp8.py` | FP8 weight codes plus scales | `CPU`, `CUDA`, `ROCM`, `XPU`, `MPS` |
| `NVFP4_TORCH` | `NVFP4Linear`<br>`nvfp4.py` | E2M1 weight nibbles, E4M3 block-16 scales, FP32 tensor multiplier | `CPU`, `CUDA`, `ROCM` |
| `AWQ_GEMM` | `AwqGEMMLinear`<br>`gemm_awq.py` | AWQ GEMM packed qweight/qzeros/scales | `CUDA` |
| `AWQ_GEMM_TRITON` | `AwqGEMMTritonLinear`<br>`gemm_awq_triton.py` | AWQ GEMM packed qweight/qzeros/scales | `CUDA`, `ROCM` |
| `AWQ_GEMV` | `AwqGEMVLinear`<br>`gemv_awq.py` | AWQ GEMV layout | `CUDA` |
| `AWQ_GEMV_TRITON` | `AwqGEMVTritonLinear`<br>`gemv_awq.py` | Same AWQ GEMV layout; explicit-only | `CUDA`, `ROCM` |
| `AWQ_TORCH` | `AwqGEMVTorchLinear`<br>`gemv_awq.py` | Portable GEMV reader; CPU-only AUTO fallback | `CPU` |
| `AWQ_GEMV_FAST` | `AwqGEMVFastLinear`<br>`gemv_fast_awq.py` | GEMV_FAST or LLM_AWQ layout, according to class | `CUDA` |
| `AWQ_GEMV_FAST` | `LLMAwqLinear`<br>`gemv_fast_awq.py` | GEMV_FAST or LLM_AWQ layout, according to class | `CUDA` |
| `AWQ_TORCH` | `AwqGEMVFastTorchLinear`<br>`gemv_fast_awq.py` | Portable GEMV_FAST reader and AUTO fallback | `CPU`, `CUDA`, `ROCM` |
| `AWQ_TORCH` | `LLMAwqTorchLinear`<br>`gemv_fast_awq.py` | Portable LLM_AWQ reader and AUTO fallback | `CPU`, `CUDA`, `ROCM` |
| `GGUF_TORCH` | `GGUFTorchLinear`<br>`gguf.py` | Native GGUF block bytes and qtype | `CPU`, `CUDA`, `ROCM`, `XPU`, `NPU`, `MPS` |
| `GGUF_CPP_CPU` | `GGUFCppKernel`<br>`gguf_cpp.py` | Native GGUF block bytes; ggml bridge plans | `CPU` |
| `GGUF_CPP_CUDA` | `GGUFCudaKernel`<br>`gguf_cpp.py` | Native GGUF block bytes; ggml bridge plans | `CUDA` |
| `GGUF_TRITON` | `GGUFTritonKernel`<br>`gguf_triton.py` | Native GGUF block bytes and qtype | `CUDA`, `ROCM` |
| `HUMMING` | `HummingLinear`<br>`humming.py` | GPTQ / GPTQ_V2 → Humming tiles | `CUDA` |
| `HUMMING` | `AwqHummingLinear`<br>`humming.py` | Interleaved AWQ GEMM → Humming tiles | `CUDA` |
| `HUMMING` | `HummingFP8Linear`<br>`humming.py` | Weight-only FP8 with tensor, row, or block scales → Humming tiles | `CUDA` |
| `HUMMING` | `HummingMXFP4Linear`<br>`humming.py` | Plain OCP MXFP4 with E8M0 block-32 scales → Humming tiles | `CUDA` |
| `MACAQ_TORCH` | `MacaqLinear`<br>`macaq.py` | Native MACaQ MXFP4 with optional transforms | `ALL` |
| `MACAQ_TRITON` | `MacaqTritonLinear`<br>`macaq.py` | Packed MXFP4 Torch-compatible checkpoint | `CUDA`, `ROCM` (gfx1201 gate) |
| `MLX` | `MacaqMlxQuantLinear` / `NF12MlxQuantLinear`<br>`mlx.py` | Native packed checkpoint holders → MLX Metal modules | `MPS` |
| `MACHETE` | `MacheteLinear`<br>`machete.py` | GPTQ → Machete prepacked B | `CUDA` |
| `MACHETE` | `AwqMacheteLinear`<br>`machete_awq.py` | AWQ/Marlin → Machete prepacked B | `CUDA` |
| `MARLIN` | `MarlinLinear`<br>`marlin.py` | GPTQ → Marlin tiles; permuted scales and activation-order metadata | `CUDA` |
| `MARLIN` | `AwqMarlinLinear`<br>`marlin_awq.py` | AWQ/Marlin → Marlin tiles; scale/zero permutations | `CUDA` |
| `MLX` | `AWQBitBLASMlxQuantLinear`<br>`mlx.py` | Torch checkpoint holder → method-specific MLX quantized module | `MPS` |
| `MLX` | `AWQMarlinMlxQuantLinear`<br>`mlx.py` | Torch checkpoint holder → method-specific MLX quantized module | `MPS` |
| `MLX` | `AwqGemvFastMlxQuantLinear`<br>`mlx.py` | Torch checkpoint holder → method-specific MLX quantized module | `MPS` |
| `MLX` | `AwqGemvMlxQuantLinear`<br>`mlx.py` | Torch checkpoint holder → method-specific MLX quantized module | `MPS` |
| `MLX` | `AwqMlxQuantLinear`<br>`mlx.py` | Torch checkpoint holder → method-specific MLX quantized module | `MPS` |
| `MLX` | `BitsAndBytesMlxQuantLinear`<br>`mlx.py` | Torch checkpoint holder → method-specific MLX quantized module | `MPS` |
| `MLX` | `CPTCMlxQuantLinear`<br>`mlx.py` | Direct-packed and YAQA CPTC holder → `MlxCPTCLinear`. The public MLX checkpoint converter still rejects CPTC. | `MPS` |
| `MLX` | `FITQMlxQuantLinear`<br>`mlx.py` | [FITQ](FITQ) checkpoint holder → packed Metal execution in `MlxFITQLinear` | `MPS` |
| `MLX` | `GGUFMlxQuantLinear`<br>`mlx.py` | Torch checkpoint holder → method-specific MLX quantized module | `MPS` |
| `MLX` | `GPTQBitBLASMlxQuantLinear`<br>`mlx.py` | Torch checkpoint holder → method-specific MLX quantized module | `MPS` |
| `MLX` | `GPTQMarlinMlxQuantLinear`<br>`mlx.py` | Torch checkpoint holder → method-specific MLX quantized module | `MPS` |
| `MLX` | `LLVQMlxQuantLinear`<br>`mlx.py` | LLVQ Metal holder. The public MLX checkpoint converter still rejects LLVQ. | `MPS` |
| `MLX` | `LLMAwqMlxQuantLinear`<br>`mlx.py` | Torch checkpoint holder → method-specific MLX quantized module | `MPS` |
| `MLX` | `MlxQuantLinear`<br>`mlx.py` | Torch checkpoint holder → method-specific MLX quantized module | `MPS` |
| `MLX` | `NVFP4MlxQuantLinear`, `SINQMlxQuantLinear`, `TWLAMlxQuantLinear`<br>`mlx.py` | Packed checkpoint holders for Metal execution. The public MLX checkpoint converter rejects all three formats. | `MPS` |
| `MLX` | `ParoMlxQuantLinear`<br>`mlx.py` | Torch checkpoint holder → method-specific MLX quantized module | `MPS` |
| `MLX` | `QQQMlxQuantLinear`<br>`mlx.py` | Torch checkpoint holder → method-specific MLX quantized module | `MPS` |
| `MLX` | `TetraMlxQuantLinear`<br>`mlx.py` | Tetra Metal holder. The public MLX checkpoint converter still rejects Tetra. | `MPS` |
| `PARO_CUDA` | `ParoLinear`<br>`paro.py` | Packed affine weights plus rotation/scaling metadata | `CPU`, `CUDA`, `ROCM`, `XPU`, `NPU`, `MPS` |
| `PARO_TRITON` | `ParoTritonLinear`<br>`paro_triton.py` | Paro packed affine weights plus rotation metadata | `CUDA`, `ROCM` |
| `QQQ` | `QQQLinear`<br>`qqq.py` | QQQ packed B plus group/channel scales | `CUDA` |
| `QQQ_TORCH` | `QQQTorchLinear`<br>`qqq.py` | QQQ packed B plus group/channel scales | `CPU`, `CUDA`, `ROCM`, `XPU`, `NPU`, `MPS` |
| `SWORDFISH` | `AwqSwordfishLinear`<br>`swordfish.py` | GPTQ or AWQ → Swordfish prepacked B | `CUDA` |
| `SWORDFISH` | `SwordfishLinear`<br>`swordfish.py` | GPTQ or AWQ → Swordfish prepacked B | `CUDA` |
| `GPTQ_TORCH` | `TorchLinear`<br>`torch.py` | GPTQ continuous or GPTQ_P planar words | `CPU`, `CUDA`, `ROCM`, `XPU`, `NPU`, `MPS` |
| `GPTQ_TORCH` | `SinqLinear`<br>`sinq.py` | [SINQ](SINQ) affine or NF3/NF4 weights with `sinq_scale`. FP16 or BF16. The 1D uniform layout can use Torch's fused GEMV and small-batch GEMM on eligible NVIDIA Ada and ROCm targets, or the streaming decoder when eligible. | `CPU`, `CUDA`, `ROCM` |
| `TETRA_TORCH` | `TetraLinear`<br>`tetra_torch.py` | [Tetra](Tetra) packed blocks and rotation. FP16, BF16, or FP32. Input width must have an [odd factor at most 255](Tetra#configuration). Eager generation with opt-in Inductor support on CPU. | `CPU`, `CUDA`, `ROCM`, `XPU`, `NPU`, `MPS` |
| `TETRA_TRITON` | `TetraTritonLinear`<br>`tetra_triton.py` | [Tetra](Tetra#checkpoint-and-inference) fused rotation, decoder, and matrix multiplication. FP16, BF16, or FP32. Input width must have an [odd factor at most 255](Tetra#configuration). Explicit selection, eager only. | `CUDA`, `ROCM` |
| `FTQ`, `FTQ_TORCH` | `FTQModelLinear`<br>`ftq.py` | [FTQ](FTQ) v1 trellis tiles. Eager Torch execution with optional GB10 Triton kernels under `FTQ`. | `CPU`, `CUDA`, `ROCM`, `XPU` |
| `FITQ_TORCH` | `FITQLinear`<br>`fitq.py` | [FITQ](FITQ#inference-backends) trellis tiles. Decodes FP32 output-row tiles in the rotated basis and releases them during the forward. Eager only. | `CPU`, `CUDA`, `ROCM`, `XPU`, `MPS` |
| `FITQ_CPU` | `FITQCpuLinear`<br>`fitq.py` | [FITQ](FITQ#inference-backends) trellis tiles. Native `gptqmodel_fitq_cpu.dequant_rows` decodes FP32 output-row tiles for Torch matmul. Eager only. | `CPU` with Torch decoding as a fallback. |
| `FITQ_CUDA` | `FITQCudaLinear`<br>`fitq.py` | Register decode for short GEMV, FP16/BF16 fused decode and tensor-core GEMM for 9–64 rows, or a temporary decoded workspace and GEMM in the activation dtype. Eager only. [FITQ dispatch](FITQ#inference-backends) | Linux NVIDIA SM80+ or AMD RDNA4 `gfx1200`/`gfx1201`. Torch fallback. |
| `TWLA_TORCH` | `TwlaTorchLinear`<br>`twla.py` | [TWLA](TWLA#checkpoint-and-inference) ternary lanes, group scales and shifts, and rotation factors. Input width divisible by 16 with both [KOTMS factors](TWLA#configuration) at most 1,024. FP16, BF16, or FP32. Fused Triton GEMM in eager mode on NVIDIA Ada and Blackwell and AMD RDNA4 when Triton is available. Portable per-group Torch path elsewhere. | `CPU`, `CUDA`, `ROCM` |
| `GPTQ_TORCH` | `TorchQuantEmbeddings`<br>`torch.py` | GPTQ continuous or GPTQ_P planar words | `CPU`, `CUDA`, `ROCM`, `XPU`, `NPU`, `MPS` |
| `GPTQ_TORCH_ATEN` | `TorchAtenLinear`<br>`torch_aten_kernel.py` | GPTQ → CPU ATen int4pack + affine scale/zero offsets | `CPU` |
| `AWQ_TORCH_ATEN` | `TorchAtenAwqLinear`<br>`torch_aten_kernel_awq.py` | AWQ → CPU ATen int4pack + affine scale/zero offsets | `CPU` |
| `AWQ_TORCH` | `AwqTorchLinear`<br>`torch_awq.py` | AWQ GEMM words | `CPU`, `CUDA`, `ROCM`, `XPU`, `NPU`, `MPS` |
| `GPTQ_TORCH_CPU_AVX512` | `TorchCpuAvx512Linear`<br>`torch_cpu_avx512.py` | GPTQ INT4 → native CPU packed layout | `CPU` |
| `AWQ_TORCH_CPU_AVX512` | `TorchCpuAvx512AwqLinear`<br>`torch_cpu_avx512_awq.py` | AWQ INT4 → native CPU packed layout | `CPU` |
| `GPTQ_TORCH_FUSED` | `TorchFusedLinear`<br>`torch_fused.py` | Checkpoint GPTQ → Torch fused INT4 ABI | `CPU`, `XPU` |
| `AWQ_TORCH_FUSED` | `TorchFusedAwqLinear`<br>`torch_fused_awq.py` | AWQ → Torch fused INT4 ABI | `CPU`, `XPU` |
| `GPTQ_TORCH_INT8` | `TorchInt8Linear`<br>`torch_int8.py` | Native 8-bit GPTQ → centered INT8 operands preserving each GPTQ group's scales/offsets | `CPU` |
| `AWQ_TORCH_INT8` | `TorchInt8AwqLinear`<br>`torch_int8_awq.py` | Retired; no executable runtime layout | `CPU` |
| `GPTQ_TRITON` | `TritonV2Linear`<br>`tritonv2.py` | GPTQ packed qweight/qzeros/scales/g_idx | `CUDA` |
| `VPTQ_CUDA` | `VPTQCudaLinear`<br>`vptq_cuda.py` | Packed vector indices and codebooks | `CUDA` |
| `VPTQ_TORCH` | `VPTQLinear`<br>`vptq_torch.py` | Packed vector indices, codebooks and optional residual/outlier state | `CPU`, `CUDA`, `ROCM`, `XPU`, `NPU`, `MPS` |
| `NF12` | `NF12Linear`<br>`nf12.py` | `nf12_packed`, `nf12_escapes`, `nf12_exp_base`, optional bias; method/format string `nf12` | `CPU`, `CUDA`, `ROCM`, `XPU`, `NPU`, `MPS`; native BF16 CUDA / RDNA4 HIP paths, otherwise Torch codec + matmul |
| `CPTC` | `CPTCLinear`<br>`cptc.py` | `cptc_packed`, `cptc_table`, `cptc_coeffs`, optional scale metadata, bias and YAQA signs | `CPU`, `CUDA`, `ROCM`. Fused FP16/BF16 for eligible codebooks and 1–16 rows on SM80+ or `gfx1200`/`gfx1201`, plus a 17-row BF16 case on Ada (SM89). Inputs outside the fused routes use tiled decode and FP32 matmul. [CPTC dispatch and 17-row requirements](CPTC#backend-selection) |
| `GPTQ_W4AFP8` | `W4AFP8Linear`<br>`w4a_floatx.py` | Saved GPTQ INT4 plus runtime E4M3 operand | `CUDA` |
| `GPTQ_W4A_NVFP4` | `W4ANVFP4Linear`<br>`w4a_nvfp4.py` | Saved GPTQ INT4 plus runtime FP4/FP8 operands | `CUDA` |

#### Method-specific classes outside the generic qlinear registry

| Backend | Class / source | Packed state | Execution boundary |
| --- | --- | --- | --- |
| `EXL3_EXLLAMA_V3` | `ExllamaV3Linear`, `gptqmodel/nn_modules/exllamav3.py` | `trellis`, `suh`, `svh`, `su`, `sv`, optional `bias` and a codebook marker (`mcg`, `mul1`, `q4nx`, or `r4nx`) | Native `LinearEXL3` wrapper on NVIDIA CUDA or eligible ROCm `gfx1200`/`gfx1201`. R4NX reconstructs weights for HGEMM. On ROCm, AUTO selects it only when all selected devices qualify and the extension passes the availability probe. Sign vectors `suh`/`svh` stay FP16 across model-wide casts. |
| `EXL3_TORCH` | `ExllamaV3TorchLinear`, `gptqmodel/nn_modules/exllamav3_torch.py` | EXL3 trellis/codebook and transform metadata | Torch decoding/matmul implementation, including chunked execution paths. |
| Native FP4 weight helper, no separate `BACKEND` member | `TorchFP4Linear`, `qlinear/fp4.py` | Packed NVFP4 weight, weight scale, block size, original dtype | CPU/NVIDIA CUDA declaration only; TorchAO `NVFP4Tensor` on supported native paths, CPU decodes current weights for `F.linear`. No validated ROCm route. Not the same as GPTQ W4A NVFP4. |

### Exact declared quantization contracts

This table transcribes class declarations, resolving inherited constants where applicable. Format names are `FORMAT` members; numbers after them are priorities. It deliberately separates bit/group/training declarations from the architecture and operator checks in subsequent sections. For example, a GGUF logical bit width does not identify the complete GGML block qtype, and a class declaring training support may use a different forward path in training mode.

| Class | Format: AUTO priority | Bits | Group sizes | desc_act | sym | Training |
| --- | --- | --- | --- | --- | --- | --- |
| `AllSparkLinear` | `GPTQ`: 0, `GPTQ_V2`: 0 | `8` | `-1`, `32`, `64`, `128` | `False` | `True` | `False` |
| `AllSparkAwqLinear` | `GEMM`: 0 | `8` | `-1`, `32`, `64`, `128` | `True`, `False` | `True`, `False` | `False` |
| `BitblasLinear` | `BITBLAS`: 30, `GPTQ`: 30, `GPTQ_V2`: 30 | `2`, `4`, `8` | `-1`, `32`, `64`, `128` | `False` | `False`, `True` | `False` |
| `AWQBitBlasKernel` | `GEMM`: 0, `BITBLAS`: 30 | `4` | `-1`, `32`, `64`, `128` | `False`, `True` | `False`, `True` | `False` |
| `BitsAndBytesLinear` | `BITSANDBYTES`: 40 | `4`, `8` | — | — | — | `False` |
| `ExllamaV2Linear` | `GPTQ`: 80, `GPTQ_V2`: 80 | `4` | `-1`, `32`, `64`, `128` | `True`, `False` | `True`, `False` | `False` |
| `AwqExllamaV2Linear` | `GEMM`: 80 | `4` | `-1`, `32`, `64`, `128` | `True`, `False` | `True`, `False` | `False` |
| `TorchFP8Linear` | `FP8`: 15 | `8` | — | — | — | `True` |
| `NF12Linear` | `NF12`: 100 | `12` | — | — | — | `False` |
| `CPTCLinear` | `CPTC`: 100 | `1`–`6` | `-1` | `False` | `True` | `False` |
| `FTQModelLinear` | `FTQ`: 100 | 1–8 by 0.125 | `-1` (config) | `False` (config) | `True` (config) | `False` |
| `FITQLinear`, `FITQCpuLinear`, `FITQCudaLinear` | `FITQ`: 100, 105, 110 respectively | `2`, `2.5`, `3`, `3.5`, `4`, `5`, `6` | `-1` (config) | `False` (config) | `True` (config) | `False` |
| `MacaqLinear` / `MacaqTritonLinear` | `MXFP4_MACAQ`, `MXFP4`: 100 | `4` | — | — | — | `False` |
| `MacaqMlxQuantLinear` | `MXFP4_MACAQ`, `MXFP4`: 0 | `4` | — | — | — | `False` |
| `NF12MlxQuantLinear` | `NF12`: 0 | `12` | — | — | — | `False` |
| `AwqGEMMLinear` | `GEMM`: 60 | `4` | `-1`, `32`, `64`, `128` | `True`, `False` | `True`, `False` | `True` |
| `AwqGEMMTritonLinear` | `GEMM`: 50 (FP16), 0 (BF16) | `4` | `-1`, `32`, `64`, `128` | `True`, `False` | `True`, `False` | `True` |
| `AwqGEMVLinear` | `GEMV`: 40 | `4` | `-1`, `64`, `128` | `True`, `False` | `True`, `False` | `False` |
| `AwqGEMVTritonLinear` | `GEMV`: 0 | `4` | `-1`, `64`, `128` | `True`, `False` | `True`, `False` | `True` |
| `AwqGEMVTorchLinear` | `GEMV`: 0 (CPU fallback) | `4` | `-1`, `64`, `128` | `True`, `False` | `True`, `False` | `False` |
| `AwqGEMVFastLinear` | `GEMV_FAST`: 30 | `4` | `128` | `True`, `False` | `True`, `False` | `False` |
| `LLMAwqLinear` | `LLM_AWQ`: 100 | `4` | `128` | `True`, `False` | `True`, `False` | `False` |
| `AwqGEMVFastTorchLinear` | `GEMV_FAST`: 0 (portable fallback) | `4` | `128` | `True`, `False` | `True`, `False` | `False` |
| `LLMAwqTorchLinear` | `LLM_AWQ`: 0 (portable fallback) | `4` | `128` | `True`, `False` | `True`, `False` | `False` |
| `GGUFTorchLinear` | `GGUF`: 15 | `1`, `2`, `3`, `4`, `5`, `6`, `8` | — | — | — | `True` |
| `GGUFCppKernel` | `GGUF`: 25 | `1`, `2`, `3`, `4`, `5`, `6`, `8` | — | — | — | `False` |
| `GGUFCudaKernel` | `GGUF`: 35 | `1`, `2`, `3`, `4`, `5`, `6`, `8` | — | — | — | `False` |
| `GGUFTritonKernel` | `GGUF`: 45 | `1`, `4`, `5`, `6` | — | — | — | `False` |
| `MacheteLinear` | `GPTQ`: 100 | `4`, `8` | `-1`, `64`, `128` | `True`, `False` | `True`, `False` | `False` |
| `AwqMacheteLinear` | `GEMM`: 100, `MARLIN`: 100 | `4`, `8` | `-1`, `64`, `128` | `False` | `True`, `False` | `False` |
| `MarlinLinear` | `GPTQ`: 90, `GPTQ_V2`: 90, `MARLIN`: 90 | `4`, `8` | `-1`, `32`, `64`, `128` | `True`, `False` | `True`, `False` (asymmetric only without effective activation order) | `False` |
| `AwqMarlinLinear` | `GEMM`: 90, `MARLIN`: 90 | `4`, `8` | `-1`, `32`, `64`, `128` | `True`, `False` | `True`, `False` | `False` |
| `AWQBitBLASMlxQuantLinear` | `BITBLAS`: 0 | `2`, `3`, `4`, `5`, `6`, `7`, `8` | `-1`, `32`, `64`, `128` | `True`, `False` | `True`, `False` | `False` |
| `AWQMarlinMlxQuantLinear` | `MARLIN`: 0 | `4`, `8` | `-1`, `32`, `64`, `128` | `True`, `False` | `True`, `False` | `False` |
| `AwqGemvFastMlxQuantLinear` | `GEMV_FAST`: 0 | `4` | `-1`, `16`, `32`, `64`, `128` | `True`, `False` | `True`, `False` | `False` |
| `AwqGemvMlxQuantLinear` | `GEMV`: 0 | `4` | `-1`, `64`, `128` | `True`, `False` | `True`, `False` | `False` |
| `AwqMlxQuantLinear` | `GEMM`: 0 | `2`, `3`, `4`, `5`, `6`, `7`, `8` | `-1`, `16`, `32`, `64`, `128` | `False` | `True`, `False` | `False` |
| `BitsAndBytesMlxQuantLinear` | `BITSANDBYTES`: 0 | `4`, `8` | — | — | — | `False` |
| `GGUFMlxQuantLinear` | `GGUF`: 0 | `1`, `2`, `4`, `5`, `6`, `8` | — | — | — | `False` |
| `GPTQBitBLASMlxQuantLinear` | `BITBLAS`: 0 | `2`, `4`, `8` | `-1`, `32`, `64`, `128` | `False` | `True`, `False` | `False` |
| `GPTQMarlinMlxQuantLinear` | `MARLIN`: 0 | `4`, `8` | `-1`, `32`, `64`, `128` | `False` | `True` | `False` |
| `LLMAwqMlxQuantLinear` | `LLM_AWQ`: 0 | `4` | `-1`, `16`, `32`, `64`, `128` | `True`, `False` | `True`, `False` | `False` |
| `MlxQuantLinear` | `GPTQ`: 0, `GPTQ_V2`: 0, `GPTQ_P`: 0 | `2`, `3`, `4`, `5`, `6`, `7`, `8` | `-1`, `16`, `32`, `64`, `128`, `256`, `512`, `1024` | `False` | `True`, `False` | `False` |
| `ParoMlxQuantLinear` | `PARO`: 0 | `4` | `-1`, `16`, `32`, `64`, `128` | `True`, `False` | `True` | `False` |
| `QQQMlxQuantLinear` | `QQQ`: 0 | `4` | `-1`, `128` | `True`, `False` | `True` | `False` |
| `ParoLinear` | `PARO`: 55 (0 on ROCm) | `4` | `-1`, `16`, `32`, `64`, `128` | `True`, `False` | `True` | `True` |
| `ParoTritonLinear` | `PARO`: 10 on ROCm, 0 on CUDA | `4` | `-1`, `16`, `32`, `64`, `128` | `True`, `False` | `True` | `True` |
| `QQQLinear` | `QQQ`: 100 | `4` | `-1`, `128` | `False` | `True` | `False` |
| `QQQTorchLinear` | `QQQ`: 90 | `4` | `-1`, `128` | `False` | `True` | `False` |
| `AwqSwordfishLinear` | `GEMM`: 101 | `4` | `-1`, `32`, `64`, `128` | `False` | `True`, `False` | `False` |
| `SwordfishLinear` | `GPTQ`: 101 | `4`, `8` | `-1`, `32`, `64`, `128` | `True`, `False` | `True`, `False` | `False` |
| `TorchLinear` | `GPTQ`: 20, `GPTQ_V2`: 20, `GPTQ_P`: 20 | `2`, `3`, `4`, `5`, `6`, `7`, `8` | `-1`, `16`, `32`, `64`, `128`, `256`, `512`, `1024` | `True`, `False` | `True`, `False` | `True` |
| `TorchQuantEmbeddings` | `GPTQ`: 20, `GPTQ_V2`: 20, `GPTQ_P`: 20 | `2`, `3`, `4`, `5`, `6`, `7`, `8` | `-1`, `16`, `32`, `64`, `128`, `256`, `512`, `1024` | `True`, `False` | `True`, `False` | `False` |
| `TorchAtenLinear` | `GPTQ`: 110, `GPTQ_V2`: 110 | `4` | `32`, `64`, `128`, `256` | `True`, `False` | `True`, `False` | `True` |
| `TorchAtenAwqLinear` | `GEMM`: 110 | `4` | `32`, `64`, `128`, `256` | `True`, `False` | `True`, `False` | `True` |
| `AwqTorchLinear` | `GEMM`: 10 | `2`, `3`, `4`, `5`, `6`, `7`, `8` | `-1`, `16`, `32`, `64`, `128` | `True`, `False` | `True`, `False` | `True` |
| `TorchCpuAvx512Linear` | `GPTQ`: 120, `GPTQ_V2`: 120 | `4` | `16`, `32`, `64`, `128`, `256`, `512` | `True`, `False` | `True`, `False` | `True` |
| `TorchCpuAvx512AwqLinear` | `GEMM`: 120 | `4` | `16`, `32`, `64`, `128`, `256`, `512` | `True`, `False` | `True`, `False` | `True` |
| `TorchFusedLinear` | `GPTQ`: 50, `GPTQ_V2`: 50 | `4` | `-1`, `16`, `32`, `64`, `128` | `True`, `False` | `True`, `False` | `True` |
| `TorchFusedAwqLinear` | `GEMM`: 20 | `4` | `-1`, `16`, `32`, `64`, `128` | `True`, `False` | `True`, `False` | `True` |
| `TorchInt8Linear` | `GPTQ`: 0, `GPTQ_V2`: 0 | `8` | `-1`, `16`, `32`, `64`, `128` | `True`, `False` | `True`, `False` | `False` |
| `TorchInt8AwqLinear` | `GEMM`: 0 | `4` | `-1`, `16`, `32`, `64`, `128` | `True`, `False` | `True`, `False` | `False` |
| `TritonV2Linear` | `GPTQ`: 40, `GPTQ_V2`: 40 | `2`, `4`, `8` | `-1`, `16`, `32`, `64`, `128`, `256`, `512`, `1024` | `True`, `False` | `True`, `False` | `True` |
| `VPTQCudaLinear` | `VPTQ`: 110 | `1`, `2`, `3`, `4`, `5`, `6`, `7`, `8` | — | — | — | `False` |
| `VPTQLinear` | `VPTQ`: 100 | `1`, `2`, `3`, `4`, `5`, `6`, `7`, `8` | — | — | — | `False` |
| `W4AFP8Linear` | `GPTQ`: 0, `GPTQ_V2`: 0 | `4` | `128` | `False` | `True` | `False` |
| `W4ANVFP4Linear` | `GPTQ`: 0, `GPTQ_V2`: 0 | `4` | `128` | `False` | `True` | `False` |

The base implementation also validates platform, activation dtype, packing dtype, adapters, automatic padding, and input/output divisibility. AUTO passes the adapter into candidate validation; the explicit-backend selector branch currently does not, so explicit selection alone is not proof of adapter compatibility. Sharded-loading support uses `SUPPORTS_SHARDED_LOAD` when present, otherwise `SUPPORTS_SHARDS`. Swordfish explicitly disables sharded loading. Inspect these additional fields when adding a format or diagnosing a shape that passes the bit/group columns but fails selection.

#### Trainable kernels and device declarations

The [training support contract](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/trainable-kernels.md) lists the classes that declare `SUPPORTS_TRAINING=True`. The devices below are `SUPPORTS_DEVICES` declarations, not proof of every dtype, shape, operator, or adapter combination. CUDA here means NVIDIA, not ROCm.

| Method | Trainable classes | Declared devices |
| --- | --- | --- |
| GPTQ | `TorchLinear` | CPU, CUDA, ROCm, XPU, NPU, MPS |
| GPTQ | `TritonV2Linear` | CUDA |
| GPTQ | `TorchFusedLinear` | CPU, XPU |
| GPTQ | `TorchAtenLinear`, `TorchCpuAvx512Linear` | CPU |
| AWQ | `AwqTorchLinear` | CPU, CUDA, ROCm, XPU, NPU, MPS |
| AWQ | `AwqGEMMLinear` | CUDA |
| AWQ | `AwqGEMMTritonLinear`, `AwqGEMVTritonLinear` | CUDA, ROCm |
| AWQ | `TorchFusedAwqLinear` | CPU, XPU |
| AWQ | `TorchAtenAwqLinear`, `TorchCpuAvx512AwqLinear` | CPU |
| FP8 | `TorchFP8Linear` | CPU, CUDA, ROCm, XPU, MPS |
| GGUF | `GGUFTorchLinear` | CPU, CUDA, ROCm, XPU, NPU, MPS |
| Paro | `ParoLinear` | CPU, CUDA, ROCm, XPU, NPU, MPS |
| Paro | `ParoTritonLinear` | CUDA, ROCm |

The native CUDA and portable CPU AWQ GEMV readers are inference-only, unlike Triton GEMV. An eval-mode gradient through a fallback does not make a kernel trainable. Use [backend selection](Inference-Backends) to choose a compatible training path.

#### Operand dtypes, dimension declarations, and sharding

AllSpark supports per-channel weights (`group_size=-1`) on CUDA and ROCm. Both platforms also support groups of 32, 64 or 128 inputs when the group size divides K exactly. Both GPTQ and AWQ classes declare FP16/BF16 activations, int32 packing, K and N divisible by 16, no automatic padding, no sharding, and no adapters. GPTQ declares Linux/Windows; AWQ declares Linux. Both have priority zero (explicit selection only); `AllSparkLinear.SUPPORTS_RAW_PACKING=False` distinguishes loading/repacking from raw quantization. CUDA requires capability 8.0–12.0 inclusive; ROCm uses a separate HIP extension restricted to gfx1200/gfx1201. Its packed layout pads N to 128, unlike CUDA's N32K16 order, so the runtime layouts are not interchangeable. Select `BACKEND.ALLSPARK`; method/format choose the class. See [Inference Backends](Inference-Backends) for the full contract.

AllSpark's CUDA JIT linker resolves cuBLAS to an absolute toolkit/wheel library path, accepting a versioned file such as `libcublas.so.13` when no development symlink exists. If resolution fails it retains `-lcublas`. This fixes linking on CUDA-wheel hosts without adding a compiler or changing the hardware/layout contract.

For large prefills without bias, CUDA AllSpark can dequantize grouped N32K16 weights into a temporary `2 × K × N` byte workspace and run cuBLAS. The input row count M must exceed the CUDA threshold (16,384 on SM 8.9 by default, 1,024 elsewhere). When `group_size` differs from both `-1` and K, M must also be at least 2,048. Calls with bias use the fused MMA kernel. [CUDA dispatch and workspace sizing](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_ext/allspark/allspark_qgemm_w8a16.cu)

The derived AllSpark kernel bias stays out of `state_dict()`, including when the source bias is an `nn.Parameter`.

CUDA W8A16 AllSpark can recover a finite result when an FP16 reconstructed coefficient overflows. [AllSpark coefficient range](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/allspark-checkpoint-layout.md#cuda-fp16-reconstructed-coefficients)

The following are **declarations**, including inherited values. A dash means no concrete declaration was found for that field, not unrestricted support. Automatic padding and specialized post-initialization can impose further constraints or adapt the checkpoint dimensions. Private Torch operations can have a narrower actual compute dtype than the supported interface, as documented in the family sections. A declared sharding flag does not override method-specific loader restrictions.

| Class | Activation dtypes | Pack word dtypes | Input divisibility | Output divisibility | Auto padding | Sharded load |
| --- | --- | --- | --- | --- | --- | --- |
| `AllSparkLinear` | `float16`, `bfloat16` | `int32` | `16` | `16` | `False` | `False` |
| `AllSparkAwqLinear` | `float16`, `bfloat16` | `int32` | `16` | `16` | `False` | `False` |
| `BitblasLinear` | `float16`, `bfloat16` | `int32` | `16` | `16` | `False` | `True` |
| `AWQBitBlasKernel` | `float16`, `bfloat16` | `int32` | `16` | `16` | `False` | `True` |
| `BitsAndBytesLinear` | `float16`, `bfloat16`, `float32` | `int8`, `int16`, `int32`, `int64` | `1` | `1` | `False` | `True` |
| `ExllamaV2Linear` | `float16`, `bfloat16`, `float32` | `int32` | `32` | `32` | `False` | `True` |
| `AwqExllamaV2Linear` | `float16`, `bfloat16`, `float32` | `int32` | `32` | `32` | `False` | `True` |
| `TorchFP8Linear` | `float16`, `bfloat16`, `float32` | `int8`, `int16`, `int32`, `int64` | `1` | `1` | `False` | `True` |
| `NF12Linear` | `float16`, `bfloat16`, `float32` | `int8`, `int16`, `int32`, `int64` | `64` | `16` | `False` | `True` |
| `CPTCLinear` | `float16`, `bfloat16`, `float32` | `int8`, `int16`, `int32`, `int64` | `1` | `1` | `False` | `True` |
| `FTQModelLinear` | `float16`, `bfloat16`, `float32` | `int32` | `1` | `1` | `False` | `True` |
| `FITQLinear`, `FITQCpuLinear`, `FITQCudaLinear` | `float16`, `bfloat16`, `float32` | `int32` | `16` | `16` | `False` | `True` |
| `AwqGEMMLinear` | `float16`, `bfloat16` | `int32` | `1` | `64` | `False` | `True` |
| `AwqGEMMTritonLinear` | `float16`, `bfloat16` | `int32` | `32` | `8` | `False` | `True` |
| `AwqGEMVLinear` | `float16` | `int32` | `1` | `64` | `False` | `True` |
| `AwqGEMVTritonLinear` | `float16` | `int32` | `1` | `8` | `False` | `True` |
| `AwqGEMVTorchLinear` | `float16` | `int32` | `1` | `64` | `False` | `True` |
| `AwqGEMVFastLinear` | `float16` | `int16` | `64` | `128` | `False` | `True` |
| `LLMAwqLinear` | `float16` | `int16` | `64` | `128` | `False` | `True` |
| `GGUFTorchLinear` | `float16`, `bfloat16`, `float32` | `int8`, `int16`, `int32` | `1` | `1` | `True` | `True` |
| `GGUFCppKernel` | `float16`, `bfloat16`, `float32` | `int8`, `int16`, `int32` | `1` | `1` | `True` | `True` |
| `GGUFCudaKernel` | `float16`, `bfloat16`, `float32` | `int8`, `int16`, `int32` | `1` | `1` | `True` | `True` |
| `GGUFTritonKernel` | `float16`, `bfloat16`, `float32` | `int8`, `int16`, `int32` | `1` | `1` | `True` | `True` |
| `MacheteLinear` | `float16`, `bfloat16` | `int32` | `64` | `128` | `False` | `True` |
| `AwqMacheteLinear` | `float16`, `bfloat16` | `int32` | `64` | `128` | `False` | `True` |
| `MarlinLinear` | `float16`, `bfloat16` | `int32` | `1` | `1` | `False` | `True` |
| `AwqMarlinLinear` | `float16`, `bfloat16` | `int32` | `1` | `1` | `False` | `True` |
| `AWQBitBLASMlxQuantLinear` | `float16` | `int32` | `16` | `16` | `False` | `True` |
| `AWQMarlinMlxQuantLinear` | `float16` | `int32` | `8` | `8` | `False` | `True` |
| `AwqGemvFastMlxQuantLinear` | `float16` | `int16` | `64` | `8` | `False` | `True` |
| `AwqGemvMlxQuantLinear` | `float16` | `int32` | `32` | `64` | `False` | `True` |
| `AwqMlxQuantLinear` | `float16` | `int32` | `8` | `8` | `False` | `True` |
| `BitsAndBytesMlxQuantLinear` | `float16` | `int8`, `int16`, `int32`, `int64` | `1` | `1` | `False` | `True` |
| `GGUFMlxQuantLinear` | `float16` | `int8`, `int16`, `int32` | `32` | `8` | `False` | `True` |
| `GPTQBitBLASMlxQuantLinear` | `float16` | `int32` | `32` | `32` | `False` | `True` |
| `GPTQMarlinMlxQuantLinear` | `float16` | `int32` | `32` | `32` | `False` | `True` |
| `LLMAwqMlxQuantLinear` | `float16` | `int16` | `64` | `8` | `False` | `True` |
| `MlxQuantLinear` | `float16` | `int32` | `32` | `32` | `False` | `True` |
| `ParoMlxQuantLinear` | `float16` | `int32` | `32` | `8` | `False` | `True` |
| `QQQMlxQuantLinear` | `float16` | `int32` | `64` | `64` | `False` | `True` |
| `ParoLinear` | `float16`, `bfloat16` | `int32` | `1` | `1` | `False` | `True` |
| `ParoTritonLinear` | `float16`, `bfloat16` | `int32` | `1` | `1` | `False` | `True` |
| `QQQLinear` | `float16`, `bfloat16` | `int32` | `64` | `64` | `False` | `True` |
| `QQQTorchLinear` | `float16`, `bfloat16`, `float32` | `int32` | `64` | `64` | `False` | `True` |
| `AwqSwordfishLinear` | `float16`, `bfloat16` | `int32` | `64` | `64` | `False` | `False` |
| `SwordfishLinear` | `float16`, `bfloat16` | `int32` | `64` | `64` | `False` | `False` |
| `TorchLinear` | `float16`, `bfloat16` | `int8`, `int16`, `int32` | `1` | `1` | `True` | `True` |
| `TorchQuantEmbeddings` | `float16`, `bfloat16` | `int8`, `int16`, `int32` | `1` | `1` | `True` | `True` |
| `TorchAtenLinear` | `float16`, `bfloat16` | `int32` | `1` | `16` | `True` | `True` |
| `TorchAtenAwqLinear` | `float16`, `bfloat16` | `int32` | `1` | `16` | `True` | `True` |
| `AwqTorchLinear` | `float16`, `bfloat16` | `int32` | `1` | `8` | `False` | `True` |
| `TorchCpuAvx512Linear` | `bfloat16` | `int32` | `2` | `32` | `False` | `True` |
| `TorchCpuAvx512AwqLinear` | `bfloat16` | `int32` | `2` | `32` | `False` | `True` |
| `TorchFusedLinear` | `float32`, `float16`, `bfloat16` | `int32` | `1` | `8` | `True` | `True` |
| `TorchFusedAwqLinear` | `float32`, `float16`, `bfloat16` | `int32` | `1` | `8` | `True` | `True` |
| `TorchInt8Linear` | `float16`, `bfloat16`, `float32` | `int32` | `1` | `1` | `True` | `True` |
| `TorchInt8AwqLinear` | `float16`, `bfloat16`, `float32` | `int32` | `1` | `1` | `False` | `True` |
| `TritonV2Linear` | `float16`, `bfloat16` | `int32`, `int16`, `int8` | `32` | `32` | `True` | `True` |
| `VPTQCudaLinear` | `float16`, `bfloat16`, `float32` | `int32` | `1` | `1` | `True` | `True` |
| `VPTQLinear` | `float16`, `bfloat16`, `float32` | `int32` | `1` | `1` | `True` | `True` |
| `W4AFP8Linear` | `float16`, `bfloat16` | `int32` | `128` | `32` | `False` | `True` |
| `W4ANVFP4Linear` | `float16`, `bfloat16` | `int32` | `128` | `32` | `False` | `True` |

### Marlin and caller-owned scratch

`qlinear/marlin.py` and `marlin_awq.py` adapt GPTQ/AWQ tensors to Marlin's tile layout. `utils/marlin.py` owns extension access, device checks, padding helpers, repacking, scale/zero permutations, workspace allocation, and GEMM wrappers. Both Marlin classes require NVIDIA CUDA compute capability **8.0 or newer**. Input/output packing divisibility and activation-order alignment are validated even when broader declarations permit padding.

Marlin JIT renders CUDA sources with `tokenicer.chat_template` and writes them under `marlin/generated/<fingerprint>` in the GPT-QModel cache. The fingerprint includes the generator source and Tokenicer's renderer fingerprint. The cache root uses `$GPTQMODEL_CACHE_DIR`, then `$XDG_CACHE_HOME/gptqmodel`, then `~/.cache/gptqmodel`. New source generation and JIT builds need write access to the respective cache directories. Complete generated sources and compatible compiled binaries can be reused from a read-only cache. The generator also accepts `--output-dir` for manual runs. [JIT source cache](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/marlin.py) · [Generator](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_ext/marlin/generate_kernels.py)

Processes share an exclusive lock at `locks/marlin-generated.lock` under the GPT-QModel cache root when generated sources need writing. The lock uses Python's standard library and waits up to 600 seconds to acquire it. [File lock implementation](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/_file_lock.py)

Compiled JIT builds use the same cache root under `torch_extensions/` by default. `GPTQMODEL_TORCH_EXTENSIONS_DIR` overrides the parent directory for those builds. `GPTQMODEL_MARLIN_FP16_BUILD_ROOT` and `GPTQMODEL_MARLIN_BF16_BUILD_ROOT` override the individual Marlin build directories. [Build-root resolution](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/cpp.py)

GPTQ Marlin uses `KernelConfig.marlin_fp32` with default `True`. Disabling it changes reduction precision; this is not a lossless memory-only toggle. The low-level helper defaults and the module's configured value must not be confused: the module forwards its own reduction choice to the GEMM wrapper.

Native CUDA GPTQ Marlin supports asymmetric (`sym=False`) 4- and 8-bit weights for group sizes `-1`, `32`, `64`, and `128`, subject to normal validation and **without effective activation order**. A single group makes `desc_act=True` a no-op. With effective activation order on asymmetrically quantized weights, `AUTO` tries the next compatible backend and explicit `MARLIN` rejects the combination. For asymmetric checkpoints with `desc_act=True`, the Hugging Face selector can establish that activation order is a no-op from `group_size=-1` or from caller-supplied dimensions with `group_size == in_features`. An asymmetric checkpoint with noncanonical `g_idx` also fails Marlin repacking even if `desc_act=False`. See [Hugging Face selection](HuggingFace-Integration#selection-and-feasibility) and [kernel validation](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/marlin.py).

`gptqmodel.utils.marlin.marlin_device_profile(device=None, dtype=torch.float16)` returns the cached exact-device profile used by launch selection: integer fields `sms`, `max_shared_mem`, `capability_major`, `capability_minor`, `l2_cache_size`, `max_threads_per_sm`, and `has_tensor_memory`. Both FP16 and BF16 extension libraries expose it. An omitted/index-less CUDA device means the current device; explicit ordinal zero remains zero, and raw integer/string ordinals are checked before Torch can narrow/wrap them. CPU, ROCm and out-of-range devices fail rather than reporting another GPU's profile. Tensor-memory support and narrow split-K architecture decisions come from this profile, not a blanket Blackwell assumption.

Negative integer ordinals and strings such as `"cuda:-1"` raise Marlin's explicit out-of-range `ValueError` before `torch.device()` parsing. See the [device-profile validation flow](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/marlin-device-profile-validation.md).

Marlin `post_init` needs CUDA-resident tensors to repack weights into its runtime layout. The native loader checks CPU and disk offload targets from `placement=` during kernel selection. GPTQ Triton and AWQ GEMM Triton declare `SUPPORTS_CPU_OFFLOAD=True` to indicate that they can initialize an offloaded layer. The Hugging Face selector has a separate compatibility check for CPU or disk entries in a caller-supplied map under AUTO. Use `GPTQModel.load(..., placement=...)` to request offloaded inference. See [Hugging Face integration](HuggingFace-Integration#native-gptqmodel-load-bridge).

Both `MarlinLinear` and `AwqMarlinLinear` keep non-quantized bias in its checkpoint dtype and order: `MODEL_DTYPE_BUFFERS=()` exempts it from model-dtype narrowing. `post_init` records padding without rewriting that buffer. The native launch accepts checkpoint-order bias in FP32 or the activation dtype. CUDA widens activation-dtype bias to FP32 while loading each tile. The wrapper widens other bias dtypes before launch. The CUDA bias stage applies the tile permutation and supplies zeros for padded positions before adding bias to the FP32 accumulator and casting the output. Repeated FP16/BF16 calls leave the stored bias unchanged, preserving finite cancellation when an FP32 bias such as `-65536` would overflow FP16. Fused Marlin sources contribute individually padded bias slices before concatenation, so later launches do not double-pad. This bias contract does not make repacked runtime weights portable checkpoints; existing export restrictions still apply. [Native bias stage](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_ext/marlin/marlin_template.h)

If the stored GPTQ or AWQ scales cannot convert exactly to Marlin's configured activation dtype, the layer retains its checkpoint packing and reconstructs the weights in FP32 for each forward. The temporary weights are released after the wide matmul and bias epilogue. This route is ineligible for Marlin projection fusion. [Marlin scale and bias precision](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/marlin-bias-epilogue.md)

Marlin's launch memory accounting now includes the full FP32 bias stage and act-order index bytes. The bias stage sits after the shared B/reduction region, so split-K reduction cannot overwrite it before the epilogue. This fixes incorrect shared-memory sizing and biased reductions without adding a kernel option or changing the packed format.

GPTQ and AWQ Marlin forwards use a separate zeroed split-K lock workspace for each CUDA stream that executes the layer. Each stream reuses its own counters after the kernel resets them; overlapping streams no longer borrow one shared lock array, which could cause hangs or incorrect reductions. The registered `workspace` remains available for checkpoint/fusion bookkeeping. This automatic lock isolation is separate from the optional scratch context below and does not establish general concurrent-forward support for every mutable layer state. [Workspace selection source](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/marlin.py).

When a GPTQ or AWQ quantization group spans multiple Marlin pipeline stages (for example, `group_size=128` with a K tile of 64), the first stage loads its scales and any zero points from shared memory. Later stages reuse those values from registers. Earlier kernels could read a refilled slot during GPU time-slicing and silently return incorrect output blocks. The fix is in the FP16 and BF16 runtime kernels and works with existing checkpoints. See the [Marlin kernel](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_ext/marlin/marlin_template.h).

The low-level `gptq_marlin_gemm` also accepts packed MXFP8 (E4M3) and MXFP4 (E2M1) weight operands with `torch.float8_e8m0fnu` scales per 32 input values. Both paths require BF16 activations and read the scale bytes in pairs of adjacent groups. For MXFP8, `gptqmodel.utils.marlin.mxfp8_marlin_prepare(weight, scales)` converts a `torch.float8_e4m3fn` weight of shape `(N, K)` and an E8M0 scale tensor of shape `(N, K // 32)` into the packed GEMM operands. The interleave requires an even number of groups along K. These are low-level CUDA kernel entry points. The `BACKEND.MARLIN` loader selects kernels for GPTQ and AWQ checkpoints. See the [packing helper](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/marlin.py) and [CUDA dispatch](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_ext/marlin/gptq_marlin.cu).

For automatic tile selection, Marlin can use a narrower tile (K=128, N=64, 128 threads) to increase output parallelism. The switch requires at most one output tile per four SMs under the original schedule and a valid compiled kernel for the narrower tile. On GPUs with at most 128 SMs, the narrow tile must also split K across at least two blocks per output tile, or at least four for a 16-row tile with K greater than 4,096. Otherwise the wider tile stays in use. The full-SM sm_80 and Ada narrow FP32 AWQ schedules retain their tuned selection. See [Marlin thread-tile selection](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/marlin-tile-schedule.md).

Marlin uses a separate hybrid schedule for launches with 64-row tiles when the full GEMM has at least **512 flattened activation rows**. When enough output tiles are available, each block processes whole tiles across K before splitting the remaining tiles across blocks. This avoids cross-block reduction for the whole tiles. Smaller calls keep the original split-K schedule. The choice is automatic and does not change the checkpoint format. See [Marlin's hybrid work schedule](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/marlin-hybrid-schedule.md).

#### Scratch API

`gptq_marlin_gemm` accepts caller-provided `c_tmp` and `a_tmp`; without them the native implementation retains its normal allocation behavior. `marlin_scratch_sizes()` returns **element counts**, not bytes. The query and GEMM share the native size calculation, including executed/padded K, activation-order permutation requirements, and reduction mode.

```python
def __init__(
    self,
    device: torch.device | str | int,
    *,
    max_cached_bytes: int = 64 << 20,
) -> None:
    ...
```

```python
import torch
from gptqmodel.utils.marlin_scratch import MarlinScratchContext

with torch.cuda.device("cuda:0"):
    with MarlinScratchContext("cuda:0", max_cached_bytes=64 << 20):
        # model must already be loaded with a compatible Marlin kernel.
        result = model(**inputs)
```

| Scratch property | Contract |
| --- | --- |
| Ownership | One CUDA device, host thread, and CUDA stream; no nested/reentrant contexts or simultaneous leases. |
| Retained budget | Default 64 MiB total including the lock workspace; oversized requests use temporary storage. This is not a bound on outputs or allocator-reserved memory. |
| Buffers | Growing reduction and activation buffers plus a separate zero-initialized lock workspace. |
| Supplied native scratch | Checked for device, dtype, contiguity, capacity, 16-byte alignment, and shared storage with GEMM operands/other scratch. Invalid buffers fail rather than silently falling back. |
| CUDA graphs | The eager context rejects capture. A low-level graph caller must preallocate sufficient scratch and locks and retain exclusive ownership for the whole graph lifetime. |
| Lifetime | No scratch is saved in module checkpoints. Leaving a `with` scope deactivates the context but does not clear a context object kept by the caller; bounded buffers can be reused on later compatible entries. `clear()` releases retained ownership with stream-lifetime tracking, without synchronizing. |

The feature is opt-in and does not claim an established latency improvement or concurrent-forward support. `docs/marlin_scratch.md` explains capacity formulas and graph ownership in detail.

### Humming

The GPTQ, AWQ, FP8, and MXFP4 variants declare compile level `EAGER` and `SUPPORTS_GRAPH_CAPTURE=False`. Automatic static-cache compilation stays off.

The four Humming classes use priority 0 and require explicit selection. At `post_init()`, Humming's schemas convert the registered tensors into runtime operands and pad the packed matrix to multiples of 256 output features and 128 input features. The layer keeps its logical dimensions. GPTQ converts legacy v1 zeros to logical zero points for asymmetric weights. FP8 normalizes inverse scales to multipliers during conversion.

Each layer registers a non-persistent Stream-K scratch buffer. The default dense compute configuration uses FP32 accumulation, and the Stream-K reduction order can vary across calls. GPTQ/AWQ Humming layers that have already taken on the private runtime layout cannot serve as sources for `hf_repack_layer()`. [Checkpoint and hardware requirements](Inference-Backends#humming-cuda-gemm) · [Conversion code](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/humming.py)

### Machete

`MacheteLinear` and `AwqMacheteLinear` use CUTLASS-based prepacked matrices. GPTQ consumes GPTQ format; AWQ declares GEMM and MARLIN inputs. `utils/machete.py` manages extension generation/loading, prepacking, schedules, and supported quantization types.

Both group-size declarations are `-1`, `64`, and `128`. AWQ group size 32 is excluded before launch because native Machete requires K-group alignment to 64; it must use another compatible backend.

The runtime is **Hopper-only**, capability exactly 9.0, with at least 204800 bytes of opt-in shared memory per block. Its `sm_90a` build is not forward-compatible evidence for Blackwell. The helper pins CUTLASS 4.7.1, validates the archive checksum/version, and caches generated sources. An import/JIT cache is separate from per-device runtime validation.

Machete renders CUDA sources with `tokenicer.chat_template`. Its generated-source cache fingerprint includes the Tokenicer renderer alongside the generator and CUTLASS inputs. Machete uses exclusive standard-library locks under `locks/` in the GPT-QModel cache root when generating sources or populating the CUTLASS cache. Each lock waits up to 600 seconds to acquire. [Machete cache implementation](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/machete.py) · [Generator](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_ext/machete/generate.py)

Loading a supported checkpoint still requires satisfying the class's shape, scale dtype, group size, symmetry, and activation-order rules. Repacking to Machete is a layout transform, not a new quantization pass. Do not serialize the private runtime B layout as ordinary GPTQ `qweight` without a matching format contract.

Asymmetric Machete repacks keep logical zero points. The CUDA mainloop subtracts the zero point from the code before multiplying by the scale, so weights round once from `(code - zero) * scale`. See [Machete asymmetric dequantization](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/machete-asymmetric-zero-point.md).

Before replacing the checkpoint layout, Machete checks that each decoded weight is finite in the stored scale dtype. This applies to both asymmetric weights and symmetric weights, where the product is `(code - bias) * scale` and `bias` is the integer code offset. Even a finite scale can cause overflow. [Repacking](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/machete.py) · [Product checks](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/packing_math.py)

For both GPTQ and AWQ, a biased Machete projection requests an FP32 result from the native matmul, adds the bias in FP32, then rounds once to the FP16 or BF16 activation dtype. This preserves cancellation when the matmul result alone exceeds the activation dtype's finite range. Bias-free projections use the native output in the activation dtype. [GPTQ implementation](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/machete.py) · [AWQ implementation](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/machete_awq.py)

### Swordfish

`SwordfishLinear` and `AwqSwordfishLinear` are in `qlinear/swordfish.py`; `utils/swordfish.py` exposes runtime checks, prepacking, quant-type queries, and `swordfish_mm`. Native sources are under `gptqmodel_ext/swordfish/`, including stable-libtorch bindings.

Swordfish's vendored code is licensed **GNU AGPL v3.0+**, as stated in its extension loader and `gptqmodel_ext/swordfish/LICENSE` / `licenses/SWORDFISH`. Review that dependency's license when distributing a build; it should not be inferred from another kernel's license.

| Property | Current implementation |
| --- | --- |
| Architectures | Exact native build targets include `sm_100a`, `sm_103a`, `sm_110a`; runtime support is derived from architecture flags, including their PTX rules. Not a generic SM100+ predicate. |
| Torch requirement | Stable ABI target **Torch 2.10**; older or unparseable versions fail validation. |
| Device/platform | CUDA on Linux; ROCm rejected. |
| Shape | Prepacked block shape `(64, 64)`; both feature dimensions divisible by 64. |
| Groups | `-1`, 32, 64, 128. |
| Activations | FP16 or BF16. |
| Weight quant types | With zero points: `uint4`; without zero points: `uint4b8` or `uint8b128`. Zero-point INT8 is rejected. |
| Sharded load / training | Both disabled by the classes. |

GPTQ accepts 4/8-bit and AWQ accepts 4-bit. Generic declaration support is followed by shape, extension, quant-type, and exact-device checks. Swordfish's Blackwell targets must not be conflated with W4A NVFP4's separate capability 12.1 floor.

For both GPTQ and AWQ, biased Swordfish projections reconstruct the weight for the current forward, add the stored bias to the FP32 reduction, and round once to the activation dtype. Bias-free projections use the packed Swordfish GEMM. [Swordfish forward paths](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/swordfish.py)

### ExLlama v2 and v3

#### ExLlama v2

`ExllamaV2Linear` consumes 4-bit GPTQ/GPTQ_V2, with group sizes `-1`, 32, 64, or 128. Group size 16 is deliberately absent. Both feature dimensions must be divisible by 32. The class declares CUDA rather than ROCm and does not support training.

Both GPTQ and AWQ `validate_once()` reject ROCm with `NotImplementedError` before probing/building the native extension. Runtime-availability helpers and the central extension registry also gate `exllamav2`/`exllamav2_awq` before JIT loading: these CUDA sources cannot be built with hipcc, and ROCm support is disabled because of known accuracy regressions. Use `BACKEND.AUTO` for compatible selection, `BACKEND.TORCH` for GPTQ, or `BACKEND.AWQ_TORCH` for AWQ. This is not an implicit fallback when an explicit unsupported backend is requested.

`post_init()` prepares an extension matrix handle and FP16 scales, with scratch supplied by the loader. GPTQ and AWQ forward paths accept FP16/BF16/FP32 activations and preserve their dtype in the output instead of unconditionally narrowing inputs to FP16. The CUDA GEMM accumulates in FP32; scales remain FP16, so this is not an FP32 scale-storage format. `AwqExllamaV2Linear` first adapts AWQ GEMM tensors. Do not reuse an initialized native handle after replacing its underlying buffers without rebuilding runtime state.

For GPTQ ExLlamaV2, biased FP16, BF16, and FP32 calls use an FP32 product so checkpoint bias is added before the final activation-dtype cast. [GPTQ ExLlamaV2 forward](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/exllamav2.py)

If an initialized AWQ module receives replacement checkpoint-layout words, the handle builder recognizes their non-native `qweight` shape, discards the old descriptor/shuffle state, and repacks before rebinding. Clearing the handle alone does not make raw AWQ checkpoint words a native ExLlama layout. See the [descriptor lifecycle](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/exllamav2-descriptor-lifecycle.md).

The GPTQ handle cache records its source signature after native act-order construction has inserted/populated `q_perm` and `q_invperm`. Unchanged forwards therefore reuse the completed handle instead of treating the newly created permutation metadata as a buffer replacement on every call. Actual source changes still invalidate the handle.

The GPTQ/AWQ handle retains no dense-weight reconstruction scratch: `temp_dq_size()` returns zero, and any row-count fallback allocates its reconstructed weight only for the current call. Other forward workspace and temporary peak memory still matter.

For biased FP16 prefill above 50 flattened rows, GPTQ and AWQ typically send FP16 activations and temporary FP16 decoded weights to cuBLAS with FP32 accumulation and output. Exceptional finite coefficients outside the FP16 range can be recovered in a wide product. The wrapper adds bias before casting the output to FP16. [ExLlamaV2 coefficient range](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/exllamav2-descriptor-lifecycle.md#cuda-prefill-coefficient-range)

On ExLlamaV2’s GPTQ path, a same-device FP16, BF16, or FP32 bias can be added directly to the FP32 result before the output cast. GGUF’s Triton decode epilogue widens the stored bias to FP32 during the addition. These paths avoid allocating an FP32 copy of the bias for each forward. [ExLlamaV2 epilogue](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/exllamav2.py) · [GGUF Triton epilogue](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/gguf_triton.py).

Native v2 bindings and CUDA sources live under `gptqmodel_ext/exllamav2/`; utility setup is in `gptqmodel/utils/exllamav2.py`.

#### ExLlama v3 / EXL3

EXL3 is not GPTQ INT4 with a different GEMM. `ExllamaV3Linear` wraps the bundled EXL3 runtime and its trellis/transformation tensors. `ExllamaV3TorchLinear` provides a Torch implementation with its own codebook decoding and chunked matmul paths. They are loaded by the EXL3-specific branch rather than generic `BaseQuantLinear` discovery.

Native EXL3 inference also uses per-call writable scratch: split-K locks, the HGEMM cuBLAS workspace, and the batch-one Hadamard input buffer are no longer shared across streams or modules. The allocator can recycle them after the consuming work without a process-wide scratch cache. Quantization has a separate run-lifetime tile workspace: workers share one quantization stream per device and reuse its scratch pair for a fixed `K`/tile batch, instead of allocating a pair per worker. See [EXL3 workspace](EXL3#quantization-tile-workspace) and [native scratch ownership](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/kernel-scratch-lifecycle.md#exl3-kernel-scratch).

The bundled Python runtime is under `gptqmodel/exllamav3/`; native code is under `gptqmodel_ext/exllamav3/`. On ROCm, AUTO selects native EXL3 only when all selected devices pass the `gfx120x` gate and the non-compiling extension probe; otherwise it uses `EXL3_TORCH`. On `gfx1200`/`gfx1201`, the native backend can use [HIP GEMV and WMMA GEMM](EXL3#native-rocm-inference), with hipBLAS reconstruction when required. `mlx_exl3.py` implements a separate packed-trellis MLX path. See [EXL3](EXL3), including `KernelConfig.exl3_tile_batch` for per-device quantization scratch control.

The native EXL3 wrapper uses `LinearEXL3` for FP16/BF16 on eligible NVIDIA CUDA or HIP devices after its initial finiteness probe. Eligible NVIDIA tensor-core GEMMs fold the input-range guard into the input Hadamard and output epilogue. ROCm and CUDA dispatches that cannot use the folded guard keep the separate pre-scale and rescale path. FP32 inputs and FP16/BF16 inputs that fail the probe use a bounded `ExllamaV3TorchLinear` helper borrowing the same packed buffers. Both routes restore the caller dtype. The helper is not a registered child module and adds no checkpoint keys. A per-module lock serializes handle publication and teardown; copies discard inherited handles. Native signatures track sign/codebook metadata edits, and `clear_weight_cache()` releases derived handles/helpers, including after unversioned inference-trellis edits. GGUF CUDA has separate ggml operand and bias-epilogue rules; do not infer its arithmetic from EXL3 dispatch. See [EXL3 inference](EXL3#inference-implementations) and [GGUF native execution](GGUF#native-ggml-simd-and-the-activation-q8-caveat).

### Triton v2 and Triton utilities

`TritonV2Linear` supports 2/4/8-bit GPTQ/GPTQ_V2 with CUDA declarations and both inference and training support. It consumes quantized words, scales, zeros, and group indexes directly through Triton kernels rather than maintaining a permanently dense weight matrix. The validator requires Triton 2.0.0+ and, when the GIL is disabled, 3.4.0+.

These are embedded validator thresholds, not the current packaging requirement: the `triton` extra in `pyproject.toml` requests Triton 3.8.0 or newer on Python below 3.15. See [Inference Backends](Inference-Backends) for the distinction between optional dependency metadata and runtime validation.

| File under `nn_modules/triton_utils/` | Responsibility |
| --- | --- |
| `kernels.py` | Packed 2/4/8-bit quantized matmul, transpose matmul, autograd wrappers, and inference-only wrapper. |
| `dequant.py` | Packed-weight decoding, dtype mapping, and quantized matmul helper/autograd wrapper. A dequantization helper is not itself permission to retain expanded weights. |
| `gptq_gemv.py` | Specialized packed GPTQ matrix-vector execution. |
| `gptq_gemm.py` | Specialized small-M packed GPTQ matrix multiplication and shape limits. |
| `dequant.py` | Triton dequantization used by the packed GPTQ paths. |
| `custom_autotune.py` | `CustomizedTritonAutoTuner`, autotune decoration, and matmul configuration pruning. |
| `mixin.py` | `TritonModuleMixin`; the current `warmup(..., transpose=False, seqlen=2048)` body is a no-op. |

Triton helpers are also used by selected portable/ROCm paths. A helper's device context code does not expand the selectable devices of every class importing it. The declaration table and runtime validator jointly determine selection.

The packed GPTQ matmul autotuner distinguishes argument dtypes, tensor strides, device capability, scalar arguments, and shape divisibility when reusing a configuration. It limits the reduction tile `BLOCK_SIZE_K` to a divisor of the input width `K` for supported shapes. For example, `K=1088` uses tiles of at most 64 even though nearby `K=1024` can use 128. [Triton autotuner](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/triton_utils/custom_autotune.py)

`dequant.py::quant_matmul()` routes both normal and transposed multiplication through `matmul_fp32_reduce()`. CUDA FP16/BF16 operands request FP32 reduction output before casting back; HIP uses its ordinary matmul path. This preserves activation output dtype without retaining an expanded weight cache or changing global cuBLAS settings.

In evaluation mode, when a decoded weight would overflow the activation dtype and the fused paths are unavailable, `TritonV2Linear` delegates to the range-safe Torch forward instead of materializing the whole weight in the activation dtype. The fallback keeps decode and reduction wide until the output cast; it does not guarantee that an out-of-range final result becomes finite. See [Triton dispatch](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/triton-dispatch.md).

`dequant.py::dequant()` makes `qweight`, `scales`, `qzeros`, and `g_idx` contiguous before launching its dense-offset decoder. Strided packed buffers therefore decode by logical values rather than storage gaps; the copy does not change the packed representation or retain decoded weights. Other helpers have their own contracts; see the [strided operand inventory](Inference-Backends#strided-tensor-operands).

On ROCm the fused GPTQ GEMV/GEMM/dequant kernels take their launch constants from a per-architecture table in `gptqmodel/utils/arch.py` rather than one module-level constant set: `is_rocm_fused_arch()` registers gfx950 (CDNA4) and the gfx120*/gfx125* RDNA4 family, `gate_limits()` returns `(small_m_max, max_in_features)` — (16, 5120) on CDNA4, (16, 17408) measured on gfx1201 — and `gemm_fused_dtypes()` gates the fused small-M GEMM to FP16 on RDNA4 while CDNA4 keeps FP16 and BF16. Ada (SM 8.9) now shares these Torch-backend fused paths: GEMV for a single flattened row and GEMM for 2–16 rows with K <= 2048 and N <= 2048, in FP16/BF16. `max_out_features()` supplies Ada's output-width cap. Both require the common INT32 2/4/8-bit, GPTQ-v2-zero, alignment, device, and no-gradient checks. The existing `KernelConfig.torch_rocm_gemv`/`KernelConfig.torch_rocm_gemm` controls also apply to Ada; other CUDA families and unregistered ROCm architectures keep the dequantize + matmul fallback.

GPTQ dequant/GEMV/GEMM, AWQ GEMV, and Paro GEMM have separate Ada/RDNA4 launch tables. AWQ GEMM uses exact device/shape/dtype scheduler rules; GGUF uses capability-specific choices on NVIDIA and generic/autotuned choices on HIP. This is measured dispatch coverage, not a guarantee of equal speed on every GPU. See [Inference Backends](Inference-Backends#ada-and-rdna4-inference-dispatch).

#### RDNA4 extended GEMM

On `gfx1201`, `TorchLinear` extends fused GPTQ GEMM to **17–32 flattened rows** for FP16 activations with `bits=4`, `group_size=128`, and `desc_act=False`. The eligible `(in_features, out_features)` pairs are `(4096, 11008)`, `(5120, 12288)`, and `(11008, 4096)`. The common fused-kernel checks above still apply. Other RDNA4 shapes retain the 16-row limit. [Torch dispatch](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/torch.py)

### Gated DeltaNet chunked prefill

The shared Gated DeltaNet implementation in the bundled and standalone Qwen3-Next, Qwen3.5, Qwen4, and OLMo Hybrid decoders solves two unit lower-triangular systems per chunk. The default chunk size is 64. The compiled NVIDIA CUDA and AMD ROCm kernel handles the forward and backward solves without cuBLAS or rocBLAS solver workspace. This dispatch is independent of the packed linear backend.

Use `triangular_solver=` on `gptqmodel_torch.qwen_delta.torch_chunk_gated_delta_rule()` when calling the helper directly. The lower-level `unit_lower_solve()` accepts the same choices through `solver=`.

| Choice | Behavior |
| --- | --- |
| `"auto"` (default) | Tries the compiled kernel first, then Triton when available and eligible, then `torch.linalg.solve_triangular`. While `torch.compile` is tracing, uses the Torch solver. |
| `"cuda"` | Requires the compiled kernel on NVIDIA CUDA or AMD ROCm. Both operands must be FP32 on the same device, with identical batch dimensions and matching row counts. The square system must have 16, 32, or 64 rows. Raises if the extension is unavailable, the operands are unsupported, or `torch.compile` is tracing. |
| `"torch"` | Always uses `torch.linalg.solve_triangular`. |
| `"triton"` | Requires Triton and FP32 operands on the same NVIDIA CUDA device. The square system must have a power-of-two row count of at least 16, with that same row count in the right-hand side. |

The Triton solver uses 64-bit indexing for batch and column-block offsets in forward and backward to prevent overflow on large inputs. [Triton solver](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_torch/unit_lower_solve_triton.py)

The compiled solver supports right-hand-side widths that are not multiples of four. Backward uses scalar loads for those widths to handle rows that are not 16-byte aligned. [Compiled solver](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_torch/csrc/unit_lower_solve.cu)

See the [build requirements and Triton extras](Installation-and-Quickstart#requirements-and-platform-selection), the [shared solver dispatch](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_torch/qwen_delta.py), and the [kernel implementation and measurements](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/gated-delta-triangular-solve.md).

### CUDA and HIP linear algebra

The `gptqmodel_torch.linalg` wrappers automatically select standalone forward kernels on NVIDIA GeForce RTX 4090 (CUDA `sm_89`), NVIDIA GeForce RTX 5090 (CUDA `sm_120`), and AMD Radeon AI PRO R9700 (ROCm `gfx1201`). Each operation checks dtype, layout, dimensions, and options before dispatch. The integrated and standalone wheels include the sources and compile them on first eligible use for the input device, with HIP translation on AMD.

| Operation | Eligible inputs |
| --- | --- |
| `eigh` | Square, strided matrices with `UPLO="L"` (default) or `"U"`. Native dispatch depends on matrix order, dtype, and batch shape. 3D and 4D batches can contain up to 32,768 matrices in the cases below. EoRA, ADMM-Q, and LeapQuant use this dispatcher. [Native eigensolver](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_torch/linalg/_gpu_eigh.py) |
| `cholesky_ex` | Native `cholesky` and `cholesky_ex` share the same eligibility rules with or without error checking. Both accept contiguous square FP32 or FP64 inputs and single matrices with column-major strides. Batches can contain up to 65,536 matrices of order 1–64, subject to the FP32 limits below. [Factorization eligibility](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_torch/linalg/_gpu_cholesky.py) · [Measured order bands](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/gpu-linalg.md#wide-batched-cholesky-and-compact-tile-updates) |
| `cholesky`, `cholesky_inverse` | Checked Cholesky is used by methods including NVFP4, CPTC YAQA, and VPTQ. Native inverse accepts single square FP32 factors at multiples of 16 from 128 through 1,536 and multiples of 32 from 256 through 8,192 on all three GPUs. Blocked FP64 inverse accepts single factors of orders 65–2,048 and multiples of 64 from 2,112 through 4,096 on all three GPUs. For small factors, RTX 4090 and RTX 5090 accept FP32 orders 1–63 and FP64 orders 1–64. R9700 accepts FP32 orders 47–64 and FP64 orders 17–64. [Factorization](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_torch/linalg/_gpu_cholesky.py) · [Inverse](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_torch/linalg/_gpu_cholesky_inverse.py) |
| `solve`, `solve_ex`, `inv`, `inv_ex` | Eligible square FP32 or FP64 systems on all three GPUs. Single-RHS solves cover selected orders 33–64 with device-, dtype-, and batch-specific limits. Matrix RHS widths of 2–64 qualify through order 32 in FP32, order 24 in FP64 on the RTX devices, and order 16 in FP64 on R9700, subject to batch limits. Single-RHS solves and inverses accept selected batches up to 32,768 systems. Multiply the leading dimensions to get the batch size. Matrices with four or more dimensions must be contiguous. Multi-RHS solves stop at 512 systems. For FP64 inversion, R9700 supports orders 1–16 through batch 32,768 and orders 17–32 through batch 256. RTX 4090 supports orders 17–32 through batch 32,768. EXL3 uses the inverse route for eligible strided diagonal blocks. [LU dispatch](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_torch/linalg/_gpu_lu.py) · [Measured LU coverage](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/gpu-linalg.md#register-lu-for-solves-and-inverses) |
| `svd`, `pinv` | The native Jacobi solver accepts eligible contiguous FP32 and FP64 inputs on all three GPUs. For rectangular inputs with a long side of 129–256 and a short side of at most 32, R9700 supports single matrices and both RTX devices have shape-dependent batch minimums. With a long side of 33–128, single matrices qualify with a short side up to 16 on CUDA or 32 on ROCm. R9700 also accepts both dtypes through order 32 at batch sizes 1–128. Rectangular SVD uses `full_matrices=False`. Native `pinv` handles non-Hermitian inputs with scalar tolerances. The default relative tolerance uses the input dtype's epsilon when no positive absolute tolerance is supplied. [Dispatch](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_torch/linalg/_gpu_svd.py) · [Measured coverage](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/gpu-linalg.md#native-jacobi-svd-and-pseudoinverse-on-three-gpu-families) |
| `qr` | Native QR accepts eligible contiguous FP32/FP64 inputs with no `out` buffer. Wide batches of 8–32 matrices support reduced or complete QR for 2–64 rows and 32–128 columns. Tall complete QR supports batches of 8–32 matrices with 8–128 rows and up to 64 columns. In reduced mode, tall matrices can reach 256 rows and 96 columns, or 512 rows and 64 columns, with batch, dtype, and device gates. On RTX 5090, compact QR covers a single square through order 96 in FP32 or FP64 and order 128 in FP64. Single FP64 squares can use blocked QR at orders 160–2,048 in multiples of 32 on RTX 4090 and RTX 5090. On R9700, blocked QR covers multiples of 32 from 160 to 512 and multiples of 64 through 2,560. [QR dispatch](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_torch/linalg/_gpu_qr.py) |
| `vector_norm` | Eligible L2 and maximum-absolute row reductions. FP16/BF16 row kernels cover selected widths from 2,048 through 16,384 on RTX 4090, RTX 5090, and Radeon AI PRO R9700, with GPU- and width-specific row counts. GPTAQ and FOEM also use native L2 feature-axis reduction for eligible FP16/BF16 calibration matrices with FP32 output on those GPUs. [Vector norm dispatch](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_torch/linalg/_gpu_vector_norm.py) · [Row measurements](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/gpu-linalg.md#low-precision-projection-rows) · [Feature-axis measurements](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/gpu-linalg.md#feature-axis-norms-for-fp16-and-bf16-calibration) |

Native CUDA and HIP QR rescale intermediate Householder updates when they would overflow, allowing representable factors for large finite inputs in both compact and blocked QR. [QR numerics](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_torch/linalg/csrc/qr.cu)

For a single 2D matrix, native Cholesky factorization covers orders 1–32 on all three GPUs and extends through 2,048 for FP64. FP32 coverage depends on the requested triangle. For batched inputs, the batch size is the product of the leading dimensions. FP64 accepts batches of 1–65,536 across orders 1–64.

| GPU | Single FP32 lower | Single FP32 upper | Minimum FP32 batch size |
| --- | --- | --- | --- |
| RTX 4090 | 1–55 | 1–2,048 except multiples of 8 from 72 through 512 | 1 through order 55, then 2 through order 64 |
| RTX 5090 | 1–43 and 65–87 | 1–2,048 | 1 through order 46, then 2 through order 64 |
| Radeon AI PRO R9700 | 1–64 and 257–2,048 | 1–64 and 257–2,048 | 1 through order 64 |

Batched `cholesky_inverse` uses separate dispatch limits for dense FP32 and FP64 factors. The kernel flattens leading batch dimensions. On SM89 and SM120, eligible orders span 1–64 with batch limits that depend on order and dtype. On `gfx1201`, FP32 accepts orders 25–64 with batches 2–16,384. FP64 accepts order 17 with batches 1–256 and orders 18–64 with batches 1–16,384. [Exact order and batch ranges](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_torch/linalg/_gpu_cholesky_inverse.py)

The native FP32 Cholesky inverse uses vectorized loads in its triangular merge at eligible orders from 2,048 upward. [Merge implementation and measurements](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/gpu-linalg.md#vectorized-loads-in-large-triangular-merges)

The native Jacobi eigensolver can retain a pivot below the usual cutoff when it materially changes the smaller diagonal of an imbalanced pair. [Jacobi pivot cutoff](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/gpu-linalg.md#symmetric-jacobi-pivot-cutoff)

Native row norms accept eligible aligned, contiguous projection rows. FP16 and BF16 row norms now include widths of 4,096, 5,120, 6,144, and 8,192 on all three GPUs. RTX 5090 coverage reaches 16,384 columns for FP32, FP16, and BF16. Supported row counts depend on the GPU, width, and dtype. FP16 and BF16 feature-axis L2 reductions with FP32 output have device-specific bands that span selected widths from 256 through 16,384 and row counts from 8 through 4,096. [Vector-norm eligibility](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_torch/linalg/_gpu_vector_norm.py) · [Projection-row bands](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/gpu-linalg.md#low-precision-projection-rows)

Whole-tensor L2 norms use native kernels for eligible inputs in these ranges, shown in units of 2²⁰ elements. The FP16 and BF16 path requests FP32 output.

| GPU | FP32 input | FP16 or BF16 input |
| --- | --- | --- |
| RTX 4090 and RTX 5090 | 1–16 | 1–64 |
| Radeon AI PRO R9700 | 1–128 | 1–2, 8–12, and 32–128 |

Native `eigh` uses these inclusive matrix orders for a single matrix (including a 3D batch of one) and for 3D batches of 2–64 matrices.

| GPU | Single FP32 | Single FP64 | Batch FP32 | Batch FP64 |
| --- | --- | --- | --- | --- |
| RTX 4090 | 1–6 | 1–30 or 32–44 | 1–6 | 1–28 or 33–36 |
| RTX 5090 | 1–6 | 1–45 | 1–2 | 1–30 or 33–38 |
| Radeon AI PRO R9700 | 1–48 | 1–48 | 2–48 | 2–48 |

For larger 3D batches and all 4D batches, eligibility depends on both order and batch size. For 4D inputs, multiply the first two dimensions to count matrices. Only FP32 qualifies for 4D dispatch.

| GPU | 3D FP64 batches of 65–32,768 | 4D FP32 examples |
| --- | --- | --- |
| RTX 4090 | Orders 2–48, plus order 1 through 256 matrices | Order 2 through 32,768 matrices, order 3 through 1,024 |
| RTX 5090 | Orders 1–46, plus 47–48 starting at 128 matrices | Order 2 only, with 1–896 or 1,408–32,768 matrices |
| Radeon AI PRO R9700 | Orders 2–48 | Orders 2 and 8 through 32,768 matrices, order 3 through 3,072 |

Check `eigh_supported(matrix)` for the exact FP32 ranges. For example, on RTX 5090 a 3D FP32 batch of order 2 uses the native solver at 768 matrices, falls back to PyTorch at 1,024, and qualifies again at 1,536. [Eigensolver dispatch](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_torch/linalg/_gpu_eigh.py)

The range-safe calibration helper also accepts strided FP32 and BF16 inputs. Eligible wide feature-major rows use column tiles, then combine their partial sums and recompute exceptional rows in FP64. Requests with an explicit `out` use PyTorch for both `eigh` and `vector_norm`. [Whole-tensor bands](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/gpu-linalg.md#whole-tensor-l2-norms) · [Calibration norm tiling](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/gpu-linalg.md#column-tiles-for-wide-calibration-rows)

Rank-2 FP32 and FP64 left triangular solves accept eligible orders 2–32 and 1–16,384 RHS columns on the RTX 4090, RTX 5090, and R9700. CUDA FP64 column-major RHS matrices are capped at 128 columns when the order exceeds 28. On the RTX 5090, FP64 systems above order 24 are also capped at 256 columns. The batched FP64 triangular solve supports the same three GPUs for 8- or 16-row factors with 256–12,288 RHS columns when `batch * rows == width`. The rank-3 RHS must be contiguous or have interleaved strides `(rows, 1, width)`. [Triangular solve eligibility](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_torch/linalg/_gpu_solve_triangular.py) · [Rank-2 measurements](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/gpu-linalg.md#warp-and-thread-tiles-for-rank-2-triangular-solves)

The fused CPTC YAQA feedback route accepts contiguous or column-major square FP64 Cholesky factors of width 256–12,288 on RTX 4090, RTX 5090, and Radeon AI PRO R9700. The width must be divisible by the diagonal tile size (8 or 16 rows). It writes FP32 feedback directly without allocating the intermediate FP64 solution. [Fused feedback eligibility](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_torch/linalg/_gpu_solve_triangular.py)

Unsupported GPUs or inputs, tensors that require gradients, `torch.compile`, and extension build failures use PyTorch. The eigensolver also falls back if the native solver reports failure. Native `cholesky_ex` returns the factor and a device-local `int32` status, with `upper=False` and `check_errors=False` by default. GPTQ uses this call for its damping probes. [Dispatch and packaging](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/gpu-linalg.md)

### Triangular solves in quantization

For FP32 and FP64 solves, the native rank-2 kernels, general compiled solver and fused NFX solver use the same fused multiply-add order for each right-hand side. Upper solves accumulate from the last column backwards and lower solves from the first column forwards. If a diagonal reciprocal is zero, subnormal or non-finite, the solver divides the residual directly by the diagonal. [Rank-2 kernels](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_torch/linalg/csrc/solve_triangular.cu) · [General solver](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_torch/csrc/unit_lower_solve.cu) · [NFX solver](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_ext/nfx/nfx_triangular.h)

On RTX 4090 and R9700, eligible rank-2 FP32 and FP64 solves accept strided triangular factors and right-hand sides with unit inner stride in either row-major or column-major layout, including eligible padded views. The native result is row-major for the following quantizer feedback product. Eligibility depends on dtype, layout, and order. [Native dispatch](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_torch/linalg/_gpu_solve_triangular.py) · [Measured shapes](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/gpu-linalg.md#padded-rhs-views-and-intermediate-orders)

[CPTC](CPTC) YAQA, [FITQ](FITQ), [Tetra](Tetra), and [LeapQuant](LeapQuant) automatically use the compiled solver for eligible small systems. `gptqmodel.utils.triangular.solve_triangular()` accepts FP32 or FP64 operands on the same NVIDIA CUDA or AMD ROCm device. The square system can have 1–32 rows. The right-hand side must have the same row count and identical batch dimensions. `upper` and `unit_diagonal` both default to `False`. CPTC YAQA keeps its solve in FP64. [Dispatch and call contract](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/triangular.py) · [Compiled operand checks](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_torch/unit_lower_solve_cuda.py)

The helper uses `torch.linalg.solve_triangular()` for unsupported inputs, gradient-carrying calls, `torch.compile` tracing, or when the extension cannot load. For a square system stored as NF12, NF28, or NF57, see [Solve a packed triangular system](NF28-and-NF57#solve-a-packed-triangular-system). [Kernel design and measurements](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/triangular-solve.md)

### Torch families

#### Activation layout and AWQ tile correctness

Updated native activation-consuming entry points pack strided inputs contiguously, select the activation tensor's device, use widened indexing for large offsets, and return correctly shaped empty results for `M=0`. This fixes views/permutations and non-current-device calls without requiring callers to change the public backend. AWQ split-K assigns every K tile even when the split does not divide K evenly; GEMV2 Triton bounds its K tile to the logical width rather than reading beyond a narrow matrix. See [input contract](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/kernel-input-contiguity.md) and [AWQ tile contract](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/awq-kernel-splitk.md).

#### Portable GPTQ and AWQ

The bias-free CPU Torch GPTQ path keeps an FP16 or BF16 activation's output dtype when ambient autocast requests a different dtype. [Portable reduction](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/_numerics.py)

Under CUDA autocast, `matmul_fp32_reduce()` keeps the FP16/BF16 matrix product in FP32 through bias addition and rounds once to the activation dtype. This avoids premature overflow when the bias cancels a large product. [CUDA bias regression](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/tests/kernels/test_cuda_bias_epilogue.py)

The bias-free CUDA `TorchLinear` fallback also preserves FP16 activations and output under BF16 autocast. [CUDA dtype regression](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/tests/test_torch_cuda_autocast_dtype_9701.py)

`TorchLinear` supports 2–8-bit GPTQ-family weights, including GPTQ_P planar packing. `AwqTorchLinear` is the portable AWQ GEMM implementation. `TorchQuantEmbeddings` is a GPTQ packed embedding implementation, not another linear GEMM backend: it sets `SUPPORTS_BACKEND_SELECTION=False` and is excluded from general selector discovery despite sharing the `GPTQ_TORCH` declaration. Its rows above describe the role-specific class, not an additional AUTO candidate. These classes provide format-aware decoding and fallback math; "Torch" does not mean weights are permanently stored as a normal dense `nn.Linear.weight`.

`torch.py` includes a metadata shim for integrations that inspect `weight` attributes, device-aware unpacking (including NPU shift handling), and optional Triton paths. Runtime-cache keys must include the owning packed tensor identities and versions; see `_runtime_cache.py` and [Inference Backends](Inference-Backends).

Eligible Torch GPTQ fused GEMV and small-M GEMM on Ada and supported ROCm architectures can consume FP16 checkpoint scales with BF16 activations. The kernels form the decoded product in FP32 before rounding it to the activation dtype. Architecture, shape, dtype, and range gates still apply; when eager Torch decodes 2-, 4-, or 8-bit weights into a dtype different from the stored scale dtype, it computes the product in at least FP32 and casts the result once. See [BF16 fused GPTQ dispatch](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/gptq-bf16-fused-gate.md).

The fused GPTQ GEMV and small-M GEMM gather read one-dimensional `g_idx` views in logical row order. They respect both the element stride and the storage offset, so a slice such as `indices[1::2]` selects the correct group scales and zero points without a contiguous copy. [Triton dispatch](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/triton-dispatch.md)

When the dense Torch GPTQ fallback receives FP32 or FP64 activations with FP16 checkpoint scales, it reconstructs weights in the activation dtype if the weights fit its finite range. This avoids rounding the decoded weights to FP16 before matmul. If the weights would overflow the activation dtype, the fallback uses a wider decode and reduction before casting the output. If range checks widen an explicit FP32 dequantization request to FP64, `dequantize_weight()` uses the Torch decoder and returns FP64 weights. See [Torch GPTQ decode and dispatch](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/torch.py).

For 2-, 4-, and 8-bit GPTQ decoding with a wider scale multiply, Torch subtracts the zero point from the integer code in the decode dtype, then widens the exact difference for multiplication. This reduces temporary allocations. [Torch GPTQ decoder](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/torch.py)

During checkpoint loading, `TorchLinear` defers decode-range checks while its scales are still zero placeholders. It derives the safe decode dtypes from the loaded scales during post-initialization or after a state-dict load. [Torch GPTQ range checks](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/torch.py)

The portable CPU GPTQ fallback disables autocast during the reduction so it preserves the activation dtype. For FP16/BF16 calls with bias, portable `TorchLinear` uses a fused `addmm` epilogue. Matching low-precision operands use `addmm` directly; mixed operands use at least FP32, rising to FP64 for FP64 decoded weights or bias before the final output cast. This prevents a separately rounded matmul from losing bias cancellation without changing packed checkpoint storage.

Dense CPU fallbacks for `TorchAtenLinear` and `TorchFusedLinear` also run their range checks and matmul outside ambient autocast. For AVX512 group-scaled CPU inference, BF16 subnormal activations select the wider accumulation path so scaling can preserve their contribution. [CPU dtype selection](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/_decode_dtype.py) · [AVX512 implementation](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_ext/int4_qzero_group_scaled_cpu/int4_qzero_group_scaled.cpp)

The eager and streaming GPTQ fallback paths also preserve a stored wide bias on CUDA and ROCm. When `linear_needs_wide_bias()` requires it, the wide path computes the product and bias sum in FP32 or, for FP64 bias, FP64 before the output cast; autocast is disabled around the corrective wide computation. Streaming applies this per output tile without narrowing the bias first or retaining a dense weight. See the [low-precision bias epilogue](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/low-precision-bias-epilogue.md).

The NVIDIA CUDA wide-reduction path broadcasts multidimensional bias against the original batch and output dimensions. When gradients are enabled, the bias gradient reduces across those same dimensions. [CUDA bias epilogue](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/_numerics.py)

For fused Triton GPTQ with FP16 or BF16 activations, biased CUDA calls preserve the FP32 result through bias addition even under autocast. [Fused GPTQ epilogue](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/torch.py)

#### Quantized token embeddings

`TorchQuantEmbeddings` requires `0 <= id < in_features` for int32 and int64 IDs, even when the embedding width is zero. Invalid IDs raise `IndexError` on eager CPU. Eager CUDA checks bounds on the device without synchronizing with the host, so errors can surface asynchronously. Both lookup paths check the full int64 value to prevent IDs such as `2**32` from wrapping to row zero. Compiled forwards and zero-width CUDA tables use an explicit asynchronous assertion. [Embedding lookup](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/torch.py#L2450-L2500)

In eval mode, row decoding processes up to **8,192 IDs per chunk** on CPU and accelerators to bound temporary storage. GPT-QModel chooses the path using the total number of IDs across the batch, including repeats.

- **CPU** uses row decoding when `input_ids.numel() <= in_features` (the vocabulary size).
- **Accelerators** use row decoding when `12 * input_ids.numel() <= in_features` for planar GPTQ_P tables of any size. Continuous GPTQ/GPTQ_V2 tables also require a dense size (`in_features * out_features * scales.element_size()`) of at least **64 MiB**. This lets small planar lookups read just the requested packed words.

Both paths require int32/int64 IDs on the packed weight's device and eligible packed metadata, including a valid `g_idx` entry for every vocabulary row. Continuous GPTQ/GPTQ_V2 packing supports 2/3/4/8 bits; GPTQ_P split-plane packing supports every integer width from 2 through 8. These are automatic dispatch thresholds, not config fields.

For continuous 2/4/8-bit packing, row lookup derives the word row and intra-word shift from the actual storage width: `pack_factor = pack_dtype_bits // bits`, word row `token // pack_factor`, and shift `(token % pack_factor) * bits`. This fixes incorrect row selection with INT8/INT16 packed words; it no longer assumes 32-bit storage. Continuous 3-bit packing retains its three-INT32-word layout per 32 tokens, and split-plane decoding is separate. No checkpoint conversion or threshold change is required.

Training, batches outside the applicable thresholds, and ineligible metadata use whole-table dequantization followed by `F.embedding`. Empty IDs return shape `ids.shape + (out_features,)`. The output dtype (including for empty IDs) follows the embedding/model dtype when set, and falls back to the scale dtype otherwise. Whole-model casts update that output dtype without changing the checkpoint schema; choose the intended dtype before the first forward. Row decoding retains indexing and zero-point metadata only; decoded weights remain temporary. Checkpoint loads, device/dtype moves, and ordinary packed-tensor mutations invalidate derived metadata; explicitly clear after unversioned source edits. See the [row-decode implementation](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/torch.py).

#### Fused INT4

`TorchFusedLinear` / `TorchFusedAwqLinear` declare CPU and XPU, 4-bit weights, and training support. The fused operator ABI is not the same on CPU and XPU.

CPU selection validates resolved group sizes against **32/64/128/256** even though the shared declaration also includes XPU's `-1` and `16`; the class's declared group-size set must also admit the request. A per-channel `-1` resolves to `in_features` and is CPU-valid only at one of those four widths. CPU int4pack additionally requires `out_features` divisible by **16**; the shared fused declaration is **8** for the separate XPU path. AUTO selects another compatible kernel otherwise; an explicit incompatible fused request raises before forward. XPU's separate support is unchanged.

Biased FP16 CPU inference stays on the packed fused path: it requests an FP32 matmul output, adds bias in FP32, and casts once. The ATen GPTQ path uses the same epilogue; FP16 bias alone no longer forces full-weight reconstruction.

On CPU, fused GPTQ and AWQ keep FP32 activations in FP32 rather than narrowing them to BF16 before int4pack. FP32 inputs return FP32 outputs, including with bias. The separate XPU fused path still uses BF16 operands for FP32 inputs.

The shared AVX512 BF16 INT4 kernel for GPTQ and AWQ retries nonfinite outputs in FP64. The retry applies group scales before multiplication, decodes at most 128 output columns at a time, and adds bias before the BF16 cast. [AVX512 range recovery](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/kernel-dispatch-cpu.md#avx512-range-recovery)

CPU ATen/fused int4pack also requires `in_features` divisible by the resolved group size; a partial final group fails validation before packing or forward. Use `backend="gptq_torch"` for a GPTQ checkpoint with incompatible geometry, or let AUTO find a compatible kernel. The separate GPTQ AVX512 kernel supports ragged final groups and is exempt from this int4pack divisibility rule. CPU first-forward transforms for GPTQ/AWQ ATen, fused, and AVX512 AWQ are serialized per module, so concurrent initial forwards cannot snapshot or repack half-transformed weights.

`docs/torch_fused_int4_transformations.md` explains the checkpoint starting layout, XPU nibble unpack/reorder/transposition, and CPU int4pack conversion. Activation-order indices can require input permutation. AWQ first adapts its GEMM packing into the appropriate fused representation. Runtime code remains authoritative if historical line references in the note have shifted.

The fused/ATen GPTQ classes key activation-order indices to the live `g_idx` tensor and refresh derived scale/zero metadata after checkpoint loads, device moves, or observable source-buffer changes. Explicit CPU cache clears preserve the live packed operands and refresh derived metadata. Choose the dtype before the first eager forward. For a different activation dtype afterward, reload or use a new module. [Forward dtype contract](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/contracts/kernel/forward-dtype.md)

Fused GPTQ CPU conversion unpacks the checkpoint's actual zero codes and computes affine offsets `(2^(bits-1) - zero_code) * scale`; it no longer substitutes zero offsets for asymmetric groups. The shared scale/offset dtype selection retains FP32 metadata when narrowing would lose range or affine identity. This correction applies to CPU conversion, not the separate XPU ABI. See [INT4 transformations](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/torch_fused_int4_transformations.md).

Training can use the Torch path and switch qzero format state; therefore a training-support declaration is not proof that the same fused inference operator has a backward implementation. Use the class's `train()` and normal initialization rather than manually toggling ABI buffers.

#### CPU ATen INT4

The CPU overrides (`TorchAtenLinear`, `TorchAtenAwqLinear`, `TorchFusedLinear`, `TorchFusedAwqLinear`, `TorchInt8Linear`) share `optimize(backend="inductor", mode=None, fullgraph=False)`. Inductor can lower the packed op directly when operands match the compute dtype. When a cast is needed, as for BF16 or biased FP16 paths that compute in FP32, a traceable custom op now keeps the cast and packed GEMM in the graph. This does not change the packed-weight layout. See [CPU layer probes](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/tests/kernels/test_kernel_compile_levels_cpu.py).

Model-level `optimize()` installs the inference layout before tracing for eligible eval-mode CPU GPTQ/AWQ ATen and fused int4pack layers, including the supported AWQ AVX512 path. When calling `torch.compile` directly on a cold layer, layout setup can run outside the trace. Warm up eagerly before a direct `fullgraph=True` trace that cannot graph-break. Unsupported layouts and forwards requiring activation gradients still use their normal fallback paths. See the [cold-compile regression](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/tests/kernels/test_cpu_int4pack_compile_warmup_5515.py).

In eager `eval()`, GPTQ/AWQ CPU ATen, fused, and AVX512 layers use temporary dequantization when autograd is enabled and the input, scales, or a bias folded into the kernel requires gradients. This works with frozen inputs and preserves the live packed inference layout. See the [scale and bias gradient tests](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/tests/test_cpu_fused_operand_grad_9908.py). It does not give the packed GEMM a backward or change the separate XPU layout. See the [gradient-after-inference regression](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/tests/test_cpu_trainable_kernels_grad_after_inference_5314.py).

`TorchAtenLinear` and `TorchAtenAwqLinear` call installed ATen CPU int4pack conversion/matmul operators. They declare 4-bit, groups 32/64/128/256, output widths divisible by 16, automatic padding, and training support. The CPU validators check the effective group size even when it equals `in_features`; a full-width group of 512 does not bypass the packed operator's limit. AUTO falls through to a compatible kernel rather than failing on the first forward. `validate_once()` requires both `_convert_weight_to_int4pack_for_cpu` and `_weight_int4pack_mm_for_cpu`.

The in-memory GPTQ ATen/fused `dequantize_model(model, dtype=None)` helpers honor an explicit dtype; otherwise they prefer surrounding non-quantized FP16/BF16 state, then other floating state, and fall back to layer bias/scales and FP16 when necessary. They keep bias-less layers at `bias=None` and preserve the replaced layer's device. These helpers are separate from checkpoint-level `utils.model_dequant.dequantize_model()`; the former `GPTQModel.export()` API has been removed.

CPU GPTQ and AWQ repacking also detaches small operands from checkpoint mmap storage. GPTQ ATen handles `scales` and `g_idx`. AWQ ATen handles `scales`, `bias`, and `g_idx`. Both AVX512 variants prepare FP32 scales and detach `g_idx` and the registered bias. The registered bias keeps its checkpoint dtype and is widened to contiguous FP32 for the AVX512 launch when needed. The shared `detach_cpu_operand()` helper copies CPU tensors only when their storage reports non-resizable, as file-backed checkpoint views do. This lets repacking release the original shard when all its views have been dropped. [Operand ownership](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/__init__.py) · [AWQ ATen](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/torch_aten_kernel_awq.py) · [AVX512 bias precision](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/kernel-dispatch-cpu.md#avx512-bias-storage-and-launch-precision)

The affine zero-offset conversion is important. The CPU operator's signed-code form uses `scale * (signed_code - 2^(bits-1)) + zero_offset`; the adapter computes `(2^(bits-1) - zero_code) * scale` so it reproduces the checkpoint's `scale * (code - zero_code)`. Supplying raw zero codes where the operator expects offsets changes the math.

For transformed CPU GPTQ/AWQ ATen and fused int4pack layers, eager gradient forwards refresh affine offsets after a scale-only update, as does `clear_weight_cache()`. If the caller also changed runtime `qzeros`, the eager refresh treats those values as explicit offsets. A compiled gradient forward computes offsets from the current scales and retained checkpoint zero codes when available, without writing to the module. See the [scale-update regression](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/tests/kernels/test_cpu_int4pack_scale_offsets_5372.py).

CPU INT4 dense fallbacks select a decode dtype that can represent the weights before multiplication by the input. This includes the temporary decode from a warmed int4pack layout on a gradient forward. It can widen to FP32 or FP64 when the stored scales would overflow a half-precision weight reconstruction. The result still uses the activation dtype. This lets a small FP16 activation produce a finite FP16 output even when the intermediate weight exceeds FP16 range. See the [FP16 overflow regressions](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/tests/test_inference_fp16_overflow.py).

The shared `_cpu_int4pack_mm()` adapter passes BF16 activations and BF16 affine scale/zero operands directly to ATen when the caller can use the native output dtype. ATen accumulates those operands in FP32. The adapter uses FP32 operands when a caller requests FP32 output or when BF16 activations arrive with affine operands of a different dtype. The ATen and fused GPTQ/AWQ CPU int4pack paths use this adapter. [CPU int4pack adapter](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/torch_fused.py)

#### CPU AVX512-BF16

`TorchCpuAvx512Linear` and `TorchCpuAvx512AwqLinear` use `int4_qzero_group_scaled_cpu`. Their validators check AVX512-BF16 and resolve native pack/GEMM ops. Declared GPTQ dimensional constraints include input width divisible by 2 and output width divisible by 32; other padding/packing rules still apply. The specialized fused input dtype is BF16, with the class controlling other interface behavior.

Both classes declare `SUPPORTS_TRAINING`. The fused kernel has no backward path, so it serves only eval/no-grad inference; in training mode `forward()` routes through a dequantized matmul with gradients intact — for the GPTQ class this is the inherited `TorchAtenLinear` training path. The cached fused-vs-dequantized dispatch resets when `train()`/`eval()` switches modes, so an eval forward cannot pin later training forwards to the fused kernel. The AWQ class stores its bias in FP32 for the fused path and adds it in place in the training fallback, rounding once to the activation dtype like the ATen path. On CPU-only GPTQ/AWQ loads, `AUTO` prefers these trainable kernels and falls back to an inference-only CPU kernel only when no trainable candidate validates; a training-mode switch on an inference-only kernel raises and points at `backend="auto_trainable"`. This matters for HF/PEFT loading, which uses `BACKEND.AUTO` and then calls `model.train()` for LoRA fine-tuning.

When the GPTQ layer already holds AVX512-packed weights and needs a dense fallback, for example for gradient-enabled evaluation, it decodes the live AVX512 layout rather than treating it as ATen int4pack. The temporary decode can widen for range safety and does not restore or overwrite the checkpoint layout.

The transformed AWQ class preserves exact FP32 scales and bias across module device/dtype moves instead of rounding those operands through BF16/FP16. Its cache-clear hook restores the checkpoint snapshot when present, or re-establishes FP32 affine operands for a live transformed layer without one. The fused operator still requires BF16 activations. Projection fusion uses the concatenated int4pack operands and suppresses checkpoint restoration while binding source views; the combined executor discards the first source's inherited snapshot rather than shrinking back to that source's width.

#### Native INT8 and the retired AWQ expansion

`TorchInt8Linear` is an **8-bit-only**, CPU, explicit-only backend. `post_init()` centers each source GPTQ group's codes into signed INT8 while preserving that group's original scale and zero offset for `_weight_int8pack_mm`. It rejects raw packing and training. It is not a path for persistent INT4-to-INT8 expansion.

Cold source dequantization crops decoded input rows to the logical `in_features` before looking up group scales and zeros. For example, a 17-channel input stored as 20 packed rows decodes only its 17 real channels. Explicit dequantization after dropping the derived runtime layout, including after a dtype/device apply, therefore handles a partial final packing word consistently with the initialized runtime view. Buffers that decode fewer than `in_features` rows raise instead of silently truncating the model width.

Native INT8 initialization and cold dequantization both crop unpacked `qzeros` to `out_features` before applying group scales and zero offsets. For example, a five-output projection can store eight zero-point lanes in two INT32 words. The extra three lanes are padding. This applies to both symmetric and asymmetric 8-bit GPTQ checkpoints. [INT8 source and runtime decode](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/torch_int8.py)

After `post_init()`, the backend releases the original `qweight` buffer after verifying that the derived layout exactly reproduces the checkpoint words, one tile of output columns at a time. This bounds the widened INT32 scratch used for verification. A mismatch or reconstruction error retains the source. `qzeros`, `scales`, and `g_idx` remain checkpoint buffers. `state_dict()` and the export path assemble the original `qweight` from the same column tiles as needed, and strict loading restores the source slot before installing new weights. The derived INT8 buffers are non-persistent. Forward restores activation ordering as needed and accumulates group results in FP32 before adding bias and casting to the input dtype. Symmetric groups use native INT8 reductions; asymmetric groups apply their zero points before reduction. Source signatures refresh the layout after versioned edits, replacement, state load, and moves; call `clear_weight_cache()` for in-place edits to unversioned inference tensors. Cold rebuilds are serialized while unchanged forwards reuse the layout. See the [INT8 checkpoint lifecycle](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/torch-int8-checkpoint-lifecycle.md).

Compiled, unfused INT8 projections use the live checkpoint scales and applicable zero points, so affine edits are visible without recompiling. A strict state load repacks an already initialized projection before the next compiled forward. This does not make arbitrary in-place writes to packed codes traceable.

Each nonempty native INT8 group is padded to its own multiple of **8**, with zero padding in the matching activation columns. Groups with the same aligned width keep the dense runtime layout. Unequal widths use a flat `int8_weight_gnk` buffer indexed by `int8_group_offsets`; empty groups need no panel or kernel launch. This reduces runtime storage for ragged groups without changing checkpoint shapes. Native projection fusion requires the dense layout and matching group and input-permutation contracts; projections using the flat layout remain separate.

`TorchInt8AwqLinear` is a retired compatibility class. It has priority zero and `SUPPORTS_RAW_PACKING=False`; construction and validation raise a migration error explaining that persistent AWQ INT4-to-INT8 expansion is disabled. Its continued presence in the enum is not runtime support.

#### Lookahead

`qlinear/lookahead.py` retains `configure_lookahead_chain()` and `configure_default_lookahead()` for compatibility. They route through deprecated lookahead controls; dense lookahead is disabled with a warning, and no dense weight chain is retained. Do not document these helpers as a current inference acceleration feature.

### BitBLAS and target detection

`bitblas.py` and `bitblas_awq.py` create BitBLAS operators and transform packed weights/scales/zeros into the runtime layout. The GPTQ class is `BitblasLinear`; the module also exposes a compatibility `BitBLASLinear` spelling used by utilities. Declared bits are 2/4/8 for GPTQ and 4 for AWQ. The module sets `MINIMUM_BITBLAS_VERSION = "0.1.0.post1"`.

These declarations describe the retained implementation. The `bitblas` extra was withdrawn because BitBLAS 0.1.0.post1 needs CUDA 12's `libnvrtc.so.12`. See [BitBLAS troubleshooting](Troubleshooting-and-FAQ#bitblas-importjittuning-fails-or-appears-to-hang) if the dependency probe fails.

`bitblas_target_detector.py` obtains NVIDIA target tags from TVM, fuzzy-matches the GPU model with threshold 25, verifies target architecture compatibility, and falls back to `"cuda"` when appropriate. OEM model names `pg506-230` and `pg506-232` map to `NVIDIA A100`. The main module includes an SM90 target fallback limit for compatibility; target-string fallback is not independent validation that generated code supports every later device.

GPTQ BitBLAS target detection passes `torch.cuda.current_device()` as a logical CUDA index. Device-SMI resolves that index through `CUDA_VISIBLE_DEVICES`; the detector no longer parses its first entry as an integer physical device ID. Reordered visibility lists, GPU UUIDs, and MIG identifiers therefore reach the logical-device resolver.

`utils/bitblas.py` distinguishes already-serialized BITBLAS from GPTQ-to-BitBLAS repacking. With `KernelConfig.bitblas_enable_tuning=None` (default), tuning runs for serialized checkpoints and stays off during repacking. Pass `runtime=RuntimeConfig(bitblas_enable_tuning=True)` to enable tuning for repacks or use `False` to skip tuning on all loads. For the documented BitBLAS version, BF16 is an interface dtype with FP16 operator execution and boundary casting because the bundled low-bit BF16 code generation fails; accumulation remains FP32. Do not promise native BF16 compute from the support dtype list alone.

### GGUF family

When autograd is enabled and the activation or bias needs gradients, `GGUFTritonKernel` uses the differentiable Torch parent rather than a raw no-backward Triton launch. Its declared inference-only training policy is unchanged. BitsAndBytes' optional four-bit Triton path similarly defers input-gradient calls to the vendor implementation.

GGUF stores typed GGML quantization blocks, not generic GPTQ groups. `GGUFTorchLinear` reads native packed GGUF buffers and selects fused/tiled or current-call decoding paths according to qtype and workload. `GGUFTritonKernel` supports its own subset of qtypes and executes with FP16 work inputs before restoring the interface dtype. `GGUFCppKernel` uses the ggml CPU bridge with a Torch CPU alternative where its dispatch permits; `GGUFCudaKernel` keeps native packed buffers and caches CUDA execution plans.

The CPU bridge defaults to native matmul for supported layouts without benchmarking it against floating-activation Torch; execution failures fall back to Torch for that rows/dtype/qtype key. Native ggml may quantize activations to Q8, so this is a numerical policy. Its CPU weight path can wrap aligned contiguous packed UINT8 storage, with a copied-buffer fallback; initialization aligns unaligned checkpoint views once. CUDA plans share one packed ggml weight allocation per layer's current device/weight identity and one activation/output/intermediate scratch arena per device across all layers and row counts. Arena growth invalidates stale plan generations; it does not upload another packed weight for each batch size. The arena is freed when the last live native GGUF CUDA weight on that device is released. See [GGUF runtime details](GGUF#native-ggml-simd-and-the-activation-q8-caveat).

Native QQQ eager and compiled calls allocate their own INT32 reduction scratch with `torch.empty` and return it to the Torch caching allocator after use. No process-wide device/stream cache retains it after the model is released. Each forward also allocates fresh zeroed split-K locks rather than using the registered compatibility `workspace` buffer, preventing shared-counter corruption between overlapping calls on one module. See [QQQ storage and scratch](QQQ#formatqqq-storage-and-packing).

`QQQ_TORCH` can run a fused packed Triton W4A8 GEMM on NVIDIA Ada and Blackwell and AMD RDNA4 for eligible FP16/BF16 calls in eager mode and under `torch.compile`. Compiled calls reuse cached packed INT4 weights and scales or build them inside the graph on a cold trace. Launch tiles depend on row count, GPU family, and, on RDNA4, whether weights are grouped. Other calls use the portable routes, which keep expanded operands temporary. See [QQQ backend dispatch](QQQ#kernelbackend-reference).

| Class | Important execution boundary |
| --- | --- |
| `GGUFTorchLinear` | Broad logical bit declaration is not a blanket qtype guarantee; inspect qtype-specific implementation. |
| `GGUFTritonKernel` | Declares logical bits 1/4/5/6 and CUDA; requires Triton and its free-threaded-Python version gate. |
| `GGUFCppKernel` | Requires the bridge's CPU availability; CPU input required. |
| `GGUFCudaKernel` | Requires the bridge's CUDA availability and CUDA input; reuses compatible native matmul plans. Rejects `Q8_1`, `Q8_K`, `TQ1_0`, and `TQ2_0` at construction and before native graph creation; use `GGUF_TORCH`. AUTO can retry after construction-time rejection. CPU native execution still supports the ternary pair. |

The model loader imposes additional native Q1_0/Q2_0 restrictions described in [Inference Backends](Inference-Backends). These local kernel descriptions do not apply to the dense Q1_0 FAST import path: in `from_pretrained()` with no quantization configuration, native Q1_0 AUTO resolves to FAST and can bypass local packed execution entirely. LOW_MEMORY uses the quantized-loading redirection instead. Plan or byte-buffer caching is different from retaining decoded dense weights. See [GGUF](GGUF) for the format itself.

### FP8, FP4, and W4A activation families

[`NVFP4Linear`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/nvfp4.py) packs and runs GPT-QModel's `FORMAT.NVFP4` weights. Input width must be divisible by 16, with no output-width alignment requirement. On CUDA or ROCm with Triton, eligible FP16/BF16 calls decode each weight tile inside the fused W4A16 GEMM with FP32 accumulation by default. The portable path decodes output-channel tiles for Torch matmul. With FP64 bias, both paths compute the product and add bias in FP64 before rounding to the input dtype. The kernel declares compile level `EAGER` and disables graph capture. See [NVFP4 weight-only inference](FP8-and-NVFP4#nvfp4-weight-only-inference).

#### Weight-format FP8 and FP4

`TorchFP8Linear` defaults to weight-only W8A16 (`activation_quant_method="none"`). Eligible CUDA row/tensor layouts apply scales in the FP32 output epilogue. Eligible block layouts on NVIDIA CUDA use a fused small-row product or a single-pass Triton decode before matmul. Both optimized block routes check the decoded-weight bound against the FP16 or BF16 finite maximum before narrowing. Unsafe ranges and autocast use FP32 decode and matmul before the final cast. W8A8 requires a layer-level `"per_token"` opt-in, eligible tensor/row scales, and a positive `_scaled_mm` row-scale verdict for the GPU and output dtype. By default GPT-QModel probes the device. `KernelConfig.fp8_scaled_mm=True` accepts row scaling without probing and `False` selects W8A16. If the inverse-scale reciprocal overflows FP32, the eligible W8A8 path keeps per-token quantization and applies scales and bias in FP64. Biased ROCm layers use W8A16. A failed production `_scaled_mm` call disables that path for the module until reset. Compiled CPU execution has an eager fallback. [FP8 runtime dispatch](FP8-and-NVFP4#fp8-weight-implementation)

`TorchFP4Linear` holds NVFP4-packed checkpoint weights and constructs a TorchAO `NVFP4Tensor` view for native execution. CPU execution decodes the live FP4 buffers for the current `F.linear`. This helper has no independent BACKEND enum member and should not be confused with W4A, which starts from **GPTQ INT4 weights** and quantizes activations.

For FP16/BF16 input, a stored wider bias that cannot narrow exactly selects a call-local decoded matmul and bias addition in FP32 (FP64 for FP64 bias), including on NVIDIA where it bypasses TorchAO. Exactly representable bias can keep the native route. See [FP4 bias precision](FP8-and-NVFP4#torchfp4linear-and-native-nvfp4-weights).

#### W4A kernels and constraints

`W4AFP8Linear` and `W4ANVFP4Linear` both have zero AUTO priority. They require explicit/activation-policy-directed selection, GPTQ/GPTQ_V2 INT4, group size 128, `desc_act=False`, symmetry, int32 packing, input width divisible by 128, output width divisible by 32, and no adapters. The centered-code path checks contiguous groups and zero point 8 after the appropriate GPTQ zero-format interpretation.

Both are NVIDIA-only. Shared validation and direct FP8 GEMM/INT4 packing/NVFP4 packing entry points reject ROCm before compiling NVIDIA MMA/PTX operations. FP8 weights being representable on AMD does not make this W4A activation runtime portable. Load the native GPTQ checkpoint on ROCm with `BACKEND.GPTQ_TORCH` and without a W4A activation policy instead.

| Implementation | Role |
| --- | --- |
| `w4a_floatx.py` | `W4AFP8Linear`: FP8 hardware floor `(8, 9)`; constructs an E4M3 runtime operand from centered INT4 codes; calls group-aware FP8 execution. |
| `w4a_triton.py` | Per-token FP8 packing, E4M3 rounding, grouped FP8 GEMM, and prepacked activation consumption. Launches bind to the operand device. The Gluon pieces import lazily, so the module loads on any Triton build; `fp8_linear_prepacked` raises `native_fp8_gemm_error()` when `mma_v2` is absent (first shipped in Triton 3.6.0). |
| `w4a_nvfp4.py` | `W4ANVFP4Linear`: floor `(12, 1)`; native FP4/FP8 operands, integer-plane encoding, scale swizzling, block-scaled GEMM, and mixed FP8 consumers. Pure NVFP4 needs no Gluon; the mixed FP8 consumer calls `fp8_linear_prepacked` and reports the Triton 3.6.0 floor at run time. |
| `w4a_nvfp4_triton.py` | NVFP4 pack/swizzle/decode, supported recipe variants, and exact low/high INT4-plane accumulation with GPTQ group scales. |
| `w4a_activation.py` | Immutable `W4AActivation` carrier: mode, packed codes, scales, logical shape, model dtype, optional global/token scales, recipe, rotation flag, and exact-reference tensor. |
| `w4a_boundary.py` | Producer-boundary policy, mixed MLP precision policy, scale completeness checks, and `NVFP4BoundaryQuantizer`. |
| `w4a_llama_replay.py` | Installation/removal of quantization replay hooks; reference QDQ and precision matching for the operands that deployed consumers actually see. |
| `w4a_llama_stream.py` | Encoded stream installation on complete selected Llama decoder layers, residual/norm/attention/MLP boundaries, head transition, and data-parallel rebinding. |

`W4AActivation.to()` moves codes and all scale/reference tensors together. `decode()` reconstructs the quantized hardware operand; `exact()` returns the source compute-dtype reference when present. Residual arithmetic, norms, and the unquantized head must not accidentally consume only a low-bit approximation when the stream policy requires the reference value. Packing scales independently of their codes, or dropping `token_scale`, changes semantics.

NVFP4 boundary scales must be finite positive FP32 values and match the exact expected producer key set. Runtime copies use INT32 bit buffers to survive model dtype conversion without rounding the FP32 calibration scalar. Replay, producer calibration, and runtime installation must use the same mixed-precision policy. The Llama helpers are model-structure-specific, not universal hooks for arbitrary architectures.

**Weight-storage lifetime:** `W4AFP8Linear` and NVFP4's mixed FP8 attention lane materialize E4M3 weights per forward through `fp8_weight_operand()`; neither retains an expanded `_weight_e4m3` plane. NVFP4 retains its two packed E2M1 planes in `_weight_both` (together 1 byte per logical weight) and `_unit_weight_scales`, in addition to native GPTQ checkpoint buffers. Its native-weight token check requires `post_init()` rebuilding after observable changes rather than accepting stale packed planes. `persistent=False` excludes those packed buffers from the state dict, not runtime memory. Account for retained packed operands and temporary expanded scratch rather than estimating resident memory from checkpoint INT4 bytes alone.

### AWQ native and portable families

AWQ GEMM, GEMV, GEMV_FAST, and LLM_AWQ are different packing contracts. The model loader, class declaration, and native entry point must agree.

| Family | Runtime behavior |
| --- | --- |
| `AwqGEMMLinear` | Native CUDA extension; rejects ROCm in validation. Its forward handles device/dtype/contiguity checks. The autograd wrapper uses dense-current-call matmul from 640 flattened rows with `fp32_accum=True`, or above 1024 rows regardless. Biased native calls and the dense branch keep output in FP32 through bias addition, then cast once. |
| `AwqGEMMTritonLinear` | AWQ GEMM via Triton; checks versions and packed tensor co-location, supports FP16 and BF16 activations with FP16/BF16/FP32 scales. Select BF16 explicitly. |
| `AwqGEMVLinear` | CUDA-only GEMV layout; uses the GEMMv2 forward for more than 8 flattened rows, otherwise GEMV. |
| `AwqGEMVTorchLinear` | CPU reader of the same GEMV layout under `AWQ_TORCH`; priority zero with a CPU-only AUTO fallback. FP32 reconstruction/matmul is call-local, with bias before output conversion. Output width must be divisible by 64; does not read fast/LLM layouts. |
| `AwqGEMVTritonLinear` | Explicit-only Linux CUDA/ROCm reader of the same GEMV layout, with FP16 work inputs, FP32 output/bias addition for biased calls, then a cast back to input dtype before adapter processing. Gradient-requiring input/bias calls use temporary differentiable dequantization/matmul. No persistent dense weights. Output width must be divisible by 8 and normalized group size must be 64 or 128; AUTO does not opt into it. |
| `AwqGEMVFastLinear` / `LLMAwqLinear` | Fast GEMV and legacy LLM_AWQ layouts; runtime zero/scales preparation is layout-specific. AUTO resolves inferred dtypes to FP16 for GEMV, GEMV_FAST, and LLM_AWQ before calibration/loading; explicit incompatible dtypes raise. Explicit backends use their declared dtype contract. |
| `AwqTorchLinear` | Portable packed GEMM fallback, including bit widths outside the native INT4 kernels' declarations. |
| AWQ Marlin/Machete/Swordfish/ExLlama/BitBLAS | Repacking/adaptation classes described above; not new AWQ quantizers. |
| AWQ fused/ATen/AVX512 | CPU/XPU ABI adapters where their declarations/operators permit. |

The native AWQ GEMM/GEMV/GEMV_FAST/LLM_AWQ classes require NVIDIA CUDA. On ROCm, GEMM can use portable Torch or Triton, ordinary GEMV uses explicit `AWQ_GEMV_TRITON`, and GEMV_FAST/LLM_AWQ use their layout-specific `AWQ_TORCH` readers under AUTO or explicit selection. CPU and ROCm pack GEMV_FAST/LLM_AWQ with those same portable classes. See [AWQ layout and backend selection](AWQ#awq-inference-kernels).

Native AWQ GEMV and GEMV_FAST/LLM_AWQ keep split-K partials in FP32. Biased calls request an FP32 kernel result for both decode and prefill, add the stored bias, and cast once to the activation dtype. This does not change their FP16 work operands or checkpoint layouts. See [AWQ GEMV, GEMV_FAST, and LLM-AWQ](AWQ#gemv-gemv_fast-and-llm-awq).

Portable `AwqTorchLinear` preserves source scales/bias dtypes during packing and initialization, and the loader restores these buffers from the checkpoint. Forward uses temporary compute-dtype scales and a bias moved without narrowing; `matmul_fp32_reduce()` keeps a wider or incomparable-dtype stored bias wide through the epilogue. Repeated forwards at the module's fixed activation dtype do not overwrite checkpoint precision. The shared helper also dequantizes directly in FP32 for Paro's FP32 dense fallback instead of passing through FP16. Dense weights remain call-local. See [Torch AWQ precision](AWQ#portable-torch-and-fused-cpuxpu-paths) and the [source flow](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/awq-runtime-dtype-precision.md).

Native GEMM validates output widths divisible by 64 and groups `-1`, 32, 64 or 128 (`-1` is normalized to the input width for the native check). GEMV_FAST/LLM_AWQ linear classes require group size 128 and input and output widths divisible by 128. The native entries validate their tensor arguments before launch. Decode uses the current PyTorch CUDA stream, and a zero-row prefill returns an empty output. [GEMV_FAST runtime](AWQ#gemv-gemv_fast-and-llm-awq)

<a id="qqq-vptq-paroquant-and-bitsandbytes"></a>
### QQQ, VPTQ, Paro, and bitsandbytes

| Family | Representation and execution |
| --- | --- |
| QQQ | `QQQLinear` uses QQQ-packed B, group/channel scales, dynamic activation quantization, and native multiply. It declares 4-bit symmetric weights, no activation ordering, group size -1 or 128, feature widths divisible by 64, and no training. `QQQTorchLinear` uses the same QQQ format with portable execution. Native availability/capability validation still applies; on ROCm the native kernel is rejected up front and AUTO selects `QQQTorchLinear`. |
| VPTQ | `VPTQLinear` stores vector codebooks/packed indices plus configured residual/outlier state; portable Torch [decodes output-row tiles](VPTQ#shared-contract-and-portable-torch) for eligible projections with 1–16 flattened input rows and reconstructs the full weight for larger batches. `VPTQCudaLinear` uses a fused native path for eligible row counts/dtypes and checks that activation/indices/codebooks share an NVIDIA CUDA device; other work follows its fallback path. Registry loading, availability checks, and prewarming reject ROCm/CPU before JIT build; use `VPTQ_TORCH` there. This is not scalar GPTQ packing. |
| Paro | `ParoLinear` stores packed affine codes plus pairwise rotation/scaling metadata. It rotates inputs before quantized matmul and retains separate adapter semantics. `PARO_CUDA` covers device-dependent native, Torch and CPU paths. On ROCm, AUTO ranks `ParoTritonLinear` ahead of the portable dense fallback when the Triton kernel passes validation. |
| bitsandbytes | `BitsAndBytesLinear` represents NF4/FP4 codes plus QuantState or INT8 state, with CPU/CUDA-facing (including HIP) declarations. Eligible RDNA4 four-bit calls use fused packed Triton at M >= 16 with FP16/BF16 compute; Ada keeps vendor CUDA unless `KernelConfig.bitsandbytes_triton=True` enables A/B use. Smaller/unsupported calls and INT8 keep the existing paths. Native/packed CPU and current-call fallback logic remain; see `bitsandbytes_triton.py` for gates. |

Use [QQQ](QQQ), [VPTQ](VPTQ), [Paro](ParoQuant), and [BitsAndBytes](BitsAndBytes) for quantization-specific configuration and checkpoint details.

VPTQ stores linear bias in FP32 independently of centroid dtype. The packed CUDA kernel adds it before rounding the output. Packed row limits depend on geometry, dtype, and device. See [VPTQ CUDA dispatch](VPTQ#cuda-dispatch).

### LLVQ shell decoding

`LLVQLinear` keeps the `llvq` shell codes packed between calls. On CPU, NVIDIA CUDA, and AMD ROCm it rotates and scales the inputs, reconstructs the weight tiles for the current multiplication, and returns the input dtype. On NVIDIA CUDA and AMD ROCm, Triton reconstructs the 24 lattice coordinates within each code. The portable Torch codec handles CPU inputs and GPUs without Triton. Torch handles the linear product and the rotated tail on all three platforms. [LLVQ checkpoint and inference](LLVQ#checkpoint-and-inference)

`LLVQLinear` declares `COMPILE_LEVEL.DYNAMO` on NVIDIA CUDA and `COMPILE_LEVEL.EAGER` on CPU. The CUDA forward traces with `torch.compile(fullgraph=True, backend="eager")` on Torch 2.15. The first CUDA forward copies shell tables from CPU, so eager CUDA graph capture is disabled. Static-cache generation stays eager. [Compile matrix](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/kernel-compile-matrix.md)

### NF12 lossless BF16 encoding

`NF12MlxQuantLinear` transfers canonical packed bytes and escape metadata into `MlxNF12Linear`. Metal shaders compile at runtime through `mx.fast.metal_kernel` without Xcode. Eligible FP16 and BF16 prefill uses Metal TensorOps on macOS 27 or later with an Apple10-family GPU. Selected narrow FP32 router projections use register SIMD matrix multiply. Other calls use SIMD dot products at 1–4 flattened rows, register SIMD matrix multiply at 5–16, or temporary sliced decode and MLX `addmm` above 16. The layer retains packed weights, requires K divisible by 64 and N divisible by 16, and returns the input activation dtype. See [MLX native inference](MLX-Apple-Silicon#native-macaq-and-nf12-inference).

`qlinear/nf12.py` declares `bits=[12]`, K divisible by 64, N divisible by 16, no automatic padding, sharding enabled, training disabled, and FP16/BF16/FP32 activations. Only BF16 activations enter the optional native paths. The CUDA loader delegates to the wheel's lightweight `gptqmodel_nfx.nf12` package, reuses a complete registered operator set, or loads/builds vendored libraries with CUDA 13.0+, CMake 3.26+, Ninja, and SM80+ visible GPUs. The lightweight API adds packed linear, embedding, MoE, and FP32-output projections; it is NVIDIA-only, not a portable/HIP entry point. RDNA4 uses a separate HIP build for gfx1200/gfx1201/gfx1250; other device declarations do not imply native support. Torch fallback decodes only for the current multiplication. FP16 or narrowing-autocast fallback keeps BF16 weights and the epilogue wide instead of converting weights to FP16; no dense weights persist. See [NF12](NF12) for the API, configuration, checkpoint geometry, cache location, dispatch, and validation flags.

The HIP wrapper flattens a contiguous copy of strided/higher-rank activations and restores the caller's leading dimensions. Its small-M route handles up to 15 rows; WMMA handles eligible 16–256-row calls on gfx1200/gfx1201, not gfx1250. Split-K adds bias once after FP32 partial reduction. The documented validated stack is ROCm SDK 10.1.0 with HIP 7.16.26385, not a minimum-version declaration. Native geometry/workspace/routing checks and expanded WMMA launch bounds do not change checkpoint bytes or expose the compiled MoE helpers through the registered Torch API.

The separate source-storage policy `auto_dtype_cast="auto_nf12"` (default) can use NF12 during quantization forwards without selecting NF12 as the output method. Its eligible linear sources use canonical packed bytes; selected embeddings use native row-major packing and lookup on NVIDIA SM80+ or supported RDNA4 HIP. Canonical HIP embedding lookup is also exposed. Current-call FP32 reconstruction can use fused widening decode, and GPTQ + EoRA can fuse decode/subtract before releasing its packed source. The removed `experimental_rowmajor` Python module is not the production API. See [automatic source storage](NF12#automatic-nf12-source-storage-during-quantization) and [row-major embedding helpers](NF12#row-major-embedding-layout).

### MACaQ packed kernels

`qlinear/macaq.py` defines `MacaqLinear` (`MACAQ_TORCH`) and `MacaqTritonLinear` (`MACAQ_TRITON`) for `FORMAT.MXFP4_MACAQ` and transform-free `FORMAT.MXFP4` with `METHOD.MACAQ`. Both declare FP16/BF16/FP32, fixed 4-bit weights, sharding, no training or auto-padding, K divisible by 32 (and runtime `had_block`), and unrestricted N. Torch supports all declared device families; Triton admits NVIDIA CUDA and ROCm gfx1201 after selected-device validation. The Triton W4A4 path consumes packed E2M1 operands; fallback reconstructs weights only for the current call. `rotation="none"` omits `BH`; `pre_mode="none"` omits `pre_scale`. W4A16 skips disabled activation passes, while Triton W4A4 can use a temporary identity transform for its fused pack. `MacaqMlxQuantLinear` transfers transform-free W4A16 to stock MLX `QuantizedLinear`; other MACaQ layers use `MlxMACaQLinear`. See [MACaQ](MACaQ).

### MLX checkpoint holders and executable modules

`qlinear/mlx.py` declares method/format-specific Torch checkpoint holders with priority zero and MPS device declarations. The packed converter turns eligible holders into executable MLX modules and also handles EXL3-specific conversion. The public loader has a separate format allowlist.

| Source | Executable MLX implementation |
| --- | --- |
| `mlx_gptq.py` | `MlxGPTQLinear`, `MlxGPTQGroup16Linear`; packed affine/group-16 execution and output cast to input dtype. |
| `mlx_awq.py` | `MlxAWQLinear`, `MlxAWQGroup16Linear`; AWQ affine/group-16 execution. |
| `mlx_group16.py` | `MlxGroup16Linear`; exact alternating half-group scales through two group-32 affine matmuls; validates input alignment and supported affine bits. |
| `mlx_exl3.py` | `MlxEXL3Linear` uses packed trellis execution and block Hadamard transforms. Q4NX and R4NX use packed GEMV through 32 flattened rows and byte-table decode for MLX matmul above that. [EXL3 rates, shapes, and prefill limits](EXL3#mlx-quantization-and-inference-components) |
| `mlx_fitq.py` | `MlxFITQLinear` uses packed GEMV through 8 rows and temporary tile decode followed by MLX matmul for larger calls. [FITQ Metal requirements](MLX-Apple-Silicon#native-fitq-inference) |
| `mlx_cptc.py` | Direct-packed `MlxCPTCLinear` uses packed GEMV through 8 flattened rows, or through 16 when the output width is at least twice the input width. Larger calls decode weights for MLX matmul. YAQA decodes the rotated weight for matmul and applies signed Hadamard transforms on input and output. [CPTC dispatch and loader boundary](MLX-Apple-Silicon#cptc-metal-kernels) |
| `mlx_llvq.py`, `mlx_tetra.py` | `MlxLLVQLinear` and `MlxTetraLinear` use packed GEMV through 8 flattened rows, or through 16 when the output width is at least twice the input width. Larger calls decode weights for MLX matmul. [Apple Silicon lattice kernels](MLX-Apple-Silicon#llvq-and-tetra-metal-kernels) |
| `mlx_nvfp4.py` | `MlxNVFP4Linear` uses native NVFP4 matmul. Its fallback uses packed GEMV for short calls and decodes temporary weights in one pass or in tiles for prefill. [NVFP4 Metal dispatch](MLX-Apple-Silicon#nvfp4-sinq-and-twla-metal-kernels) |
| `mlx_sinq.py` | `MlxSINQLinear` applies the input-column scale before the affine quantized matmul. |
| `mlx_twla.py` | `MlxTWLALinear` applies the configured activation transforms, then uses fused packed GEMV through 48 flattened activation rows with `group_size=-1`, or through 16 with a positive group size. Larger calls use groupwise decode and MLX matmul. |
| `mlx_vptq.py` | `MlxVPTQLinear` uses fused packed GEMV for 1–48 flattened activation rows with FP16 main centroids. Other nonempty calls reconstruct temporary weights for MLX matmul. [VPTQ loader limits](VPTQ#apple-silicon-metal-execution) |
| `mlx_tt_blockfloat.py` | `MlxTTBlockfloatLinear` and tied heads use packed in-axis GEMV with block size 16 through 48 flattened rows for `bf4_b` and 16 for `bf8_b` or `bf2_b`. Other nonempty linear calls decode temporary weights in one Metal pass for MLX matmul. `MlxTTBlockfloatEmbedding` gathers packed rows for in-axis tables. Internal converter support. [Block-float loader limits](Tenstorrent#apple-silicon-metal-execution) |
| `mlx_gguf.py` | `MlxGGUFLinear` / `MlxGGUFQ6KLinear`; affine GGUF and specialized packed Q6_K execution. |
| `mlx_paro.py` | `MlxParoLinear`; pairwise rotations before quantized matmul. |
| `mlx_qqq.py` | `MlxQQQLinear`; per-token activation and per-channel output-scale semantics. |
| `mlx_bitsandbytes.py` | `MlxBitsAndBytesLinear`; packed 4-bit / INT8 execution and exact signed-to-affine INT8 repacking helper. |

MLX execution requires the MLX-compatible model path and method-specific conversion. See [MLX and Apple Silicon](MLX-Apple-Silicon), including the [checkpoint loading limits for NVFP4, SINQ, and TWLA](MLX-Apple-Silicon#nvfp4-sinq-and-twla-metal-kernels).

### Tenstorrent kernels and native block floats

| Class / backend | Format priority | Bits / groups | Activation / packing | Device and shape contract |
| --- | --- | --- | --- | --- |
| `XLALinear` / `GPTQ_TT_XLA` | GPTQ/GPTQ_V2: 20 | 4; -1,16,32,64,128,256,512,1024 | BF16 / int32 | XLA, Linux, K/N divisible by 8, no padding; TT PJRT packed decode with FP32 matmul and bias addition when bias needs FP32 |
| `TTNNLinear` / `GPTQ_TTNN` | GPTQ/GPTQ_V2: 15 | Same | BF16 / int32 | XLA selector, native TTNN; same shape gates; explicit selection avoids PJRT initialization |
| `TTNNBlockFloat8Linear` / `GPTQ_TT_BF8` | GPTQ/GPTQ_V2: 15 | Same | BF16 / int32 input layout | Experimental native TTNN GPTQ-to-bf8 runtime conversion; avoids PJRT probes, with HiFi4 and FP32 accumulation |
| `TTBlockfloatLinear` / `TT_BLOCKFLOAT` | TT_BLOCKFLOAT: 100 | 4/8; blocks of 16 | FP16/BF16/FP32 / uint8 codes | CPU, CUDA, ROCm, XPU, NPU, MPS; K divisible by 16; out-axis storage also requires N divisible by 16; no auto-padding |

`XLALinear` keeps a checkpoint bias in FP32 when a BF16 round trip would change its values, then casts the output to BF16 after adding the bias. `TTNNLinear` uses FP32 weight decode and matmul operands if any checkpoint scale loses precision in BF16. Both use BF16 inputs and produce BF16 outputs. See [packed GPTQ on the cards](Tenstorrent#load-packed-gptq-on-the-cards).

The three GPTQ classes require symmetric weights, allow either `desc_act` value, and declare sharded loading but no training or adapters. They consume existing GPTQ words; a TTNN bf8 runtime conversion does not read native block-float checkpoint files. `TTBlockfloatLinear` declares sharded loading, no training, and LoRA adapters, but its dedicated checkpoint loader bypasses generic backend selection. These declarations do not establish a full TTNN deployment path for `TT_BLOCKFLOAT`.

Native block-float modules retain packed `codes`, `exponents`, and `code_shape`, with one exponent per 16 values. The HIP and SM80+ CUDA extensions read in-axis storage directly. On NVIDIA SM80+, Triton reads out-axis storage directly for eligible linears and tied output heads. Out-axis embedding lookup and unsupported calls use current-operation Torch dequantization. The standalone CPU `ttbfp` library is a separate build. See [Tenstorrent](Tenstorrent#cuda-rocm-and-standalone-cpu-execution) for dispatch and fallback details.

#### 🧰 Keep the standalone ttbfp helper separate

The public [ttbfp README](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_ext/ttbfp/README.md) documents standalone CPU support for **`bf8_b`, `bf4_b`, and `bf2_b`**, a Makefile build, and a Python ctypes binding. That helper is separate from package JIT extensions and from TTNN/XLA runtime integration. Its optional CUDA build is not evidence of a completed CUDA runtime qualification. Do not infer 2-bit `TTBlockfloatConfig` model support from `bf2_b` CPU helper support: the [configuration](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/quantization/config.py) permits decoder bits 4 or 8.

### Hooked modules during quantization

`gptqmodel/nn_modules/hooked_linear.py` provides `HookedLinear` plus Conv1D/Conv1d/Conv2d-compatible wrappers, `StopForward`, and legacy/tree-based replacement helpers. These intercept forwards for quantization processing and can materialize meta weights through the shell/lazy source and restore output placement. They are not entries in the inference BACKEND enum and do not replace a qlinear kernel's packing contract.

See [Model Definitions and Module Tree](Model-Definitions-and-Module-Tree), [Looper Processors](Looper-Processors), and [Memory, Offload, and Multi-GPU](Memory-Offload-and-Multi-GPU) for their place in the quantization lifecycle.

### Native C++/CUDA source map

`gptqmodel_ext/__init__.py` is only a support package; its empty `__all__` is not the runtime kernel registry. Python loaders/utilities bind the relevant extension and `torch.ops` entry points.

| Source path under `gptqmodel_ext/` | Role |
| --- | --- |
| `marlin/` | GPTQ/AWQ repack kernels; FP16/BF16 GEMM sources and Torch bindings; shared kernel/core code. |
| `machete/` | CUTLASS Machete core and PyTorch CUDA interface; generation/build driven by `utils/machete.py`. |
| `swordfish/` | Prepacked Blackwell implementation, bindings, core, and stable-libtorch support. |
| `allspark/` | CUDA W8A16 fused GEMM and N32K16 repacking, loaded by `utils/allspark.py`. |
| `allspark_hip/` | RDNA4 gfx1200/gfx1201 W8A16 WMMA GEMM and distinct HIP repacking, loaded by `utils/allspark_hip.py`. |
| `exllamav2/` | Native GPTQ/AWQ matrix creation, GEMM bindings, CUDA/CPU support code. |
| `exllamav3/` | EXL3 bindings, Hadamard, GEMM, trellis/quantization native implementation. |
| `awq/` | AWQ Torch bindings, GEMM/GEMV/fast quantization kernel sources. |
| `qqq/` | QQQ binding and quantized GEMM source. |
| `vptq/` | Native vector-quantized inference binding/kernel. |
| `paro/` | Native rotation implementation. |
| `int4_qzero_group_scaled_cpu/` | Native INT4 packing/GEMM, AVX512 implementation, QQQ CPU support, and binding code. |
| `pack_block_cpu.cpp` | Blockwise GPTQ CPU packing. |
| `floatx_cpu.cpp` | Native packed/floatx CPU support. |
| `gptq_block/` | Native GPTQ block-processing implementation used during quantization, not a selectable inference backend. |
| `hadamard/` | Hadamard transform bindings and CUDA implementation. |
| `cutlass_extensions/` | Shared CUTLASS support utilities. |

Architecture-specific source compilation requires an appropriate Torch build, compiler/toolkit, headers, and the extension's dependencies. A successful Python import cannot substitute for an exact-device capability check. Do not copy one extension's build flags into another backend merely because both use CUDA.

#### ROCm quantization BLAS is not an inference BACKEND

`utils/rocm.py::quant_blas_backend()` scopes the process-wide preferred Torch BLAS library during quantization and restores the prior selection after the last participating run exits, on a best-effort basis. The default tuning request is `"rocblas"`, translated to Torch's `"hipblas"` spelling, but the run plan decides whether a deterministic quantization pin is needed. The switch requires ROCm, the preferred-BLAS API, and an eligible current selection; an explicit different caller-selected library is preserved.

| Run-plan processor | Scoped policy |
| --- | --- |
| GPTQ, QQQ, VPTQ, MACaQ, EXL3, EoRA | Pin rocBLAS for reproducible Hessian/Gram accumulation; EoRA's input Gram and `eigh` also require this scope. |
| Paro | Pin rocBLAS for reproducible rotation-optimization GEMMs, including FP16/BF16; no Hessian is required to select this scope. |
| AWQ, RTN without a processor listed above | Retain/guard hipBLASLt for forward/replay work. |

The decision considers secondary processors too: AWQ + EoRA pins rocBLAS for the whole run, including calibration forwards that supply the adapter's Gram, instead of keeping the AWQ-only hipBLASLt policy.

Same-backend runs share the guard. Runs needing different backends wait instead of changing the process-wide selection under one another. If the 1800-second wait expires, the waiting run warns and continues on the active backend, so serial-equivalent reproducibility is no longer promised. This is not a global deterministic-algorithms guarantee; VPTQ also scopes its k-means segment reductions separately.

| `KernelConfig.rocm_quant_blas` value | Effect |
| --- | --- |
| `None` (default) | Enable the run-plan policy above when runtime checks permit. |
| `"hipblaslt"`, `"cublaslt"`, `"default"`, `"off"`, `"0"`, or an empty string | Disable this override. |
| `"rocblas"` | Resolve to the default run-plan policy. |
| Any unrecognized name | Raise `ValueError` at configuration construction instead of silently falling back. |

Values are stripped and lowercased, so `" ROCBLAS "` is accepted; a typo such as `"hipblas_lt"` is rejected.

The [ROCm default and reproducibility reference](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/rocm-default-environment.md) separates the tuning default from the per-method pin; `docs/rocm-quant-blas-backend.md` covers the original gfx950 cold-start investigation. Disabling the guard warns because Hessian reproducibility can be lost. Measurements are method/hardware-specific, not inference-backend benchmarks or proof of cross-platform bitwise equality. Changing this kernel-policy field does not make a CUDA-only Marlin, Machete, Swordfish, or AWQ GEMM extension ROCm-compatible.

### Availability and runtime-state lifecycle

CPU fused GPTQ/AWQ and Paro INT4 repacking extend checkpoint-mapping detachment to the operands retained after layout conversion: fused GPTQ `scales`/`g_idx`, fused AWQ `scales`/`bias`, and Paro `scales`/`bias`/`theta`/`pairs`/`channel_scales`. The shared helper only copies CPU storage reported as non-resizable; ordinary allocations keep identity. This avoids pinning a safetensors shard through small surviving views while keeping operand values/dtypes/order and packed-weight contracts unchanged. See [Paro CPU ownership and concurrency](ParoQuant#checkpoint-and-inference-implementation).

GPTQ `ExllamaV2Linear` has native quantized GEMM for FP16. Its BF16/FP32 extension path reconstructs transient dense weights each forward, so `auto_select_priority` lowers the effective AUTO rank to at most 1 for those requested dtypes. The static priority table above lists declarations; explicit selection is still supported and equal effective ranks keep the prior order. See [AUTO discovery and selection](Inference-Backends#discovery-and-priority-construction).

AUTO checks cached runtime availability before shape/dtype validation, including Machete; an unavailable native extension cannot pass merely because its shape fits. On ROCm, `extension.load("all")` skips CUDA-only AWQ/QQQ/Marlin entries, while explicit unsupported requests report actionable errors. RDNA4 family-wide source compilation is not runtime support for every target: AllSpark still rejects `gfx1250` because its WMMA path is not implemented.

Derived packed/native caches follow their source tensor identity/version and are invalidated on movement, state load or mutation. GGUF CUDA keeps at most eight execution plans in an LRU and closes evictions.

GPTQ ExLlamaV2 serializes the cold path that creates/rebuilds its native q-matrix under the lifecycle lock, preventing concurrent first forwards from racing native reshuffling or descriptor publication. The completed cache key includes act-order permutation tensors inserted by matrix creation, avoiding a needless rebuild on the next call. Warm validated forwards retain the fast cached route.

ExLlamaV2 GPTQ/AWQ rebuilds stale matrix handles without reshuffling already finalized packed words. This preserves outputs across explicit cache clears, moves, and projection-fusion install/removal. Raw checkpoint loads detach fused views before copying; GPTQ runtime state dictionaries carry layout metadata, while AWQ recognizes its repacked runtime shapes. After AWQ finalization, raw checkpoint `qweight` and `qzeros` must be supplied together; incomplete raw pairs raise `RuntimeError`. See the [descriptor lifecycle and native validation](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/exllamav2-descriptor-lifecycle.md).

CPU INT4 layers capture non-persistent checkpoint state before inference or fusion transforms their layout; AVX512 retains the registered bias at its checkpoint dtype and widens it to FP32 for the launch. Eligible CPU ATen/fused and AVX512 INT4 layers for GPTQ and AWQ replace the duplicate checkpoint `qweight` clone with a shape/dtype descriptor once the inverse has reconstructed the original words bit for bit for that layout in the current process. Matching layers reuse the verification rather than rebuilding the full checkpoint weight during initialization. ATen/fused and AVX512 GPTQ both undo non-identity `ret_idx` channel reordering for `desc_act` checkpoints. AVX512 AWQ rebuilds the original nibble ordering with Torch operations. Unsupported checkpoint dtypes, unknown or mismatching inverses, and XPU layouts retain the packed snapshot. Scales are not cloned when unchanged; compatible runtime zero offsets share the packed affine-metadata view. Export reconstructs checkpoint words on demand, not as a persistent dense or expanded cache. Explicit cache clears refresh metadata from the live packed tensors. Checkpoint loads, export through `get_state_dict_for_save()`, training restoration, and fusion removal restore checkpoint layout when the snapshot remains valid. ATen/fused device changes or changes to FP16/BF16 scale dtype also require reconstruction; same-device FP32 widening keeps the runtime layout. Partial state loads classify only supplied operands, preserve scales/bias-only updates in the live layout, and reject mixed or invalid layout shapes. Copy-based loads materialize inference-mode buffers as normal tensors in both checkpoint and runtime layouts, including `g_idx`, so a post-forward reload does not fail on in-place writes to inference tensors. Changed runtime-state loads make the old snapshot non-exportable until checkpoint-layout weights are reloaded. Snapshots are cloned outside inference mode and never appear in `state_dict()`. See [checkpoint export](Packing-Formats-and-Compatibility#writer-behavior-and-container-files) and [fusion storage](Projection-Fusion#storage-fallback-and-saving). No dense reconstructed weights are retained.

Source: [`docs/kernel-validation-and-cache-lifecycle.md`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/kernel-validation-and-cache-lifecycle.md) and [`docs/rocm-rdna4.md`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/rocm-rdna4.md).

CPU Torch, ATen, fused, and eligible AVX512 INT4 layers support a checkpoint-state round trip through `meta`, `to_empty(device="cpu")`, and `load_state_dict()`. The GPTQ kernels rebuild their non-persistent unpack shift tables on the move. Transformed AWQ AVX512 restores checkpoint buffer layout before reloading, and the next eligible forward repacks it. Save the checkpoint state before moving to `meta` and reload it before forwarding. See the [round-trip regression](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/tests/test_kernel_audit_regressions.py).

GGUF Triton's one-time packed-weight relayout serializes the check/copy/publication under a process-wide lock and waits for the calling CUDA/HIP stream outside graph capture before exposing the transposed `qweight` view. Concurrent cold builds therefore cannot derive persistent metadata from unfinished copied bytes; the wait is not part of steady-state forwards. This is separate from a completed cache's cross-stream readiness events. See [Triton cache ownership](GGUF#triton).

### Kernel implementation and validation checklist

1. Declare method, backend, format/priority, bit widths, groups, desc_act, symmetry, training, shards, devices/platforms, packing/activation dtypes, divisibility, and adapters accurately. A positive priority opts the kernel into AUTO.
2. Keep exact-device validation separate from process-global extension availability. Multi-GPU selection checks every target ordinal; do not freeze the current GPU's capability in an import cache.
3. Preserve checkpoint zero-point conventions and layout semantics. Validate raw packing separately from loading/repacking; do not claim pack support solely because `post_init()` can transform loaded tensors.
4. Keep weights quantized between operations. Temporary decode is allowed for the consuming operation; dense or expanded caches must not persist. Nonpersistent Torch buffers still consume memory and are not an exemption.
5. Invalidate caches/handles on state changes, placement/dtype transitions, or mutation as required. `_runtime_cache.tensor_cache_key()` covers identity/version/device/dtype/shape, but inference-mode mutation can require explicit invalidation.
6. Follow the repository's independent Torch-oracle and persistent-storage requirements for kernel/packer/math changes. Test supported FP16/BF16 paths independently, check output dtype, separate arithmetic error from output-rounding error, and include repeated forwards/mutation/lifetime cases rather than one successful call.

### Pitfalls

- Do not equate enum presence, format declaration, extension importability, or a broad logical-bit list with successful end-to-end execution.
- Do not save private runtime packed tensors under a standard checkpoint format without restoring its serialization contract.
- Do not assume a training-support declaration means the inference-native operator supplies backward; classes may dispatch differently in training.
- Do not confuse CUDA/HIP's shared Torch device namespace with binary compatibility of native CUDA kernels.
- Do not benchmark JIT compilation/repacking as steady-state GEMM, or present a declaration priority as a measured performance ranking.
- Do not estimate peak memory from on-disk weight bytes; repacking, native workspaces, scratch, activations, and temporary decode can coexist.

### Source files

- [`pyproject.toml`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/pyproject.toml)
- [`gptqmodel/models/loader.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/models/loader.py)
- [`gptqmodel/nn_modules/qlinear`](https://github.com/ModelCloud/GPTQModel/tree/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear)
- [`gptqmodel/nn_modules/qlinear/__init__.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/__init__.py)
- [`gptqmodel/nn_modules/qlinear/_runtime_cache.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/_runtime_cache.py)
- [`gptqmodel/nn_modules/qlinear/_fused_train_state.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/_fused_train_state.py)
- [`gptqmodel/utils/model.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/model.py)
- [`gptqmodel/nn_modules/triton_utils`](https://github.com/ModelCloud/GPTQModel/tree/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/triton_utils)
- [`gptqmodel/nn_modules/exllamav3.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/exllamav3.py)
- [`gptqmodel/nn_modules/exllamav3_torch.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/exllamav3_torch.py)
- [`gptqmodel/nn_modules/hooked_linear.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/hooked_linear.py)
- [`gptqmodel/utils/importer.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/importer.py)
- [`gptqmodel/utils/packing.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/packing.py)
- [`gptqmodel/utils/planar_packing.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/planar_packing.py)
- [`gptqmodel/utils/marlin.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/marlin.py)
- [`gptqmodel/utils/marlin_scratch.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/marlin_scratch.py)
- [`gptqmodel/utils/machete.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/machete.py)
- [`gptqmodel/utils/swordfish.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/swordfish.py)
- [`gptqmodel/utils/bitblas.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/bitblas.py)
- [`gptqmodel/utils/rocm.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/utils/rocm.py)
- [`gptqmodel/nn_modules/qlinear/bitblas_target_detector.py`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel/nn_modules/qlinear/bitblas_target_detector.py)
- [`gptqmodel_ext`](https://github.com/ModelCloud/GPTQModel/tree/cef22713c6af31a04abb8496cb2306f64e67479e/gptqmodel_ext)
- [`docs/marlin_scratch.md`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/marlin_scratch.md)
- [`docs/torch_fused_int4_transformations.md`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/torch_fused_int4_transformations.md)
- [`docs/rocm-quant-blas-backend.md`](https://github.com/ModelCloud/GPTQModel/blob/cef22713c6af31a04abb8496cb2306f64e67479e/docs/rocm-quant-blas-backend.md)

### See also

- [Inference Backends](Inference-Backends)
- [Packing Formats and Compatibility](Packing-Formats-and-Compatibility)
- [Developer Guide](Developer-Guide)
- [FP8 and NVFP4](FP8-and-NVFP4)
- [AWQ](AWQ)
- [EXL3](EXL3)
- [GGUF](GGUF)
- [MLX and Apple Silicon](MLX-Apple-Silicon)
- [Memory, Offload, and Multi-GPU](Memory-Offload-and-Multi-GPU)
