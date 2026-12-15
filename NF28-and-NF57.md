# NF28 and NF57: Lossless FP32 and FP64 Weight Compression

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [Overview](#overview)
- [Encode and verify a weight matrix](#encode-and-verify-a-weight-matrix)
- [Run a packed projection](#run-a-packed-projection)
- [Solve a packed triangular system](#solve-a-packed-triangular-system)
- [Run linear algebra on packed matrices](#run-linear-algebra-on-packed-matrices)
- [Inference arithmetic and storage](#inference-arithmetic-and-storage)
- [See also](#see-also)

</details>
<!-- navigation:end -->

## Overview

NF28 stores FP32 weights losslessly and NF57 stores FP64 weights losslessly. Both compress the exponent while retaining the sign and every mantissa bit. Choose the format by the original weight dtype. Encoding needs only the weight matrix and requires no calibration data.

| Format | Source and decoded dtype | Dense bits per weight | Packed bits per weight before escapes | Extra bytes per escaped group |
| --- | --- | ---: | ---: | ---: |
| NF28 | `torch.float32` | 32 | 28 | 32 |
| NF57 | `torch.float64` | 64 | 57 | 64 |

The payload sizes exclude escapes, the shared exponent base, and any container overhead. The exponent distribution determines the actual storage savings. Use [NF12](NF12) for BF16 weights.

This guide describes source revision [`d1521de1e`](https://github.com/ModelCloud/GPTQModel/tree/d1521de1e6aaa335e6fa2de06b9de8dffe8eab1f). NF28 and NF57 are available through the standalone `gptqmodel_nfx` codec and projection APIs, outside the `QuantizeConfig` and `GPTQModel.load()` model lifecycle.

## Encode and verify a weight matrix

Install [GPT-QModel](Installation-and-Quickstart) from a revision that includes NF28 and NF57. The Torch reference codec operates without building a native extension. A weight must have shape `[N, K]` with positive dimensions and `K` divisible by eight. `encode()` selects the format from the weight dtype and returns the packed tensor, escape tensor, and integer exponent base. Supply the original dtype to `decode()`.

```python
import torch
from gptqmodel_nfx import decode, encode

weight = torch.randn(32, 64, dtype=torch.float32)
packed, escapes, exp_base = encode(weight)
restored = decode(packed, escapes, exp_base, dtype=weight.dtype)
assert torch.equal(restored.view(torch.int32), weight.view(torch.int32))
```

For NF57, use `torch.float64` weights and compare the bit patterns as `torch.int64`. The round trip preserves signed zeros, subnormals, infinities, and NaN payloads. Per-format `storage_bytes(packed, escapes)` in `gptqmodel_nfx.nf28` or `gptqmodel_nfx.nf57` counts the main stream and escape table in bytes, excluding metadata. Multiply that count by eight and divide by the number of weights to get the payload bits per weight including escapes. [Codec and shape checks](https://github.com/ModelCloud/GPTQModel/blob/d1521de1e6aaa335e6fa2de06b9de8dffe8eab1f/gptqmodel_nfx/core.py) · [Escape-rate benchmark](https://github.com/ModelCloud/GPTQModel/blob/d1521de1e6aaa335e6fa2de06b9de8dffe8eab1f/scripts/bench_nfx_escape.py)

## Run a packed projection

Torch projection modules take activations of shape `[..., K]` in the weight dtype and return `[..., N]`. Pass an optional bias of shape `[N]` in that same dtype. For a Torch reference projection, use `gptqmodel_nfx.NFXLinear.from_weight(weight)`. Its forward decodes the weight for the current matmul. The native modules below retain packed weights between calls and select a kernel by device, dtype, and shape.

| Execution | Import and class | Requirements |
| --- | --- | --- |
| x86-64 CPU | `gptqmodel_nfx.cpu.NfxCpuLinear` | CPU tensors and a local C++ toolchain for the first build. Optimized paths use CPU capabilities detected at runtime. |
| NVIDIA CUDA | `gptqmodel_nfx.cuda.NfxCudaLinear` | A CUDA build of Torch, a visible NVIDIA GPU, and a CUDA toolkit with `nvcc`. |
| AMD ROCm | `gptqmodel_nfx.hip.NfxHipLinear` | A ROCm build of Torch, an RDNA4 GPU, and `hipcc`. Use Torch's `"cuda"` device spelling. |
| Apple Silicon | `gptqmodel_nfx.mlx.MlxNF28Linear` or `MlxNF57Linear` | MLX and Metal. Create the layer with `from_torch(weight)` and pass MLX activations. |

```python
import torch
from gptqmodel_nfx.cpu import NfxCpuLinear

weight = torch.randn(32, 64, dtype=torch.float64)
layer = NfxCpuLinear.from_weight(weight)
x = torch.randn(2, 64, dtype=weight.dtype)
y = layer(x)
assert torch.equal(layer.decode().view(torch.int64), weight.view(torch.int64))
torch.testing.assert_close(y, x @ weight.T)
```

The CPU, CUDA, and ROCm modules use PyTorch's JIT extension tooling for native builds. The CUDA and ROCm modules also accept `from_weight(weight, device="cuda:0")` to choose the target explicitly. [CPU implementation](https://github.com/ModelCloud/GPTQModel/blob/d1521de1e6aaa335e6fa2de06b9de8dffe8eab1f/gptqmodel_nfx/cpu.py) · [Shared GPU module](https://github.com/ModelCloud/GPTQModel/blob/d1521de1e6aaa335e6fa2de06b9de8dffe8eab1f/gptqmodel_nfx/device.py)

A cold CPU build requires a C++ compiler and Ninja. The loader can locate Ninja through `PATH` or the active Python environment. Once the CPU build has published a matching binary in the Torch extension cache, a worker using that cache can load it without either build tool. The published binary must match the runtime and native sources. [CPU cache and build checks](https://github.com/ModelCloud/GPTQModel/blob/d1521de1e6aaa335e6fa2de06b9de8dffe8eab1f/gptqmodel_nfx/cpu.py)

## Solve a packed triangular system

If the HIP build fails with an undeclared `nfx_group28_fast` or `nfx_group57_fast` in `nfx_triangular.h`, update GPT-QModel and rebuild the extension. The [HIP decoder](https://github.com/ModelCloud/GPTQModel/blob/d1521de1e6aaa335e6fa2de06b9de8dffe8eab1f/gptqmodel_ext/nfx/nfx_hip.cu) now defines both names used by the triangular solver.

`gptqmodel_nfx.triangular_solve(packed, escapes, exp_base, rhs, *, upper=False, unit_diagonal=False)` decodes the square system into GPU shared memory and solves it in one CUDA or ROCm launch. Pass contiguous packed bytes, escapes, and a dense `rhs` of shape `[n, m]` on the same device. The right-hand-side dtype selects the codec and is also the output dtype. [API](https://github.com/ModelCloud/GPTQModel/blob/d1521de1e6aaa335e6fa2de06b9de8dffe8eab1f/gptqmodel_nfx/__init__.py) · [Native input checks](https://github.com/ModelCloud/GPTQModel/blob/d1521de1e6aaa335e6fa2de06b9de8dffe8eab1f/gptqmodel_ext/nfx/nfx_triangular.h)

| Codec | Right-hand-side dtype | Square system size for the fused solve | Solve arithmetic |
| --- | --- | --- | --- |
| NF28 | `torch.float32` | 8, 16, 24, or 32 rows | FP32 |
| NF57 | `torch.float64` | 8, 16, 24, or 32 rows | FP64 |
| NF12 | `torch.bfloat16` | 64 rows | FP32, rounded once to BF16 |

Use `gptqmodel.utils.triangular.solve_triangular_nfx()` for automatic fallback with the same arguments. When the fused path is unavailable or bypassed for gradients or `torch.compile` tracing, the helper decodes the system and passes it to the [general triangular solver](Kernel-Backends-Reference#triangular-solves-in-quantization). The NF12 fallback widens both operands to FP32 and casts the solution back to BF16. This example runs on CPU through the fallback. [Fallback implementation](https://github.com/ModelCloud/GPTQModel/blob/d1521de1e6aaa335e6fa2de06b9de8dffe8eab1f/gptqmodel/utils/triangular.py)

```python
import torch
from gptqmodel.utils.triangular import solve_triangular_nfx
from gptqmodel_nfx import encode

system = torch.eye(16, dtype=torch.float64)
system[1, 0] = 0.5
rhs = torch.ones(16, 2, dtype=system.dtype)
packed, escapes, exp_base = encode(system)
solution = solve_triangular_nfx(packed, escapes, exp_base, rhs, unit_diagonal=True)
torch.testing.assert_close(system @ solution, rhs)
```

For BF16 inputs, obtain the three packed values from `gptqmodel_nfx.nf12.codec.encode(system)`. [NF12 Torch codec](https://github.com/ModelCloud/GPTQModel/blob/d1521de1e6aaa335e6fa2de06b9de8dffe8eab1f/gptqmodel_nfx/nf12/codec.py)

## Run linear algebra on packed matrices

Import the helper modules below from `gptqmodel_nfx` and pass `packed`, `escapes`, and `exp_base` from the canonical codec. Use `gptqmodel_nfx.encode(matrix)` for NF28 or NF57 and `gptqmodel_nfx.nf12.codec.encode(matrix)` for NF12. Pass the original dtype to each helper. `solve` infers it from its right-hand side. On Apple Silicon, eligible NF28 and NF12 calls decode the input inside the Metal kernel. Packed solves above 64 rows use a temporary device buffer for the LU factorization.

The shared Torch–MLX bridge copies host inputs into MLX-owned memory and imports compatible MPS inputs through DLPack. If the imported dtype changes, the bridge rebuilds the array from its raw host buffer with the original dtype and shape. Metal vector norms can return a zero-copy DLPack view on MPS when the kernel output has the requested dtype. CPU norm results use a Torch-owned copy. [Torch–MLX transfer](https://github.com/ModelCloud/GPTQModel/blob/d1521de1e6aaa335e6fa2de06b9de8dffe8eab1f/gptqmodel_torch/mlx_bridge.py) · [Packed norm return path](https://github.com/ModelCloud/GPTQModel/blob/d1521de1e6aaa335e6fa2de06b9de8dffe8eab1f/gptqmodel_nfx/fused_norm.py)

| Helpers | Inputs and defaults | Metal eligibility and result |
| --- | --- | --- |
| `fused_norm.vector_norm` | `ord=2` by default, with `ord=3` also supported. `dim=None` reduces the whole matrix, and `dim=-1` or `1` reduces each row. `keepdim=False` by default. | MLX with Metal, using the codec's matrix alignment. Returns the source dtype, with NF12 accumulation in FP32. [Source](https://github.com/ModelCloud/GPTQModel/blob/d1521de1e6aaa335e6fa2de06b9de8dffe8eab1f/gptqmodel_nfx/fused_norm.py) |
| `fused_cholesky.cholesky`, `fused_cholesky.cholesky_inverse` | Square symmetric positive-definite input. `upper=False` selects a lower factor by default. The inverse helper computes the full inverse from the factor using Torch. | MLX with Metal and Torch MPS. Side length must be a positive multiple of 32 for NF28 or 64 for NF12. The Metal factor and inverse are FP32. [Source](https://github.com/ModelCloud/GPTQModel/blob/d1521de1e6aaa335e6fa2de06b9de8dffe8eab1f/gptqmodel_nfx/fused_cholesky.py) |
| `fused_solve.solve`, `fused_solve.inv` | Square system with side length `n`. `solve(..., rhs, left=True)` solves `A X = rhs` with `rhs` shaped `[n, m]`. Use `left=False` to solve `X A = rhs` with `rhs` shaped `[m, n]`. | MLX with Metal for NF28 sides 64–128 divisible by 8 or NF12 sides 64 and 128. Returns the codec dtype. [Source](https://github.com/ModelCloud/GPTQModel/blob/d1521de1e6aaa335e6fa2de06b9de8dffe8eab1f/gptqmodel_nfx/fused_solve.py) |

NF57 uses dense Torch arithmetic in FP64. For NF12 and NF28, norms fall back to dense Torch when Metal is unavailable. Invalid packed matrix dimensions raise `ValueError`. Solves and inverses also fall back when a valid system is outside the fused size range. The packed Cholesky helpers fall back to dense Torch for NF28. On this revision their NF12 fallback raises `TypeError`. To factor NF12 on CPU, decode with `gptqmodel_nfx.nf12.codec.decode(packed, escapes, exp_base)`, cast the decoded matrix to FP32, and call `torch.linalg.cholesky`. [NF12 codec](https://github.com/ModelCloud/GPTQModel/blob/d1521de1e6aaa335e6fa2de06b9de8dffe8eab1f/gptqmodel_nfx/nf12/codec.py) · [Cholesky fallback](https://github.com/ModelCloud/GPTQModel/blob/d1521de1e6aaa335e6fa2de06b9de8dffe8eab1f/gptqmodel_nfx/fused_cholesky.py)

Use `gptqmodel_nfx.autotune.auto_vector_norm(matrix, packed=(packed, escapes, exp_base))` when you already hold both the dense matrix and its packed representation. For the packed path, use the norm orders and dimensions in the table above. The autotuner defaults to `ord=2`, `dim=-1`, and `keepdim=False`.

If the packed representation is omitted, the tensor is not two-dimensional, Torch MPS is unavailable, or the dense operand is smaller than 64 MiB, the helper calls `torch.linalg.vector_norm` directly. It uses the supplied packing as-is. For eligible calls it times the dense and packed paths, then caches the decision in process by row count, column count, and dtype. It selects the packed path when the dense time exceeds 1.005 times the packed time. Use `autotune.decision(n, k, dtype)` to inspect the timings and `autotune.reset()` to clear the recorded decisions. [Autotuner source](https://github.com/ModelCloud/GPTQModel/blob/d1521de1e6aaa335e6fa2de06b9de8dffe8eab1f/gptqmodel_nfx/autotune.py)

Use the direct helpers when you hold only the packed input. Metal Cholesky decodes the entire matrix into a temporary FP32 buffer in one dispatch, then calls Torch Cholesky on CPU through side length 1024 and on MPS above that. The Metal path returns a CPU factor. Budget for the dense FP32 matrix during factorization. Row-wise norms reduce each row in the Metal kernel and apply the final root there. [Cholesky factorization](https://github.com/ModelCloud/GPTQModel/blob/d1521de1e6aaa335e6fa2de06b9de8dffe8eab1f/gptqmodel_nfx/fused_cholesky.py) · [Metal row norms](https://github.com/ModelCloud/GPTQModel/blob/d1521de1e6aaa335e6fa2de06b9de8dffe8eab1f/gptqmodel_nfx/fused_norm.py)

## Inference arithmetic and storage

For `torch.func.jvp` and PyTorch forward AD with canonical packed GPU weights, `NfxDeviceLinear` uses bounded decoded panels and PyTorch linear to propagate activation tangents in the activation dtype. [Forward-mode differentiation](https://github.com/ModelCloud/GPTQModel/blob/d1521de1e6aaa335e6fa2de06b9de8dffe8eab1f/gptqmodel_ext/nfx/README.md#forward-mode-differentiation-of-canonical-gpu-weights)

When the GPU input or bias needs a reverse-mode gradient, the projection and backward reconstruct bounded weight panels from packed storage. This route also applies to small decode batches. [GPU gradients](https://github.com/ModelCloud/GPTQModel/blob/d1521de1e6aaa335e6fa2de06b9de8dffe8eab1f/gptqmodel_ext/nfx/README.md#logical-operands-and-gpu-gradients)

If a canonical packed NF28 or NF57 CUDA or HIP projection produces a nonfinite result from finite operands, the kernel recomputes that output with exact signed products and its bias, then rounds once to the output dtype. This preserves representable results when large terms cancel. [Accelerator cancellation recovery](https://github.com/ModelCloud/GPTQModel/blob/d1521de1e6aaa335e6fa2de06b9de8dffe8eab1f/gptqmodel_ext/nfx/README.md#canonical-accelerator-cancellation-after-range-overflow)

Native CPU NF28 and NF57 also retry nonfinite outputs from finite operands. The retry decodes one packed group at a time, sums products and bias using a common binary exponent, then restores the output scale. This can recover a finite result when large terms cancel. [CPU cancellation recovery](https://github.com/ModelCloud/GPTQModel/blob/d1521de1e6aaa335e6fa2de06b9de8dffe8eab1f/gptqmodel_ext/nfx/README.md#cpu-finite-cancellation-after-range-overflow)

Lossless weight decoding guarantees the original weight bits. Projection results can differ across backends and reduction orders. Compare outputs with a dtype-appropriate tolerance.

- **CUDA and ROCm.** The Torch GPU modules default to `fp32_mode="auto"` for NF28 and `fp64_mode="auto"` for NF57. Auto can select compensated or emulated arithmetic on eligible shapes. Set the corresponding mode to `"native"` to request native FP32 or FP64 arithmetic. The available paths depend on GPU architecture, shape, and the installed toolkit. [CUDA implementation](https://github.com/ModelCloud/GPTQModel/blob/d1521de1e6aaa335e6fa2de06b9de8dffe8eab1f/gptqmodel_nfx/cuda.py) · [ROCm implementation](https://github.com/ModelCloud/GPTQModel/blob/d1521de1e6aaa335e6fa2de06b9de8dffe8eab1f/gptqmodel_nfx/hip.py)
- **Apple Silicon, NF28.** Uses an FP32 Metal GEMV for a single row. Pass `gemv=True` to select GEMV for calls with up to eight rows. Other calls use MLX matmul in full FP32 mode or a three-term split GEMM in TF32 mode to retain FP32 accuracy. The shared MLX projection code sizes temporary decoded panels against a 128 MiB workspace target. [MLX implementation](https://github.com/ModelCloud/GPTQModel/blob/d1521de1e6aaa335e6fa2de06b9de8dffe8eab1f/gptqmodel_nfx/mlx.py)
- **Apple Silicon, NF57.** Uses Metal to decode the exact weight bits and defaults to MLX CPU FP64 matmul (`backend="auto"`). Passing `backend="gpu"` to the NF57 layer call uses compensated FP32-limb arithmetic in Metal before assembling the output in CPU FP64. The Metal arithmetic is approximate and inherits FP32 range limits. Use `backend="cpu"` or `emulate=False` for CPU FP64 arithmetic. [MLX implementation](https://github.com/ModelCloud/GPTQModel/blob/d1521de1e6aaa335e6fa2de06b9de8dffe8eab1f/gptqmodel_nfx/mlx.py)

The codec groups eight weights around a matrix-wide exponent base. Each group uses five bytes for signs and four-bit exponent deltas, followed by the complete mantissas. A group escapes when its exponents fall outside the window or its metadata would match the reserved escape marker. That group stores an index into a side table containing the eight original bit patterns. [Native layout, dispatch, and measured throughput](https://github.com/ModelCloud/GPTQModel/blob/d1521de1e6aaa335e6fa2de06b9de8dffe8eab1f/gptqmodel_ext/nfx/README.md)

## See also

- [NF12: lossless BF16 storage](NF12)
- [Dtypes and Formats](Dtypes-and-Formats)
- [MLX / Apple Silicon](MLX-Apple-Silicon)
