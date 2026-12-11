# NF28 and NF57: Lossless FP32 and FP64 Weight Compression

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [Overview](#overview)
- [Encode and verify a weight matrix](#encode-and-verify-a-weight-matrix)
- [Run a packed projection](#run-a-packed-projection)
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

This guide describes source revision [`76800dcb0`](https://github.com/ModelCloud/GPTQModel/tree/76800dcb068e43aa91cc4ecf0666ddb41905b287). NF28 and NF57 are available through the standalone `gptqmodel_nfx` codec and projection APIs, outside the `QuantizeConfig` and `GPTQModel.load()` model lifecycle.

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

For NF57, use `torch.float64` weights and compare the bit patterns as `torch.int64`. The round trip preserves signed zeros, subnormals, infinities, and NaN payloads. Per-format `storage_bytes(packed, escapes)` in `gptqmodel_nfx.nf28` or `gptqmodel_nfx.nf57` counts the main stream and escape table in bytes, excluding metadata. Multiply that count by eight and divide by the number of weights to get the payload bits per weight including escapes. [Codec and shape checks](https://github.com/ModelCloud/GPTQModel/blob/76800dcb068e43aa91cc4ecf0666ddb41905b287/gptqmodel_nfx/core.py) · [Escape-rate benchmark](https://github.com/ModelCloud/GPTQModel/blob/76800dcb068e43aa91cc4ecf0666ddb41905b287/scripts/bench_nfx_escape.py)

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

The CPU, CUDA, and ROCm modules use PyTorch's JIT extension tooling for native builds. The CUDA and ROCm modules also accept `from_weight(weight, device="cuda:0")` to choose the target explicitly. [CPU implementation](https://github.com/ModelCloud/GPTQModel/blob/76800dcb068e43aa91cc4ecf0666ddb41905b287/gptqmodel_nfx/cpu.py) · [Shared GPU module](https://github.com/ModelCloud/GPTQModel/blob/76800dcb068e43aa91cc4ecf0666ddb41905b287/gptqmodel_nfx/device.py)

A cold CPU build requires a C++ compiler and Ninja. The loader can locate Ninja through `PATH` or the active Python environment. Once the CPU build has published a matching binary in the Torch extension cache, a worker using that cache can load it without either build tool. The published binary must match the runtime and native sources. [CPU cache and build checks](https://github.com/ModelCloud/GPTQModel/blob/76800dcb068e43aa91cc4ecf0666ddb41905b287/gptqmodel_nfx/cpu.py)

## Inference arithmetic and storage

Lossless weight decoding guarantees the original weight bits. Projection results can differ across backends and reduction orders. Compare outputs with a dtype-appropriate tolerance.

- **CUDA and ROCm.** The Torch GPU modules default to `fp32_mode="auto"` for NF28 and `fp64_mode="auto"` for NF57. Auto can select compensated or emulated arithmetic on eligible shapes. Set the corresponding mode to `"native"` to request native FP32 or FP64 arithmetic. The available paths depend on GPU architecture, shape, and the installed toolkit. [CUDA implementation](https://github.com/ModelCloud/GPTQModel/blob/76800dcb068e43aa91cc4ecf0666ddb41905b287/gptqmodel_nfx/cuda.py) · [ROCm implementation](https://github.com/ModelCloud/GPTQModel/blob/76800dcb068e43aa91cc4ecf0666ddb41905b287/gptqmodel_nfx/hip.py)
- **Apple Silicon.** NF28 defaults to FP32 MLX matmul when MLX is using full FP32 and uses a Metal FP32 GEMV when MLX is using TF32. NF57 uses Metal to decode the exact weight bits and defaults to MLX CPU FP64 matmul (`backend="auto"`). Passing `backend="gpu"` to the NF57 layer call uses compensated FP32-limb arithmetic in Metal before assembling the output in CPU FP64. The Metal arithmetic is approximate and inherits FP32 range limits. Use `backend="cpu"` or `emulate=False` for CPU FP64 arithmetic. [MLX implementation](https://github.com/ModelCloud/GPTQModel/blob/76800dcb068e43aa91cc4ecf0666ddb41905b287/gptqmodel_nfx/mlx.py)

The codec groups eight weights around a matrix-wide exponent base. Each group uses five bytes for signs and four-bit exponent deltas, followed by the complete mantissas. A group escapes when its exponents fall outside the window or its metadata would match the reserved escape marker. That group stores an index into a side table containing the eight original bit patterns. [Native layout, dispatch, and measured throughput](https://github.com/ModelCloud/GPTQModel/blob/76800dcb068e43aa91cc4ecf0666ddb41905b287/gptqmodel_ext/nfx/README.md)

## See also

- [NF12: lossless BF16 storage](NF12)
- [Dtypes and Formats](Dtypes-and-Formats)
- [MLX / Apple Silicon](MLX-Apple-Silicon)
