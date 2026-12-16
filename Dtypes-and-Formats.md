# 🧱 Dtypes and Formats

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [🧭 Choose and understand](#-choose-and-understand)
- [🚀 Use it](#-use-it)
- [🧠 Go deeper](#-go-deeper)

</details>
<!-- navigation:end -->

Understand what a checkpoint actually stores before choosing how to run it. This guide is for readers comparing “four-bit” models, estimating storage, or diagnosing a format/backend mismatch.

**Three reading depths:** [choose and understand](#-choose-and-understand) → [inspect and use](#-use-it) → [number representations, math, and advanced details](#-go-deeper).

| Choose this guide when… | Consider another path when… |
| --- | --- |
| A model name says INT4, FP4, NF4, GGUF, or NF12 and you need to know what that means | You want to pick an optimizer: use [Choosing a Method and Dtype](Choosing-a-Method-and-Dtype) |
| You are estimating payload versus total memory | You need exact tensor names/layouts: use [Packing Formats and Compatibility](Packing-Formats-and-Compatibility) |
| You are checking whether two checkpoints are interchangeable | You already know the layout and need a loader: use [Loading and Inference](Loading-and-Inference) |

## 🧭 Choose and understand

### Five questions hidden in one model label

| Question | Example | Why it matters |
| --- | --- | --- |
| **What was the source dtype?** | BF16 source weights, or prequantized FP8/FP4 source tensors | Converting a source to BF16 can lose information before a “lossless BF16” codec runs |
| **What numeric representation is stored?** | Uniform INT4, E2M1, NF4 indices, vector-codebook indices | The same four payload bits can decode to different numbers |
| **Which method produced it?** | GPTQ, AWQ, MACaQ, VPTQ | Different optimizers may use similar bit widths but different side state and constraints |
| **Which checkpoint layout/container carries it?** | `gptq_v2` packed words in safetensors; a standalone `.gguf` file | Layout defines tensor organization; the file container is a different layer |
| **What does the backend compute with?** | Packed weights, dynamic INT8 activations, higher-precision accumulation/output | Storage dtype does not determine activation, accumulator, or output dtype |

**W4A16** describes nominal weight/activation precision, not a complete format specification. An INT32 `qweight` tensor can contain many four-bit codes; its Torch dtype is a packing word, not “32-bit weights.” A kernel may temporarily decode a bounded tile without changing the checkpoint's stored representation.

### Keep three dtypes separate

- **Source dtype:** the weights before the target conversion. Automatic NF12 source storage can reduce calibration-source storage while restoring original eligible BF16 bits before quantization.
- **Stored dtype/encoding:** packed codes plus scales, zero points, codebooks, exceptions, transforms, or adapter state. A config's `bits` field generally describes the selected family—not complete file bits per weight.
- **Activation/compute dtype:** what flows into and through the kernel. FP8 weights need not mean FP8 activations; QQQ dynamically quantizes activations to INT8; MACaQ can use `w4a4` or `w4a16`. Accumulator/output rounding remains a separate runtime contract.

See [FP8/NVFP4](FP8-and-NVFP4), [QQQ](QQQ), [MACaQ](MACaQ), and [NF12 source storage](NF12#automatic-nf12-source-storage-during-quantization) for concrete examples.

### Representation field guide

| Family | Main payload and important side state | Meaningful distinction / follow-up |
| --- | --- | --- |
| **GPTQ / GPTAQ / RTN scalar integers** | Integer codes, scales, zero-point semantics, optional group indices | GPTAQ and RTN are solver/lifecycle choices, not independent number systems; [GPTQ](GPTQ) |
| **AWQ** | Scalar integer codes with AWQ packing/scale conventions | Activation-aware solve is distinct from GEMM/GEMV serialization; [AWQ](AWQ) |
| **QQQ** | INT4 weights, grouped/channel scale hierarchy; dynamic INT8 activations at runtime | Not ordinary GPTQ INT4 with a renamed backend; [QQQ](QQQ) |
| **SINQ** | 2-, 3-, 4-, or 8-bit affine codes or NF3/NF4 indices, with an extra input-channel scale | Uses FP16 or BF16 activations and a GPT-QModel-specific checkpoint. [SINQ](SINQ) |
| **MACaQ MXFP4** | E2M1 codes, one E8M0 scale per 32 values, plus enabled transform state | `mxfp4_macaq` with transforms; `mxfp4` when both are disabled. Retain `method="macaq"`; see [MACaQ](MACaQ). |
| **EXL3** | Trellis-coded integers with per-module widths, scales and transform/layout state | Model-average target width differs from module width and physical storage; [EXL3](EXL3) |
| **CPTC** | 1–6 bits per weight in packed trellis blocks, coefficients, and a projection codebook | The default fitted BF16 codebook stores absolute levels. E2M5 alternatives use FP32 block scales or in-stream scale codes. See [CPTC](CPTC#encoding-and-checkpoint-layout). |
| **[FTQ](FTQ)** | 1–8 bits per weight in 0.125-bit steps, packed as 16 × 16 tiles | Model checkpoints also store row scales and input rotation signs. Padding rounds input width to 128-column blocks and output width to 16-row blocks. |
| **FITQ** | 2, 2.5, 3, 3.5, 4, 5, or 6 bits per weight in 16 × 16 trellis tiles | The configured rate covers the bitstream. Each output row also stores an FP16 scale, and the checkpoint stores rotation sign masks and metadata. See [FITQ](FITQ#checkpoint-layout). |
| **VPTQ** | Indices into vector centroids, optional residual centroids, scaling/state | Index bits amortized over vector length omit codebook and metadata cost; [VPTQ](VPTQ) |
| **LLVQ** | 48-bit shape–gain codes for 24-weight blocks, with row scales, gain centroids, and rotation data | The code stores a 47-bit lattice index and one gain bit. The remaining columns stay dense in the rotated basis. [LLVQ](LLVQ#checkpoint-and-inference) |
| **Tetra** | 48-bit codes for 24-weight blocks, with row scales, gain centroids, and a rotation | Partial blocks remain unquantized in the rotated basis. [Tetra](Tetra) |
| **TWLA** | Two-bit lanes for ternary weights, with group scales, shifts, and Kronecker rotation factors | The checkpoint also records the activation bit width and clipping multiplier for each packed projection. [TWLA](TWLA) |
| **Paro** | Four-bit symmetric packed weights plus learned rotation/scale side tensors | Side tensors are required to reproduce execution; [Paro](ParoQuant) |
| **FP8** | E4M3/E5M2 floating-point weight bytes with row/block/tensor scales | Exponent/mantissa semantics and scale granularity differ; not a blanket FP8 matmul guarantee; [FP8](FP8-and-NVFP4) |
| **NVFP4** | E2M1 weight nibbles, one E4M3 scale per 16 input columns, and an FP32 tensor multiplier | [NVFP4 weight-only](FP8-and-NVFP4#nvfp4-weight-only-quantization) keeps the model's activation dtype. [GPTQ W4A-NVFP4](FP8-and-NVFP4#configure-an-activation-stream) applies NVFP4 to activations with GPTQ INT4 weights. |
| **NF12** | Twelve main bits/value plus variable exponent escapes and metadata | Exact eligible BF16 recovery, not guaranteed fixed 12-bit lossy quantization; [NF12](NF12) |
| **NF28 / NF57** | 28 or 57 main bits/value plus variable exponent escapes and metadata | Bit-exact recovery of FP32 or FP64 weights through the standalone codecs and projection APIs. [NF28 and NF57](NF28-and-NF57) |
| **Tenstorrent block floats** | Shared exponent per 16 values plus signed mantissa codes | `bf8_b`, `bf4_b`, `bf2_b` are not IEEE FP8/FP4/FP2; model and standalone-helper scopes differ; [Tenstorrent](Tenstorrent) |
| **GGUF / GGML families** | Q, K, IQ, TQ and supported MXFP4/NVFP4 block layouts; each defines scales/subblocks/codebooks | GGUF is a container/family label, not one dtype; [GGUF](GGUF#ggml-types-aliases-and-storage) lists supported aliases and import/export boundaries |
| **bitsandbytes NF4 / FP4 / INT8** | Nonuniform NF4 or FP4 code indices with block maxima/nested stats; rowwise INT8 with scales | NF4 is neither NF12 nor MXFP4/NVFP4; BNB state must travel with the codes; [BitsAndBytes](BitsAndBytes) |

E8M0 scale decoding computes powers of two in FP32 regardless of PyTorch's process-wide default dtype. This preserves the finite E8M0 range when the default is FP16. The shared decoder accepts `uint8` bytes or `torch.float8_e8m0fnu` when available, and maps byte `0xFF` to NaN. See the [shared scale decoder](https://github.com/ModelCloud/GPTQModel/blob/c5081f464935696cb99124705aa3c9a03afe5397/gptqmodel/quantization/dtype.py).

### Nominal payload is not checkpoint size

For $P$ encoded weights with $b$ payload bits per weight, the payload alone is $Pb/8$ bytes. Real storage adds scales, zeros, indices, codebooks, exceptions, alignment, non-quantized tensors, configuration and container overhead. Runtime memory adds activations, KV cache, workspaces and possibly adapters.

| Example | Payload plus local block metadata | What this estimate omits |
| --- | --- | --- |
| Ideal INT4, group size 128, one FP16 scale/group | $4+16/128=4.125$ bits/weight | Zero points, group indices, padding and non-quantized tensors; not a complete GPTQ file-size claim |
| MXFP4 E2M1 + E8M0, blocks of 32 | $4+8/32=4.25$ bits/weight | MACaQ transforms, biases, alignment and other tensors |
| NVFP4 E2M1 + E4M3, blocks of 16 | $4+8/16=4.5$ bits/weight | FP32 multiplier per packed weight tensor, biases and unquantized tensors |
| GGML Q4_0, blocks of 32 | $(32\cdot4+16)/32=4.5$ bits/weight | File/container metadata, unquantized tensors, alignment |
| NF12 | Main stream is 12 bits/value; escapes add variable storage | Distribution-dependent exceptions/metadata; total can erase the nominal saving |
| Vector codebook with $C$ centroids of length $v$ | Index contribution $\log_2(C)/v$ bits/weight when $C$ is a power of two | Centroid storage, residual indices/codebooks, scales, alignment |

These are explanatory arithmetic examples, not measured model sizes or speed predictions. Compare actual saved artifacts and runtime measurements under the same workload.

## 🚀 Use it

### Inspect a checkpoint before loading its weights

**Prerequisite:** a local GPT-QModel checkpoint directory. This standard-library-only example reads metadata, not tensor payloads; missing fields are not a reason to guess a dtype. Embedded or older metadata may live in `config.json`, so use the loader and [compatibility reference](Packing-Formats-and-Compatibility) for authoritative normalization.

```python
import json
from pathlib import Path

checkpoint = Path("/path/to/checkpoint")
metadata_path = checkpoint / "quantize_config.json"
metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
for key in ("method", "quant_method", "format", "checkpoint_format",
            "bits", "group_size", "sym", "desc_act", "pack_dtype"):
    if key in metadata:
        print(f"{key}: {metadata[key]}")
```

Then match **method + format + bits/subtype + scale/group geometry + model + backend + device**. Preserve every shard, index, config and side tensor. Renaming a file or changing a JSON string does not convert a layout.

### Use a dedicated config instead of guessing from “4-bit”

These are alternative configuration examples, not a request to load multiple models at once:

```python
from gptqmodel.quantization import BitsAndBytesConfig, NF12Config

nf4_weights = BitsAndBytesConfig(bits=4, format="nf4")
lossless_bf16_storage = NF12Config()
```

Both examples use calibration-free weight conversion with distinct checkpoint layouts; see [BitsAndBytes](BitsAndBytes) and [NF12](NF12). FP8 weights are load-only; see [FP8 loading](FP8-and-NVFP4#load-and-select-a-backend) for existing checkpoints. For calibrated recipes, see [Choosing a Method and Dtype](Choosing-a-Method-and-Dtype).

### Checkpoint format versus runtime backend

`METHOD`, `FORMAT`, and `BACKEND` are separate registries. The pinned public `FORMAT` values include:

- **GPTQ-family layouts:** `gptq`, `gptq_v2`, `gptq_p`; specialized `marlin` and `bitblas` layouts also exist.
- **AWQ-family layouts:** `gemm`, `gemv`, `gemv_fast`, `llm-awq`.
- **Other families:** `qqq`, `exl3`, `vptq`, `paro`, `fp8`, `bitsandbytes`, `nf12`, `tt_blockfloat`, `gguf`, `mxfp4_macaq`.

The same spelling can appear in more than one registry without making the concepts identical. Some families have subtype fields rather than one `FORMAT` member per numeric encoding. For example, selecting NF4 uses the bitsandbytes config subtype, while `FORMAT.BITSANDBYTES` identifies the checkpoint family.

GPT-QModel defaults to safetensors checkpoints, including non-quantized tensors. To turn an eligible GPT-QModel GGUF checkpoint directory into the standalone container used by llama.cpp, use [`package(GGUFPackageConfig(...))`](GGUF#export-a-standalone-gguf-file-for-llamacpp). See the [public serialization rule](https://github.com/ModelCloud/GPTQModel/blob/c5081f464935696cb99124705aa3c9a03afe5397/.agents/skills/gptqmodel-checkpoint-serialization/SKILL.md) for safetensors defaults.

## 🧠 Go deeper

### Scalar integers and floating code grids

For an affine integer group with positive scale $s$, zero point $z$, and $b$-bit code $q$, a common convention is

$$
q=\operatorname{clip}\left(\operatorname{round}(w/s)+z,0,2^b-1\right),
\qquad \widehat w=s(q-z).
$$

The exact signed convention, zero storage, packing order and group-axis mapping are format-specific. GPTQ v1/v2 zero semantics, for instance, must be handled by the proper reader, not inferred from this generic equation. [GPTQ](GPTQ) and [Packing Formats](Packing-Formats-and-Compatibility) give the actual contracts.

Normal binary floating-point values have sign, exponent and fraction: schematically $(-1)^s2^{e-\beta}(1+f/2^m)$, with exponent bias $\beta$ and $m$ fraction bits. Subnormal, zero, infinity and NaN rules depend on the exact format; this normal-value equation is not their decoder. E4M3 and E5M2 trade precision and exponent range differently. E2M1 FP4 grids need a scale contract too. **BNB FP4, OCP MXFP4 and NVFP4 are not interchangeable** merely because each has a four-bit payload.

For block floating point, the exponent is shared rather than stored independently for every value. Tenstorrent's vendor layout and rounding differ from IEEE-like FP8 and from MXFP4; use its [defined representation and CPU example](Tenstorrent), not a guessed FP4 decoder.

### Vector quantization and exact compression

VPTQ reconstructs a vector from a centroid selected by an index, optionally adding a residual centroid. This changes the unit of quantization from a scalar to a vector, so an index-width label alone cannot predict total memory. The [VPTQ math](VPTQ) defines shapes, weighting and residual state.

NF12 instead preserves eligible BF16 bits through a compact exponent window plus escaped groups. It does not solve the scalar integer objective above. Compression depends on the exponent distribution; the [NF12 specification](https://github.com/ModelCloud/GPTQModel/blob/c5081f464935696cb99124705aa3c9a03afe5397/gptqmodel_ext/nf12/docs/SPEC.md) defines the actual tiled layout. Exact restored weights do not guarantee identical outputs across kernels with different accumulation/output rounding.

### Advanced controls and common traps

- **Refinement is not a dtype:** [GSQ](GSQ) refines/allocates supported representations; [EoRA](EoRA) is low-rank compensation with additional state.
- **Preprocessing is not a format:** [rotations/smoothing/norm tuning](Rotation-Smoothing-and-Norm-Tuning) must be admitted by the selected lifecycle and preserved where execution needs them.
- **Backend is not hardware proof:** use explicit NVIDIA CUDA and AMD ROCm declarations plus architecture gates. Triton availability alone establishes neither.
- **Fusion is not recompression:** [Projection Fusion](Projection-Fusion) changes eligible execution while preserving native packed-layout contracts.
- **Source compression is not output selection:** `auto_dtype_cast` can affect calibration-source storage without changing the final target format.
- **A valid config is not a quality result:** evaluate the reloaded model and report actual conditions.

### Public source and next steps

Scoped to [source `c5081f464`](https://github.com/ModelCloud/GPTQModel/tree/c5081f464935696cb99124705aa3c9a03afe5397). Registry/config definitions: [config.py](https://github.com/ModelCloud/GPTQModel/blob/c5081f464935696cb99124705aa3c9a03afe5397/gptqmodel/quantization/config.py). Float source dtype/decode helpers: [dtype.py](https://github.com/ModelCloud/GPTQModel/blob/c5081f464935696cb99124705aa3c9a03afe5397/gptqmodel/quantization/dtype.py). Runtime registry: [backend.py](https://github.com/ModelCloud/GPTQModel/blob/c5081f464935696cb99124705aa3c9a03afe5397/gptqmodel/utils/backend.py).

**Next:** [choose a method](Choosing-a-Method-and-Dtype), inspect [packing compatibility](Packing-Formats-and-Compatibility), or [load a checkpoint](Loading-and-Inference).
