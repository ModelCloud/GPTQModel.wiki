# SINQ

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [Quantize, save, and load](#quantize-save-and-load)
- [Configuration](#configuration)
- [Checkpoint layout and compatibility](#checkpoint-layout-and-compatibility)
- [Source and further reading](#source-and-further-reading)

</details>
<!-- navigation:end -->

SINQ (Sinkhorn-normalized quantization) fits 2-, 3-, 4-, or 8-bit integer weights without calibration data. It balances the row and column scales of each weight tile before fitting an asymmetric affine grid. Use it when you have the original model weights and can deploy the resulting checkpoint through GPT-QModel.

**Use `GPTQModel.load` for SINQ checkpoints.** Plain Transformers warns about `gptqmodel_sinq` and leaves the quantized linear layers randomly initialized.

## Quantize, save, and load

```python
import torch
from gptqmodel import BACKEND, GPTQModel, SINQConfig

model = GPTQModel.load(
    "Qwen/Qwen3-0.6B",
    quantize_config=SINQConfig(device="cpu"),
    dtype=torch.bfloat16,
)
model.quantize()
model.save_quantized("Qwen3-0.6B-sinq")

quantized = GPTQModel.load(
    "Qwen3-0.6B-sinq",
    device="cpu",
    dtype=torch.bfloat16,
    backend=BACKEND.GPTQ_TORCH,
)
```

`BACKEND.AUTO` also selects `SinqLinear` for compatible SINQ checkpoints. The kernel supports BF16 and FP16 activations on CPU, NVIDIA CUDA, and AMD ROCm. It decodes a temporary weight for each forward and returns the activation dtype. Use this path for eager inference.

## Configuration

| Field | Default | Accepted values and behavior |
| --- | --- | --- |
| `bits` | `4` | `2`, `3`, `4`, or `8`. Two-bit is experimental and `SINQConfig(bits=2)` logs a warning. Prefer 4-bit for published checkpoints. Three-bit packing requires both input and output widths divisible by 32. |
| `group_size` | `64` | `-1` for the full input width, or `8`, `16`, `32`, `64`, `128`, `256`, `512`, or `1024`. A trailing partial group is fitted separately. |
| `sinkhorn_iters` | `16` | Positive integer iteration limit. The normalization keeps the best balance found for each tile. |
| `kurtosis_threshold` | `5.0` | Positive finite value or `None`. A finite kurtosis at or below the threshold passes the gate. Set `None` to apply Sinkhorn to every tile. |
| `gate_scope` | `"group"` | `"group"` checks tiles individually when the module fails the gate. `"module"` makes one decision for the entire module. |
| `tiling_mode` | `"1d"` | One tile per input-channel group. |

When the module passes the gate, both scopes apply Sinkhorn to all its tiles. If it fails and `gate_scope="group"`, the quantizer checks each input-channel tile, including any trailing partial tile. Tiles above the threshold or with non-finite kurtosis use plain asymmetric RTN and store a column multiplier of one. Set `gate_scope="module"` to restore the previous all-or-nothing behavior.

`QuantizeConfig(method="sinq", ...)` also constructs a `SINQConfig`. SINQ uses `torch.int32` packing, `sym=False`, and `desc_act=False`. It validates any supplied `mse` value before disabling MSE search. Per-module `dynamic` rules can select bits or group size and exclude modules. The Sinkhorn controls apply to the whole run. See [QuantizeConfig Reference](QuantizeConfig-Reference#sinqconfig).

## Checkpoint layout and compatibility

Each quantized linear stores GPTQ-shaped `qweight`, `qzeros`, `scales`, and `g_idx`, plus a required `sinq_scale` vector with one value per input channel. The row multiplier is folded into the stored group scales. Inference applies the column multiplier to the decoded weight before the linear reduction:

```text
effective_weight = (codes - logical_zero_points) * group_scales * sinq_scale
```

Fresh quantization writes `sinq_scale` in FP32. Loading also accepts finite, positive FP16 or BF16 vectors of the same length. Both in-memory and file-based dequantization apply the column scale when reconstructing the dense weight. With `group_size=-1`, all input channels share one affine group and the packer derives an all-zero `g_idx` if you omit it.

Saved metadata uses `quant_method: "gptqmodel_sinq"` and `"sinq"` for the method and format. The writer adds `"gptqmodel": {"load_with": "GPTQModel.load", "hf_compatible": false}` inside `config.json`'s `quantization_config` and at the top level of `quantize_config.json`. Transformers 5.23's SINQ reader expects a separate `W_q` / `meta` layout. See [Hugging Face integration](HuggingFace-Integration#gpt-qmodel-only-quant_method-names).

## Source and further reading

- [SINQ implementation guide and benchmark results](https://github.com/ModelCloud/GPTQModel/blob/2a87e13ceccd980467876479f0814061c9266047/docs/sinq.md)
- [Quantizer](https://github.com/ModelCloud/GPTQModel/blob/2a87e13ceccd980467876479f0814061c9266047/gptqmodel/quantization/sinq.py) and [Torch kernel](https://github.com/ModelCloud/GPTQModel/blob/2a87e13ceccd980467876479f0814061c9266047/gptqmodel/nn_modules/qlinear/sinq.py)
- [Packing formats and compatibility](Packing-Formats-and-Compatibility#sinq)
