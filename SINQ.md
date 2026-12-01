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

SINQ (Sinkhorn-normalized quantization) fits low-bit weights without calibration data. It balances the row and column scales of eligible weight tiles before fitting a uniform affine grid or an NF3/NF4 codebook. Use it when you have the original weights and can deploy the checkpoint through GPT-QModel.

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
| `codebook` | `"uniform"` | `"uniform"` fits an asymmetric affine grid. `"nf4"` requires `bits=4`; `"nf3"` requires `bits=3`. |

When the module passes the gate, both scopes apply Sinkhorn to all its tiles. If it fails and `gate_scope="group"`, the quantizer checks each input-channel tile, including any trailing partial tile. Tiles above the threshold or with non-finite kurtosis use the selected codebook without Sinkhorn and store a column multiplier of one. With `codebook="uniform"`, this is plain asymmetric RTN. Set `gate_scope="module"` for one decision per module.

`QuantizeConfig(method="sinq", ...)` also constructs a `SINQConfig`. SINQ uses `torch.int32` packing, `sym=False`, and `desc_act=False`. It validates any supplied `mse` value before disabling MSE search. Per-module `dynamic` rules can set the group size or exclude modules. With the uniform grid, they can also select the bit width. Set the codebook and Sinkhorn controls on the run-level config. For example, use `SINQConfig(bits=3, codebook="nf3")` for NF3. See [QuantizeConfig Reference](QuantizeConfig-Reference#sinqconfig).

## Checkpoint layout and compatibility

Each quantized linear stores GPTQ-shaped `qweight`, `qzeros`, `scales`, and `g_idx`, plus a required `sinq_scale` vector with one value per input channel. The row multiplier is folded into the stored group scales. For the uniform grid, inference applies the column multiplier to the affine weight before the linear reduction.

```text
effective_weight = (codes - logical_zero_points) * group_scales * sinq_scale
```

With NF3 or NF4, `qweight` holds codebook indices and `qzeros` is a placeholder. The decoder looks up each index and subtracts the continuous shift from the required `sinq_zero` tensor before applying the group and column scales. Fresh checkpoints write `sinq_zero` as FP32, with one value per group and output channel. The reader also accepts finite FP16 or BF16 shifts. Saved config records `codebook` at the top level and under `meta.weight_only`. Older checkpoints without the field use the uniform grid.

Fresh quantization writes `sinq_scale` in FP32. Loading also accepts finite, positive FP16 or BF16 vectors of the same length. Both in-memory and file-based dequantization apply the column scale when reconstructing the dense weight. With `group_size=-1`, all input channels share one affine group and the packer derives an all-zero `g_idx` if you omit it.

Saved metadata uses `quant_method: "gptqmodel_sinq"` and `"sinq"` for the method and format. The writer adds `"gptqmodel": {"load_with": "GPTQModel.load", "hf_compatible": false}` inside `config.json`'s `quantization_config` and at the top level of `quantize_config.json`. Transformers 5.23's SINQ reader expects a separate `W_q` / `meta` layout. See [Hugging Face integration](HuggingFace-Integration#gpt-qmodel-only-quant_method-names).

## Source and further reading

- [SINQ implementation guide and benchmark results](https://github.com/ModelCloud/GPTQModel/blob/1f5f2ffdb76c3e4af1aa24e54734b0470c43cb6b/docs/sinq.md)
- [Quantizer](https://github.com/ModelCloud/GPTQModel/blob/1f5f2ffdb76c3e4af1aa24e54734b0470c43cb6b/gptqmodel/quantization/sinq.py) and [Torch kernel](https://github.com/ModelCloud/GPTQModel/blob/1f5f2ffdb76c3e4af1aa24e54734b0470c43cb6b/gptqmodel/nn_modules/qlinear/sinq.py)
- [Packing formats and compatibility](Packing-Formats-and-Compatibility#sinq)
