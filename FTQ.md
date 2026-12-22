# FTQ weight-only trellis quantization

Flexible Trellis Quantization (FTQ) packs linear weights without a calibration dataset. Choose a payload rate from 1 to 8 bits per weight in steps of 0.125. For calibrated trellis coding, see [FITQ](FITQ).

## Quantize, save and reload

```python
from gptqmodel import FTQConfig, GPTQModel

config = FTQConfig(
    bits=3.125,
    device="cpu",
    dynamic={r"+:.*self_attn\.q$": {"bits": 4.25}},
)
model = GPTQModel.load("path/to/dense-qwen2", config)
model.quantize()
model.save("qwen2-ftq")
model = GPTQModel.load("qwen2-ftq", device="cpu", backend="ftq_torch")
```

This Qwen2 example gives query projections a higher rate. Omit `dynamic` to use one rate for all selected projections. Only `bits` can vary by projection. The default is 4. Keep `group_size=-1`, `desc_act=False` and `sym=True`.

The weight-only looper pads the input width to a multiple of 128, applies a signed Hadamard transform in 128-column blocks and encodes 16 × 16 tiles. Output rows are padded to a multiple of 16. Budget for padding, row scales, rotation signs and any bias in addition to the payload. The checkpoint uses `ftq` for both method and format, with `ftq_payload`, `ftq_scales` and `ftq_signs_in` in Safetensors.

New model encodings default to `fine_delta_mode="canonical"`. Both this mode and `FTQLinear.from_linear` use the rate table to choose the fine quantization step. To reproduce the older step of `1 / 2**fine_bits` for rates with fine bits, set `fine_delta_mode="legacy"`. GPT-QModel saves the mode in the model config and uses `"legacy"` when loading a checkpoint that omits it.

The encoder computes scales in batches of complete rows and normalizes tiles in chunks to limit temporary memory. If a nonzero row’s scale rounds to zero in FP32, the encoder uses the smallest positive FP32 value (2⁻¹⁴⁹). All-zero rows retain a zero scale. When packing a model, `FTQModelLinear.pack_original()` raises `ValueError` if the source bias cannot be stored exactly in FP32.

On model load, `ftq_scales` must contain one INT32 word per padded output row. Each word holds the bit pattern of a finite, nonnegative FP32 scale. Zero is valid. Direct `load_state_dict()` calls also check the shape, dtype and scale values.

Both model quantization and `FTQLinear.from_linear` raise `ValueError: FTQ reconstructed weights exceed FP32 range` if decoding the selected codes and applying their row scales produces non-finite FP32 weights. This can happen even when the original weights and scales are finite.

## Inference backends

Use `backend="ftq"` for automatic selection. On NVIDIA GB10 (SM 12.1) with Triton, FTQ can encode on the GPU and reconstruct weights inside the projection kernels. The portable Torch path decodes bands of output rows on CPU, CUDA, ROCm or XPU. Select it explicitly with `backend="ftq_torch"`. Model inference supports FP16, BF16 and FP32 in eager mode.

The Torch path writes each decoded band into a single output tensor. Output rotation uses a padded intermediate, but the returned tensor occupies only the logical output width (`out_features`).

## Individual projections and grouped experts

```python
import torch
from gptqmodel import FTQLinear

dense = torch.nn.Linear(384, 128)
packed = FTQLinear.from_linear(dense, bits=3.125)
packed.save_safetensors("projection.safetensors", "proj.weight")
restored = FTQLinear.from_safetensors("projection.safetensors", "proj.weight")
output = restored(torch.randn(2, 384))
```

The standalone reader accepts FTQ v1 Safetensors with 16 × 16 tiles, including variable rates by row band, custom codebooks and input or output rotation. Assemble tensor-parallel fragments before loading. Standalone backend names are `"auto"`, `"torch"` and `"gb10"`. Forcing `"gb10"` requires GB10 and Triton.

When a standalone checkpoint stores `fine_delta=0`, FTQ selects the fine quantization step from the coarse byte count and the number of fine bits for each rate. For example, at 3.125 bits per weight (`rate_q3=25`), the step is 0.775. Variable-rate layers resolve the step separately for each row band. An explicit positive step overrides the table. [FTQ rate table](https://github.com/ModelCloud/GPTQModel/blob/a00ffbe920d3f8e3489437af8bd5c85a3aa06844/gptqmodel/quantization/ftq.py)

Load a variable-rate `FTQLinear` state dict before the first forward pass. `load_state_dict()` rebuilds band offsets, rates and fine steps from `row_meta`, even when the total payload size stays the same. If the payload size changes, construct a new layer with `FTQLinear.from_safetensors()`.

For routed experts, pass a two-dimensional activation tensor sorted by expert to `FTQGroupedLinear(experts)(tokens, counts)`. Supply one nonnegative count per expert, including zeros. Counts must sum to the number of rows. With `FTQGroupedLinear(gates, up=ups)`, each expert computes `SiLU(gate(x)) * up(x)`.

Use fixed-rate projections on one device. All experts, including both gate and up projections, must share the same logical and padded dimensions, rate, fine delta, scale dtype, codebook layout and input rotation. The constructor checks the packed buffers and rejects negative or non-finite scales or codebook magnitudes.

[Format and attribution](https://github.com/ModelCloud/GPTQModel/blob/a00ffbe920d3f8e3489437af8bd5c85a3aa06844/docs/ftq.md) · [Configuration](https://github.com/ModelCloud/GPTQModel/blob/a00ffbe920d3f8e3489437af8bd5c85a3aa06844/gptqmodel/quantization/config.py) · [Linear implementations](https://github.com/ModelCloud/GPTQModel/blob/a00ffbe920d3f8e3489437af8bd5c85a3aa06844/gptqmodel/nn_modules/qlinear/ftq.py) · [Model round trip](https://github.com/ModelCloud/GPTQModel/blob/a00ffbe920d3f8e3489437af8bd5c85a3aa06844/tests/models/test_ftq_real_model.py)
