# Tetra

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [Quantize, save, and load](#quantize-save-and-load)
- [Configuration](#configuration)
- [Checkpoint and inference](#checkpoint-and-inference)
- [Source and further reading](#source-and-further-reading)

</details>
<!-- navigation:end -->

Tetra uses calibration data to compress each full block of 24 weights into a 48-bit code. It rotates the weights and the calibration Hessian, then uses the Hessian to compensate for each block's quantization error in later columns. The last partial block stays unquantized in the rotated basis. Row scales, shared gain centroids, and the tail add overhead beyond the two bits per weight in the full blocks.

## Quantize, save, and load

```python
import torch
from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
from gptqmodel.quantization import TetraConfig

model = GPTQModel.load(
    "Qwen/Qwen2.5-0.5B-Instruct",
    quantize_config=TetraConfig(search_effort="balanced"),
    device="cuda",
    dtype=torch.bfloat16,
)
model.quantize(CalibrationConfig(dataset=calibration_texts))
model.save("qwen2.5-0.5b-tetra")

quantized = GPTQModel.load(
    "qwen2.5-0.5b-tetra",
    backend=BACKEND.TETRA_TORCH,
    device="cuda",
    dtype=torch.bfloat16,
)
```

Supply representative text in `calibration_texts`. When an individual module has no usable Hessian, the quantizer falls back to an identity Hessian. See [calibration data and policy](Quantization-Lifecycle#calibrationconfig-data-and-policy).

## Configuration

Use `TetraConfig(...)` or `QuantizeConfig(method="tetra", ...)`. Tetra fixes `bits=2`, `group_size=-1`, `desc_act=False`, and `sym=True`. Each code covers 24 weights regardless of the `group_size` sentinel.

| Field | Default | Behavior |
| --- | --- | --- |
| `search_effort` | `"balanced"` | `"fast"` searches one trial scale. `"balanced"` uses two. `"paper"` uses two scales and a wider shrink grid. |
| `rotation_seed` | `1234` | Deterministic seed for the rotation. The checkpoint stores the rotation tensors used at reload. |
| `percdamp` | `0.01` | Hessian damping fraction in `[0, 1)`. |
| `damp_auto_increment` | `0.0` | Nonnegative damping increment used by the Hessian solver when retrying. |

## Checkpoint and inference

The safetensors checkpoint uses method and format `tetra`. Each packed linear has `codes` (six bytes per full block per output row), `row_scales`, `gain_centroids`, `rotation_signs`, and `rotation_small`. It also has `tail` when the input width is not a multiple of 24. Use `GPTQModel.load` to reload it. File-based dense checkpoint dequantization does not support Tetra.

`BACKEND.AUTO` can select `TETRA_TORCH`. The portable Torch kernel declares CPU, NVIDIA CUDA, AMD ROCm, XPU, NPU, and MPS support with FP16, BF16, or FP32 activations. It rotates the input, decodes the packed weights into a temporary FP32 tensor for the linear reduction, and returns the input dtype. Set the activation dtype before the first forward.

## Source and further reading

- [Tetra implementation guide and benchmark results](https://github.com/ModelCloud/GPTQModel/blob/1f5f2ffdb76c3e4af1aa24e54734b0470c43cb6b/docs/tetra.md)
- [Tetra quantizer](https://github.com/ModelCloud/GPTQModel/blob/1f5f2ffdb76c3e4af1aa24e54734b0470c43cb6b/gptqmodel/quantization/tetra.py) and [Torch kernel](https://github.com/ModelCloud/GPTQModel/blob/1f5f2ffdb76c3e4af1aa24e54734b0470c43cb6b/gptqmodel/nn_modules/qlinear/tetra_torch.py)
