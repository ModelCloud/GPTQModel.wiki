# JointQ scale-and-integer refinement

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [Enable JointQ](#enable-jointq)
- [Configuration](#configuration)
- [Compatibility and solve cost](#compatibility-and-solve-cost)

</details>
<!-- navigation:end -->

JointQ refines a calibrated GPTQ solution by optimizing each weight group's scale and integer codes together. It starts from GPTQ and clipping-based candidates, refits their scales, and searches for integer changes with the affected group's scale refit at each step. The solver uses the calibration Hessian to score reconstruction error.

Source revision [`99e72b512`](https://github.com/ModelCloud/GPTQModel/tree/99e72b512bca6578e6d77792d2963172d7bfae7f).

## Enable JointQ

Pass `jointq=JointQConfig()` inside `GPTQConfig`. Use representative calibration text as with [GPTQ](GPTQ).

```python
from gptqmodel import CalibrationConfig, GPTQConfig, GPTQModel, JointQConfig

qcfg = GPTQConfig(bits=4, group_size=128, sym=True, jointq=JointQConfig())
model = GPTQModel.load("Qwen/Qwen3-0.6B", quantize_config=qcfg)
model.quantize(CalibrationConfig(dataset=calibration_texts))
model.save("qwen3-0.6b-jointq")

quantized = GPTQModel.load("qwen3-0.6b-jointq")
```

`jointq` defaults to `None`. It accepts a `JointQConfig`, a dictionary of its fields, or `True` for defaults. Use `False` or `None` to disable it. A matching `dynamic` rule can enable, replace, or disable JointQ for its modules. Omitting `jointq` from the rule inherits the run-level setting.

## Configuration

| `JointQConfig` field | Default | Effect |
| --- | --- | --- |
| `regularization` | `"paper"` | Uses the paper's layer-specific strengths for W4G128, W4 per-channel, W3G128, W3 per-channel, and W2G32. Other settings resolve to zero. A nonnegative number sets the strength directly. |
| `eta` | `0.5` | Exponent of the activation-energy weights used by the diagonal regularizer. |
| `adaptive_retry` | `None` | Automatically retries a layer with zero resolved regularization if its relative weight error reaches the threshold and the width is at least 3 bits. A boolean overrides the width-based policy. |
| `retry_ratio` | `0.2` | Relative weight-error threshold for the retry. |
| `retry_regularization` | `0.01` | Regularization strength used by the retry. |
| `tolerance` | `1e-12` | Absolute tolerance for improvement in integer search and joint scale refitting. |
| `inner_stall_fraction` | `0.1` | Stops a group search when more than this fraction of rows has no improving move. |
| `outer_active_fraction` | `0.1` | Stops the layer search when fewer than this fraction of rows remain active. |
| `re_solve_low` | `0.2` | Refit joint scales for rows whose fraction of changed groups is below this threshold. |
| `re_solve_high` | `0.6` | Refit joint scales for rows whose fraction of changed groups is above this threshold. |
| `max_iterations_per_group` | `None` | Caps the integer moves per group. `None` uses 10 times the effective group size. |
| `max_passes` | `100` | Caps the number of refinement passes per layer. |
| `device` | `"auto"` | Runs refinement on the Hessian device. Set `"cpu"` to move the refinement workspace to CPU. |
| `dtype` | `"float64"` | Solver precision. Set `"float32"` explicitly to reduce workspace memory. The solver falls back to FP32 if the device lacks FP64 linear algebra. |

The GPTQ warm start inherits `damp_percent`, `mse`, `desc_act`, and `act_group_aware` from the effective module config. JointQ normalizes the relative weight error on the solver device and reads only the final ratio to decide whether to retry. If adaptive retry runs, it reuses the solver device and precision resolved for the initial solve.

## Compatibility and solve cost

- JointQ supports calibrated symmetric integer GPTQ at 2–8 bits on eligible linear projections, including MoE expert linears. It supports GPTQ grouping, including `group_size=-1` for per-channel quantization, and GPTQ activation ordering. Check the target backend's support for the saved layout and bit width before exporting.
- The solver rejects `sym=False`, `static_groups=True`, mock quantization, GPTAQ, G2PTQ, FOEM, enabled GSQ or staged GSQ training, embedding tables, and tensor-parallel padded projections. Weight-only quantization, EXL3, and the DeepSeek V4.1 Flash projection port cannot use JointQ.
- Saved checkpoints use the selected GPTQ layout with the usual `qweight`, `qzeros`, `scales`, and `g_idx` tensors. The run-level settings are saved as `meta.jointq` in the quantization config and `quant_method` remains `"gptq"`. Sequential quantization checkpoint continuation rejects JointQ, including when a dynamic rule enables it.
- The refinement uses a wide Hessian and temporary reconstruction tensors. If these exceed device memory, try `JointQConfig(device="cpu")` or `JointQConfig(dtype="float32")`.

JointQ keeps the configured solver precision under model autocast. The solver retries a row with diagonal damping if the solve fails, exceeds the scale bound, or produces a nonpositive scale for an active group. If the retry fails, the row keeps its previous scales. Eligible CUDA and ROCm shapes can use batched native single-right-hand-side solves. With `regularization="paper"`, the compiled model plan's single declared projection role selects regularization strength. Fused projections with multiple roles and projections without a declared role have zero paper regularization. [JointQ solver](https://github.com/ModelCloud/GPTQModel/blob/99e72b512bca6578e6d77792d2963172d7bfae7f/gptqmodel/quantization/jointq.py) · [Single-RHS dispatch limits](https://github.com/ModelCloud/GPTQModel/blob/99e72b512bca6578e6d77792d2963172d7bfae7f/docs/gpu-linalg.md#single-rhs-lu-solve-coverage)

JointQ raises `ValueError` if any GPTQ warm-start scale fails to remain finite and strictly positive in FP16. If a refined scale is negative or non-finite, overflows FP16, or rounds from a positive value to zero in FP16, JointQ restores that group's original GPTQ scale and codes. For an exactly zero scale, it stores the smallest positive FP16 value (`2**-24`) and sets every code in the group to the zero point so the weights reconstruct as zero.

JointQ copies `g_idx` to the CPU once per group plan to validate the groups and compute a stable column order. When columns are already grouped in order, the solver uses views of the Hessian for each group.

Local search collects changed rows once per group and selects rows for joint scale refitting once per pass. It builds the layer reconstruction once and updates only the values accepted by each group proposal. When a scale refit is followed by another pass, the solver decodes the refitted rows directly from their updated scales. This reduces repeated full-layer decoding as group count grows and preserves small values after a large scale decrease. [Local search and validation](https://github.com/ModelCloud/GPTQModel/blob/99e72b512bca6578e6d77792d2963172d7bfae7f/docs/jointq.md)

On CUDA and ROCm, the integer search can run 16 rounds at a time and keep the stop flag on the device within each block. The default FP64 solver can use a compiled block when available. FP32 uses the eager block. [Integer-search implementation](https://github.com/ModelCloud/GPTQModel/blob/99e72b512bca6578e6d77792d2963172d7bfae7f/gptqmodel/quantization/jointq.py).

See the [algorithm and validation notes](https://github.com/ModelCloud/GPTQModel/blob/99e72b512bca6578e6d77792d2963172d7bfae7f/docs/jointq.md), [config source](https://github.com/ModelCloud/GPTQModel/blob/99e72b512bca6578e6d77792d2963172d7bfae7f/gptqmodel/quantization/config.py), [solver source](https://github.com/ModelCloud/GPTQModel/blob/99e72b512bca6578e6d77792d2963172d7bfae7f/gptqmodel/quantization/jointq.py), and [JointQ paper](https://arxiv.org/abs/2611.20384).
