# SINQ

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [Quantize, save, and load](#quantize-save-and-load)
- [Fused linear throughput](#fused-linear-throughput)
- [A-SINQ with calibration](#a-sinq-with-calibration)
- [Configuration](#configuration)
- [Checkpoint layout and compatibility](#checkpoint-layout-and-compatibility)
- [Source and further reading](#source-and-further-reading)

</details>
<!-- navigation:end -->

SINQ (Sinkhorn-normalized quantization) fits low-bit weights without calibration data by default. It balances the row and column scales of eligible weight tiles before fitting a uniform affine grid or an NF3/NF4 codebook. A-SINQ is the optional calibrated mode. Both modes use the same GPT-QModel checkpoint layout and inference backend.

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

SINQ raises `ValueError` before fitting a projection whose source weights contain NaN or infinity. This applies to both tiling modes and with the kurtosis gate enabled. [SINQ source](https://github.com/ModelCloud/GPTQModel/blob/54a4c4058b5bc9d2e0c50a924c0ccd73a8b8279b/gptqmodel/quantization/sinq.py)

`BACKEND.AUTO` also selects `SinqLinear` for compatible SINQ checkpoints. The kernel supports BF16 and FP16 activations on CPU, NVIDIA CUDA, and AMD ROCm and returns the activation dtype.

With the uniform grid and 1D tiling, eligible inference calls reuse the Torch fused GEMV and small-batch GEMM paths on NVIDIA Ada and supported ROCm families. Both consume packed weights directly and fold `sinq_scale` into the decoded weights in FP32. GEMV consumes the folded weights in FP32. GEMM and the Torch streaming decoder cast the folded weights to the activation dtype, so their range checks also account for FP16 or BF16 rounding.

The folded range check includes a lower bound of half the tested dtype's smallest normal value (`2**-15` for FP16) to limit relative error near the subnormal range. The dense fallback decodes and folds in FP32 or FP64. If the folded weight is too large or too small for the activation-dtype path, the fallback keeps the reduction and bias addition wide until the output cast. [Folded range check](https://github.com/ModelCloud/GPTQModel/blob/54a4c4058b5bc9d2e0c50a924c0ccd73a8b8279b/gptqmodel/nn_modules/qlinear/sinq.py) · [Decode and reduction flow](https://github.com/ModelCloud/GPTQModel/blob/54a4c4058b5bc9d2e0c50a924c0ccd73a8b8279b/docs/sinq.md)

With autograd enabled, `SinqLinear` preserves gradients for `scales` and `sinq_scale` even in `eval()` with a frozen input. For 2D tiling, the decoder multiplies each block by its scale out of place so backward can reuse the saved weight values.

With `tiling_mode="2d"` or an NF3/NF4 codebook, the Torch forward decodes and multiplies one tile of output columns at a time. For 2D tiling, each scale row applies to its own output block. The decoder sizes each tile for up to 1,048,576 FP32 weight values (4 MiB), with a minimum width of one output column. For FP16 and BF16 activations, the forward reduces in FP32, adds the stored bias once if present, and casts the result back to the activation dtype. After the cast, the layer applies an attached adapter once to the full output. The adapter receives flattened input rows and the output with its original batch dimensions. [Tiled decode flow](https://github.com/ModelCloud/GPTQModel/blob/54a4c4058b5bc9d2e0c50a924c0ccd73a8b8279b/docs/sinq.md#tiled-decode-flow)

## Fused linear throughput

The benchmark compares a single SINQ linear forward with the Torch GPTQ fused forward on the same device and packed layout. It uses FP16 activations, 4-bit uniform 1D weights, `group_size=128`, and seven projection shapes. Each timing is the median of cold-cache runs. Ratios below 1× favor SINQ. The table includes shapes where both methods selected a fused kernel.

| Device class | Input rows | SINQ / GPTQ latency range | Median ratio |
| --- | ---: | ---: | ---: |
| NVIDIA CUDA | 1 | 0.93×–1.09× | 1.02× |
| NVIDIA CUDA | 8 | 1.02×–1.10× | 1.04× |
| NVIDIA CUDA | 32 | 1.00×–1.11× | 1.06× |
| NVIDIA CUDA | 64 | 0.97×–1.21× | 1.05× |
| AMD ROCm | 1 | 1.00×–1.04× | 1.02× |
| AMD ROCm | 8 | 1.14×–1.41× | 1.25× |

The single-row timings used a GEMV that applied `sinq_scale` to the FP32 activations. The current GEMV and small-batch GEMM both apply the scale per weight element during decode. Fused eligibility depends on the device, input shape, and dtype, so use the benchmark to check which rows run fused on your device.

From the source checkout, run `PYTHONPATH="$PWD" python scripts/benchmark_sinq_fused.py --device cuda:0`. Use `--batches` for a comma-separated list of input row counts and `--dtype` to select `float16` or `bfloat16`. [Benchmark source](https://github.com/ModelCloud/GPTQModel/blob/54a4c4058b5bc9d2e0c50a924c0ccd73a8b8279b/scripts/benchmark_sinq_fused.py) · [Reported results](https://github.com/ModelCloud/GPTQModel/blob/54a4c4058b5bc9d2e0c50a924c0ccd73a8b8279b/docs/sinq.md#fused-linear-throughput)

## A-SINQ with calibration

NF3 and NF4 candidates are ranked using their stored FP16 row scales and codebook indices. For both uniform and NF3/NF4 grids, A-SINQ assigns infinite loss to any fit whose row scales become non-finite or nonpositive after conversion to FP16. This includes positive scales that round to zero. The 1D uniform proxy reduces by input group, including any partial final group. On the plain SINQ path the balance score considers every configured Sinkhorn update, so a run with `sinkhorn_iters=1` can accept its first proposal. [SINQ and A-SINQ selection](https://github.com/ModelCloud/GPTQModel/blob/54a4c4058b5bc9d2e0c50a924c0ccd73a8b8279b/docs/sinq.md)

Set `SINQConfig(awq=True)` and pass representative samples in `CalibrationConfig.dataset`. A-SINQ supports the default `tiling_mode="1d"` and optional `tiling_mode="2d"`. In 2D mode, calibration applies each column-scale vector to its own output-row tile, including a partial last tile, before scoring reconstruction.

With `lm_head=False`, A-SINQ skips the model’s output head during activation capture and scale search, even when the head has a custom path such as `output_projection`. It also skips projections excluded by `dynamic` rules.

A-SINQ groups projections to keep their estimated CPU activation storage near or below 1 GiB per group. It replays the same first `awq_samples` prepared batches (up to 16 by default) for each group and releases captured rows as it searches each projection. Large models can therefore need several forward passes. A single projection can exceed the 1 GiB budget because each group includes at least one whole projection. Lower `awq_samples` to reduce capture memory and the number of calibration batches used.

A-SINQ filters padding from dense captures when the rows align with the 2D attention mask. Routed inputs retain the rows observed by each expert. Candidate scales are scored with autocast disabled on each projection's effective weight grid, including any `dynamic` overrides for bits or group size. The plain SINQ result on that grid is the baseline. [A-SINQ capture and scale search](https://github.com/ModelCloud/GPTQModel/blob/54a4c4058b5bc9d2e0c50a924c0ccd73a8b8279b/gptqmodel/quantization/sinq_awq.py)

If a projection receives no rows or any batch has the wrong input width, A-SINQ discards that projection’s captures and uses plain SINQ for it. Invalid search settings, numerical failures, or a search with no candidate whose row scales stay finite and positive in FP16 stop calibration with `ValueError`.

A-SINQ sets `offload_to_disk=False` and logs a warning if disk offload was enabled. Its calibration pre-pass needs the dense model on the calibration device. It forwards only the decoder if it owns every target projection, and otherwise forwards the full model. Weight-only quantization then runs layer by layer. Plain SINQ keeps the default `offload_to_disk=True`. [SINQ configuration](https://github.com/ModelCloud/GPTQModel/blob/54a4c4058b5bc9d2e0c50a924c0ccd73a8b8279b/gptqmodel/quantization/config.py)

```python
import torch
from gptqmodel import CalibrationConfig, GPTQModel, SINQConfig

# Replace calibration_texts with representative samples for your model.
model = GPTQModel.load(
    "Qwen/Qwen3-0.6B",
    quantize_config=SINQConfig(awq=True, device="cpu"),
    dtype=torch.bfloat16,
)
model.quantize(calibration=CalibrationConfig(dataset=calibration_texts))
model.save_quantized("Qwen3-0.6B-a-sinq")
```

The pre-pass captures linear inputs and searches AWQ-style per-input-channel scale candidates. By default, `awq_search="two-stage"` ranks the `awq_grid=20` candidates with an activation-weighted quantization-step proxy, then evaluates the best `awq_topk=4` candidates with SINQ's affine fit and reconstruction error. Plain SINQ is also scored as a baseline. Set `awq_search="full"` to evaluate every grid candidate. Two-stage ranking applies to 1D uniform SINQ. The 2D and NF3/NF4 modes evaluate the full grid. With the default 1D uniform settings, the search performs five fits per target, including the plain baseline. Setting `awq_topk` at or above `awq_grid` evaluates the full grid.

Two-stage search ranks proxy scores on the device. Equal scores favor the earlier grid index. Both search modes transfer reconstruction errors and fit validity flags to the host together after scoring the projection. Increasing `awq_grid` adds candidates without requiring a separate host read for each score. Plain SINQ wins ties on reconstruction error. [A-SINQ search](https://github.com/ModelCloud/GPTQModel/blob/54a4c4058b5bc9d2e0c50a924c0ccd73a8b8279b/gptqmodel/quantization/sinq_awq.py)

When a candidate improves on plain SINQ, the quantizer folds the scale into the weight before fitting the low-bit grid, skips Sinkhorn for that module, and stores the inverse in `sinq_scale`. Modules that receive no usable activations or for which plain SINQ scores best keep the calibration-free path. Reload the saved model with `GPTQModel.load` as in the example above.

A finite, positive `awq_scale` can still overflow when multiplied into the weights or inverted for `sinq_scale`. In both 1D and 2D tiling, SINQ and A-SINQ raise `ValueError` if the fitted weight blocks, reconstructed weights, stored scales or zero points contain NaN or infinity. Column scales must also remain finite and strictly positive. [Scale fold validation](https://github.com/ModelCloud/GPTQModel/blob/54a4c4058b5bc9d2e0c50a924c0ccd73a8b8279b/gptqmodel/quantization/sinq.py)

The pre-pass supports both `torch.nn.Linear` and Transformers `Conv1D` projections. It transposes the `Conv1D` weight to the `[out_features, in_features]` layout for the scale search. If the model has no eligible targets after exclusions, GPT-QModel logs a warning and uses plain SINQ.

## Configuration

| Field | Default | Accepted values and behavior |
| --- | --- | --- |
| `bits` | `4` | `2`, `3`, `4`, or `8`. Two-bit is experimental and `SINQConfig(bits=2)` logs a warning. Prefer 4-bit for published checkpoints. Three-bit packing requires both input and output widths divisible by 32. |
| `group_size` | `64` | `-1` for the full input width, or `8`, `16`, `32`, `64`, `128`, `256`, `512`, or `1024`. A trailing partial group is fitted separately. |
| `sinkhorn_iters` | `16` | Positive integer iteration limit. The normalization keeps the best balance found for each tile. |
| `kurtosis_threshold` | `10.0` | Positive finite value or `None`. A finite kurtosis at or below the threshold passes the gate. Set `None` to apply Sinkhorn to every tile on the plain SINQ path. |
| `gate_scope` | `"group"` | `"group"` checks tiles individually when the module fails the gate. `"module"` makes one decision for the entire module. |
| `tiling_mode` | `"1d"` | `"1d"` uses the full output width for each input-channel group. `"2d"` uses square tiles along both weight axes, with `group_size` as the tile width and height. Partial edge tiles are fitted separately. |
| `codebook` | `"uniform"` | `"uniform"` fits an asymmetric affine grid. `"nf4"` requires `bits=4`; `"nf3"` requires `bits=3`. |
| `awq` | `False` | Boolean. Set `True` for A-SINQ with `CalibrationConfig.dataset`. |
| `awq_samples` | `16` | Positive integer. Maximum number of prepared calibration batches used by A-SINQ. At `batch_size=1` each batch contains one prepared sample. |
| `awq_grid` | `20` | Integer of at least `2`. Number of A-SINQ scale candidates generated per target, in addition to plain SINQ. |
| `awq_search` | `"two-stage"` | `"two-stage"` ranks candidates with a proxy and fully scores the top candidates for 1D uniform SINQ. `"full"` evaluates every grid candidate. 2D tiling and NF3/NF4 use the full grid. |
| `awq_topk` | `4` | Positive integer. Maximum number of proxy-ranked candidates fully scored in two-stage mode, capped at `awq_grid`. |

On the plain SINQ path, both scopes apply Sinkhorn to all the tiles of a module that passes the gate. If it fails and `gate_scope="group"`, the quantizer checks each tile in the selected geometry, including partial edge tiles. Tiles above the threshold or with non-finite kurtosis use the selected codebook without Sinkhorn and store a column multiplier of one. With `codebook="uniform"`, this is plain asymmetric RTN. Set `gate_scope="module"` for one decision per module.

In 2D mode, the quantizer batches complete square tiles across output-row blocks to reduce the number of fit calls. Tiles still fit independently, and partial edge tiles are grouped separately by shape. NF3 and NF4 also bound their temporary codebook distance workspace separately. [Tiling flow](https://github.com/ModelCloud/GPTQModel/blob/54a4c4058b5bc9d2e0c50a924c0ccd73a8b8279b/docs/sinq.md#tiling-flow)

Try `SINQConfig(bits=3, group_size=128, tiling_mode="2d")` to compare square tiles against the 1D default on your model. The earlier benchmark saw lower perplexity for both tested models at 3-bit with group size 128 and mixed results at other settings. The 2D quantization runs took 1.2× to 3.5× as long as the 1D runs before complete-tile batching was introduced. [2D tiling benchmark](https://github.com/ModelCloud/GPTQModel/blob/54a4c4058b5bc9d2e0c50a924c0ccd73a8b8279b/docs/sinq.md#two-dimensional-tiling-ab)

`QuantizeConfig(method="sinq", ...)` also constructs a `SINQConfig`. SINQ uses `torch.int32` packing, `sym=False`, and `desc_act=False`. It validates any supplied `mse` value before disabling MSE search. Per-module `dynamic` rules can set the group size or exclude modules. With the uniform grid, they can also select the bit width. Set the codebook and Sinkhorn controls on the run-level config. For example, use `SINQConfig(bits=3, codebook="nf3")` for NF3. See [QuantizeConfig Reference](QuantizeConfig-Reference#sinqconfig).

The NF3 and NF4 quantization step has a floor based on the tile magnitude and the checkpoint's smallest positive FP16 scale (`2**-24`). This preserves resolution for small weights, including tiles rescaled by A-SINQ, and keeps the step positive for constant weights. The fit rescales extreme tiles before centering to keep the calculation within FP32 range. A tile whose resulting scale or reconstructed values still exceed FP32 range raises `ValueError` during quantization. [Codebook fit](https://github.com/ModelCloud/GPTQModel/blob/54a4c4058b5bc9d2e0c50a924c0ccd73a8b8279b/gptqmodel/quantization/sinq.py)

## Checkpoint layout and compatibility

Load SINQ checkpoints with `BACKEND.GPTQ_TORCH` on CPU, NVIDIA CUDA, or AMD ROCm. The public MLX checkpoint converter rejects `FORMAT.SINQ` at this revision. [SINQ Metal kernel and loading limits](MLX-Apple-Silicon#nvfp4-sinq-and-twla-metal-kernels)

Each quantized linear stores GPTQ-shaped `qweight`, `qzeros`, `scales`, and `g_idx`, plus a required `sinq_scale` tensor. In 1D mode its shape is `[in_features]`. In 2D mode its shape is `[ceil(out_features / tile_size), in_features]`, with `tile_size = group_size` or `in_features` when `group_size=-1`. Each row of that tensor applies to its own output-row block. The row multiplier is folded into the stored group scales.

```text
effective_weight = (codes - logical_zero_points) * group_scales * sinq_scale
```

With NF3 or NF4, `qweight` holds codebook indices and `qzeros` is a placeholder. During SINQ and A-SINQ quantization, packing stores the indices selected by the tile fit directly. Reconstructing indices from replay weights can lose distinctions between levels when a tile has a large mean. The decoder looks up each index and subtracts the continuous shift from the required `sinq_zero` tensor before applying the group and column scales. Fresh checkpoints write `sinq_zero` as FP32, with one value per group and output channel. The reader also accepts finite FP16 or BF16 shifts. Saved config records `codebook` at the top level and under `meta.weight_only`. Older checkpoints without the field use the uniform grid. Packing those fitted indices does not consume Torch RNG state. [SINQ packing](https://github.com/ModelCloud/GPTQModel/blob/54a4c4058b5bc9d2e0c50a924c0ccd73a8b8279b/gptqmodel/nn_modules/qlinear/sinq.py)

Fresh quantization writes `sinq_scale` in FP32. The loader also accepts FP16 or BF16 with the same shape and requires finite, positive values. Both in-memory and file-based dequantization apply the column scale when reconstructing the dense weight. The config stores `tiling_mode` at the top level and under `meta.weight_only`. Checkpoints without this field default to 1D. With `group_size=-1`, all input channels share one affine group and the packer derives an all-zero `g_idx` if you omit it.

File-based dense export to FP64 computes the affine decode and applies either 1D or 2D column scales in FP64. Other export dtypes use FP32 for this calculation. NF3/NF4 codebook levels retain their canonical FP32 values when widened for export. [Dense export](https://github.com/ModelCloud/GPTQModel/blob/54a4c4058b5bc9d2e0c50a924c0ccd73a8b8279b/gptqmodel/utils/model_dequant.py)

When A-SINQ is enabled, the saved config records `awq`, `awq_samples`, `awq_grid`, `awq_search`, and `awq_topk` at the top level and under `meta.weight_only`. These are run-level settings. Loading uses the saved scales and needs no calibration data.

Saved metadata uses `quant_method: "gptqmodel_sinq"` and `"sinq"` for the method and format. The writer adds `"gptqmodel": {"load_with": "GPTQModel.load", "hf_compatible": false}` inside `config.json`'s `quantization_config` and at the top level of `quantize_config.json`. Transformers' SINQ reader expects a separate `W_q` / `meta` layout. See [Hugging Face integration](HuggingFace-Integration#gpt-qmodel-only-quant_method-names).

## Source and further reading

- [SINQ implementation guide and benchmark results](https://github.com/ModelCloud/GPTQModel/blob/54a4c4058b5bc9d2e0c50a924c0ccd73a8b8279b/docs/sinq.md)
- [Quantizer](https://github.com/ModelCloud/GPTQModel/blob/54a4c4058b5bc9d2e0c50a924c0ccd73a8b8279b/gptqmodel/quantization/sinq.py) and [Torch kernel](https://github.com/ModelCloud/GPTQModel/blob/54a4c4058b5bc9d2e0c50a924c0ccd73a8b8279b/gptqmodel/nn_modules/qlinear/sinq.py)
- [A-SINQ calibration and scale search](https://github.com/ModelCloud/GPTQModel/blob/54a4c4058b5bc9d2e0c50a924c0ccd73a8b8279b/gptqmodel/quantization/sinq_awq.py)
- [Packing formats and compatibility](Packing-Formats-and-Compatibility#sinq)
