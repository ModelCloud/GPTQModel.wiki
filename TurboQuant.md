# TurboQuant and SealKV

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [Enable TurboQuant](#enable-turboquant)
- [Configuration](#configuration)
- [Attention and generation support](#attention-and-generation-support)
- [SealKV](#sealkv)
- [Measure KV-cache storage](#measure-kv-cache-storage)
- [Apple Silicon MLX generation](#apple-silicon-mlx-generation)
- [Source and further reading](#source-and-further-reading)

</details>
<!-- navigation:end -->

TurboQuant and SealKV compress the key/value cache that grows with context during standard softmax attention. Both work with dense or quantized weights on supported models. GPT-QModel keeps the cache policy on the loaded model for the current session.

## Enable TurboQuant

```python
from gptqmodel import GPTQModel, TurboQuantConfig

policy = TurboQuantConfig(key_bits=4, value_bits=3)
model = GPTQModel.load("Qwen/Qwen3-0.6B", kv=policy)
output = model.generate("Explain grouped-query attention.", max_new_tokens=64)
```

The default `kv=None` uses the ordinary cache. The loader still accepts `kv_quant=` as a deprecated alias. Call `model.enable_kv_quant(policy)` to set either policy after loading, or pass `None` to restore the ordinary cache for new generations. Set the policy before creating a cache. On the Torch generation path, you can manage the cache yourself with `gptqmodel.utils.turboquant.make_kv_quant_cache(model.config, policy)`. It returns a `TurboQuantDynamicCache` for TurboQuant or a `SealKVDynamicCache` for SealKV. Pass it as `cache` to `model.generate()` and reuse it with the same policy.

## Configuration

| Field | Default | Behavior |
| --- | --- | --- |
| `key_bits` | `4` | Total key bit budget. Accepts `2`, `3`, or `4`. With QJL enabled, one bit is reserved for the residual sketch. |
| `value_bits` | `4` | Value codebook bit budget. Accepts `2`, `3`, or `4`. |
| `use_qjl` | `True` | Use a one-bit QJL residual sketch for keys. Set `False` to use the full key budget for the ordinary codebook. |
| `seed` | `0` | Integer seed for the randomized Hadamard sign patterns. |
| `codebook` | `"beta"` | Use the spherical-coordinate density with `"beta"` or the Gaussian alternative with `"gaussian"`. |
| `center_keys` | `True` | Subtract a frozen per-channel key mean before packing and add it back when reconstructing keys for attention. |
| `center_min_tokens` | `16` | Minimum length of the first non-empty key chunk used to estimate the mean. Accepts integers of at least `1`. A shorter first chunk disables centering for that cache layer until reset. |

When centering applies, each cache layer averages the first non-empty chunk across its tokens and stores one FP32 vector per batch item and KV head. Later chunks reuse the same mean. The Torch cache clamps a channel’s mean to the FP32 range only when all its keys in that first chunk are finite. A NaN or infinity leaves that channel’s stored mean non-finite. Other channels compute their means independently. FP32 storage protects finite BF16 and FP32 key means beyond FP16's range. During packing, unusually large centered key vectors are halved to leave headroom for FP32 arithmetic. Readout adds the mean in the same units, then restores the original scale before clamping to the cache dtype. Each layer uses an additional `batch_size * kv_heads * head_dim * 4` bytes for the mean, or 4 KiB for one batch item with 8 KV heads and a head dimension of 128. [Centering implementation](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/gptqmodel/utils/turboquant.py)

## Attention and generation support

These options apply to Torch generation. For MLX, see [Apple Silicon MLX generation](#apple-silicon-mlx-generation).

- Use a decoder-only model with at least one standard full-attention dynamic cache layer and a power-of-two attention head dimension of at least eight. Llama 3.1, Llama 3.2, Qwen2.5, and full-attention Qwen3 ports are examples.
- Sliding-window, chunked, and hybrid attention, as well as MLA and compressed or indexed cache layouts, are unsupported. Neither KV compression policy can be enabled together with [LeapQuant](LeapQuant).
- Use eager generation with the default cache implementation or `cache_implementation="dynamic"`. Generation rejects static or offloaded caches, compile requests, assistant decoding, prompt lookup, early-exit decoding, multi-token prediction, and custom generation callbacks. For an eager call, leave `compile_config` unset and use `disable_compile=True` if needed.
- The wrapper reads generation keywords first, then the supplied `generation_config`, then the model defaults. An effective `use_cache=False` bypasses packed cache creation. With caching enabled, a supplied `cache` must be a `TurboQuantDynamicCache` with the same policy as the model. `model.generate()` also accepts `past_key_values` as a legacy spelling.
- Cache keys and values must have matching shapes, devices, and FP16, BF16, or FP32 dtypes. Beam reorder, batch selection, and explicit batch repeats operate on packed data and the frozen key mean. Cache cropping, offloading, and conversion from a prepopulated dense cache are unsupported.

The cache stores packed codes and FP32 per-vector RMS values between attention calls. With QJL enabled, it also stores an FP16 key residual norm and a packed one-bit residual sketch. Each attention layer materializes its keys and values transiently in the activation dtype. If readout fails, the cache restores the sequence length, packed chunks, and centering state from the last successful update.

TurboQuant merges smaller neighboring packed chunks as the cache grows so single-token decoding does not leave a separate packed record for every token. [Packed cache readout](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/gptqmodel/utils/turboquant.py)

For Llama-3.1-8B at 8K context, the reported peak allocation above the pre-forward baseline was 3,100 MiB with the dense cache and 2,320 MiB with 4-bit keys and 3-bit values. The cache payload fell from 1,024 MiB to 244 MiB in that run.

In the reported 32K-token benchmark on Qwen2.5-0.5B with 4-bit keys and values, key centering lowered prefill perplexity from 253.93 to 33.74 with the default QJL key quantizer and from 154.90 to 20.27 with `use_qjl=False`. The dense cache scored 13.77. On Llama-3.1-8B at 4/3 with QJL, prefill perplexity was 7.7089 without centering and 7.7113 with it. [Benchmark protocol and results](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/docs/turboquant.md#validation)

## SealKV

SealKV can reuse a compatible complete CUDA prefill group as the packed decode arena. Batched decode also reuses compatible storage for the protected recent tokens while appending and sealing blocks. Batch reordering and repetition preserve the packed arena, so subsequent decode can continue to use it. [SealKV cache](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/gptqmodel/utils/sealkv.py)

```python
from gptqmodel import GPTQModel, KVBitsConfig, SealKVConfig

policy = SealKVConfig(bits=KVBitsConfig(key=4, value=2))
model = GPTQModel.load("Qwen/Qwen3-0.6B", kv=policy)
output = model.generate("Explain grouped-query attention.", max_new_tokens=64)
```

SealKV keeps the first 128 tokens and up to 256 recent tokens in the input dtype. It compresses the middle into 16-token blocks, with block means and per-token scales stored alongside the packed codes.

Torch, CUDA and MLX encode the 4-bit block mean using the stored BF16 step. If a nonzero peak divided by seven rounds to zero in BF16, the encoder uses the smallest positive BF16 value (`2^-133`). An all-zero mean keeps a zero step and zero codes.

For very small or large residuals, the encoder rescales each row by a power of two before computing its variance in FP32. This avoids underflow and overflow when squaring differences. The BF16 scale stores half the population standard deviation in the original units. [SealKV scale storage](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/docs/turboquant.md#sealkv-subnormal-mean-and-residual-storage)

| Field | Default | Accepted values and effect |
|---|---|---|
| `bits` | `KVBitsConfig()` | Packed widths `key` and `value`, each independently 2, 3, or 4 (default 4). |
| `dynamic` | `None` | MLX generation only. Ordered GPT-QModel module patterns overriding `balance` and/or `two_direction_fit`. A negative match disables both features for that module. |
| `seed` | `0` | Integer controlling the signed rotation. |
| `codebook` | `"cptc"` | One lookup table shared by keys and values. Choices are `"cptc"`, `"cptc-rate2"`, `"cptc-rate3"`, and `"1mad"`. |
| `balance` | `False` | Enables QK balancing on MLX Qwen3 with head dimension 128. Requires matching bit widths and the table for that rate. |
| `two_direction_fit` | `False` | On MLX, `True` selects the key-only fit and `"per-token"` or `"four-token"` also fits value scales. On eligible NVIDIA CUDA caches, `"per-token"` fits value scales with the stock key encoder. All enabled modes require K2V2 and `"cptc-rate2"`. |

Stock K2V2 uses `SealKVConfig(bits=KVBitsConfig(2, 2))`. [Preset reference](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/docs/sealkv-k2v2-research.md#shared-tables-in-the-runtime)

When updating older SealKV calls, move `key_bits` and `value_bits` into `bits=KVBitsConfig(key=..., value=...)`. Replace `fit_value_contrast=True` with `two_direction_fit=True` for the key-only MLX fit. To reproduce `balance_first_layer=True`, apply `{"balance": True}` to layer 0 with the MLX rule below. [SealKV configuration](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/gptqmodel/utils/sealkv.py)

SealKV uses the same full-attention and eager-generation cache requirements described above. With Triton on NVIDIA SM80+ and a power-of-two head width between 8 and 256, CUDA kernels accelerate Viterbi encoding and packed row replay. On Apple Silicon, MLX and Torch MPS caches use the Metal encoder, which updates two adjacent trellis states per thread. Other eligible CUDA configurations and CPU caches use the PyTorch codec. [Apple Silicon codec](MLX-Apple-Silicon#sealkv-on-torch-mps) · [Metal encoder](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/gptqmodel/utils/sealkv_mlx.py)

Pass `kv=SealKVConfig.value_contrast_rate2(value_scales="per-token")` to use the CUDA value-scale fit with the Triton encoder described above. It fits a least-squares scale for each value row after encoding. [CUDA value-scale fit](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/docs/sealkv-k2v2-research.md#cuda-value-scales)

Native Llama and Qwen3 with eager or SDPA attention can read the packed cache directly during eligible single-token CUDA decode. The fused attention combines compressed blocks with the dense first and recent tokens under one softmax. Prefill, shorter caches, attention-weight requests, and other ports use the ordinary attention implementation with transiently reconstructed K/V. See the [SealKV paper](https://arxiv.org/abs/2612.02036) and [reference benchmarks](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/docs/turboquant.md#sealkv-quality-versus-bf16).

On the packed CUDA path, the kernel adjusts the number of tiles per attention split to the batch size, context length, and K/V widths. For long-context K2V2 decode, the kernel loads packed key words directly and gathers packed value words. When incremental sealing sees matching key and value tensor layouts, it rotates both into a shared buffer and computes their separate means in one reduction call. On an eligible one-token update with a full recent-token window and a free slot in the existing packed arena, the CUDA encoder writes the sealed block straight into that slot. A seal that fits one chunk passes whole tensors to the encoder. Beam reordering and batch repetition can transform up to 128 compatible prefill groups together while keeping their records packed. [CUDA implementation](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/gptqmodel/utils/sealkv_cuda.py) · [Packed cache and batch transforms](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/gptqmodel/utils/sealkv.py) · [PR #8235](https://github.com/ModelCloud/GPTQModel/pull/8235)

Outside CUDA graph capture, layers in the same cache share attention scratch buffers on the same device and stream. The buffers for partial results grow as needed and can serve smaller batches afterward. When attention rotates queries early, it also reuses the rotated query buffer and, when needed, the FP32 merge buffer across calls with matching shapes and buffer dtypes. [Workspace reuse tests](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/tests/test_sealkv.py)

Unmasked single-token CUDA decode uses a dedicated attention kernel. Each layer can reuse its attention plan while the packed block count, batch size, head layout and query dtype stay the same. Sealing a new block changes the plan, but the compiled Triton kernels can still be reused when only the block and split counts change. For example, growing from 239 to 240 packed blocks in the [K2V2 regression test](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/tests/test_sealkv.py) reuses the same compiled kernels.

CUDA prefill seals complete 16-token blocks in groups capped at 8 to 64 blocks, depending on batch size and the number of KV heads. Each block keeps independent statistics and a separate packed record. Dense CUDA replay writes blocks directly into the destination, reusing contiguous packed data from the arena or prefill groups when available. For an arena prefix with at least 1,024 packed token rows across blocks, batches, and KV heads, replay processes multiple rows per tile. Eligible single-token CUDA decode can append to the dense tail inside the attention kernel. Even at batch size one, SealKV reserves space for the full recent-token window and reuses it for subsequent appends. When the window fills and the packed arena has a free slot, the CUDA encoder can read the oldest 16 tokens directly from matching K/V buffers and write the packed block into that slot. Attention shifts the remaining tokens into a new full-window buffer and appends the new token. Only the populated portion of the buffer participates in attention. If the first ordinary cache update fails, the layer discards the uncommitted initialization so the update can be retried. [SealKV cache](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/gptqmodel/utils/sealkv.py)

For complete CUDA blocks, a fused kernel packs the mean, computes the residual variance and BF16 scales, and runs Viterbi encoding. With matching key/value tensor layouts and at most 512 rows per side, one launch centers and encodes both sides when the K/V bit widths match. Mixed widths use separate launches so each side retains its own reduction order. Each unpaired launch handles up to 4,096 rows for 4-bit codes and up to 2,048 for other widths, subject to the scratch budget. [CUDA sealing and encoding](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/gptqmodel/utils/sealkv_cuda.py)

During dense CUDA replay, the prefill path reconstructs keys and values together and can process up to eight complete encoder groups in one call (up to sixteen from a context length of 32,768 tokens) when their packed storage can be reused. Each replay tile processes multiple token rows. Layers in the same cache also share rotation signs and the codebook when head width and device match. [Prefill replay and codec sharing](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/gptqmodel/utils/sealkv.py)

The grouped FP16/BF16 CUDA path can rotate queries once before the splits from 4096 context tokens for batches of at least eight, head width 128, at least 16 query heads, and two to 16 query heads per KV head. Grouped BF16 decode uses nearest-rounded TF32 operands for the score and value dot products when queries rotate early or the merge applies the inverse rotation. The result rounds to BF16 after the FP32 merge and inverse rotation. [Grouped rotation dispatch](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/gptqmodel/utils/sealkv_cuda.py)

Output-only BF16 CUDA attention uses one packed tile per split. For other eligible calls with head width 128 and at least 16 query heads, the schedule below gives tiles per split for batches up to 32. Below 4,096 tokens, larger batches also use two tiles. [Attention split schedule](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/gptqmodel/utils/sealkv_cuda.py)

| Context tokens | Batch 1 | Batch 2 | Batch 3–6 | Batch 7 | Batch 8–15 | Batch 16–32 |
| --- | --- | --- | --- | --- | --- | --- |
| Below 4,096 | 1 | 2 | 2 | 2 | 2 | 2 |
| 4,096–8,191 | 1 | 2 | 2 | 4 | 4 | 4 |
| 8,192–12,287 | 1 | 4 | 4 | 4 | 4 | 4 |
| 12,288–24,575 | 4 | 4 | 4 | 4 | 4 | 16 |
| 24,576–49,151 | 8 | 8\* | 8\* | 8\* | 16 | 32 |
| 49,152 and above | 8\* | 8\* | 16 | 16 | 32 | 32 |

Cells marked with an asterisk use 16 tiles for K4V2.

For head dimensions of at least 32, packed CUDA attention expands 2-bit key or value codes from 32-bit words in registers. With one or two tiles per split, the kernel loads the neighboring word directly and uses the same expansion for 4-bit codes. With longer strips, it gathers the neighboring word from the words already loaded for 2-bit codes. At head width 128, longer strips use aligned loads for 4-bit keys and values.

At head width 128, SealKV expands 3-bit keys in registers at every strip length for K3V2, K3V3, and K3V4. For 3-bit values, it uses register expansion at every strip length for K3V3, up to eight tiles per split for K2V3, and up to two for K4V3. Beyond those limits, it gathers the value codes from packed words.

At head width 256, SealKV expands 3-bit values in registers at every strip length. It does the same for 3-bit keys with 2-bit or 3-bit values.

Packed CUDA attention reads the shared codebook in BF16 and converts entries to FP32 for reconstruction. Codebook entries already lie on the BF16 grid, so the smaller lookup preserves their values. When either keys or values use two bits, the kernel asks the GPU to keep codebook entries in cache longer. K2V2 also marks packed key and value words for early eviction. [Shared codebook lookup](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/gptqmodel/utils/sealkv.py) · [Packed attention implementation](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/gptqmodel/utils/sealkv_cuda.py)

From a source checkout, time attention and cache updates separately on a supported NVIDIA GPU.

```bash
python scripts/benchmark_sealkv_attention.py --batch 1 8 --context 16384 65536
python scripts/benchmark_sealkv_attention.py --seal-latency --batch 1 8 --bits 2 4
```

Use `--decode-step` to measure a decode step that appends without sealing, `--prefill-seal` to measure initial packed-cache construction, or `--materialize` to measure reconstruction for dense attention. These are separate benchmark modes. Pass `--codebook` to select the shared preset for a run. [Benchmark script](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/scripts/benchmark_sealkv_attention.py)

The attention benchmark compares packed CUDA decode with PyTorch BF16 SDPA and excludes cache updates. Use `--all-pairs` to test every combination of widths selected by `--bits`, `--strip 1 2 4 8` to compare the number of packed tiles per split, or `--cuda-graph` to time graph replay. The sealing benchmark reports append-only latency, the first append that seals a block, and a later seal that can reuse the allocated arena. [Benchmark script](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/scripts/benchmark_sealkv_attention.py)

## Measure KV-cache storage

From the repository root with GPT-QModel installed, run the [calibration driver](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/scripts/calibrate_kv_cache.py) on a local checkpoint that supports the selected policies.

```bash
python scripts/calibrate_kv_cache.py --models /path/to/model \
  --tokens 128 512 1024 --policies dense turbo_k4v4 turbo_k4v2 sealkv_k4v2 \
  --device cuda --json kv-cache.json
```

`--models` accepts one or more paths. The example shows the default token counts, policies and device. The driver loads each model once per policy and uses a fresh cache for each sequence length. Omit `--json` for console output only.

The driver releases its references to the previous cache before measuring the next length. CUDA forward allocation deltas also include activations and workspace.

For dense runs, the console shows two byte counts. The JSON results include their per-layer breakdowns.

- `actual` (`actual_cache_bytes`) counts each retained storage allocation once. `per_layer_actual` assigns shared storage to the first layer that references it. A sliding-window view can keep the entire prefill allocation alive.
- `logical` (`logical_cache_bytes`) counts the visible K/V tensor elements in bytes. Compare `per_layer_logical` with `per_layer_dense_estimate`. Once the window fills, a sliding layer typically keeps one fewer token than the full window budgeted by the estimate.

For TurboQuant and SealKV, the logical fields repeat the measured compressed storage. `dense_estimate_bytes` still uses the dense dtype. For eligible full-attention models, `turboquant_predicted_bytes` gives a separate packed estimate for TurboQuant.

For TurboQuant and SealKV, `per_layer_actual` lists bytes in cache layer order. A `DummyLayer` contributes zero bytes and keeps its position in the list. The driver checks that the entries sum to `actual_cache_bytes` and raises `AssertionError` on a mismatch.

## Apple Silicon MLX generation

Pass either policy when loading a compatible packed, full-attention decoder with `backend="mlx"`.

```python
from gptqmodel import GPTQModel, KVBitsConfig, SealKVConfig

model = GPTQModel.load(
    "./quantized-model",
    backend="mlx",
    kv=SealKVConfig(bits=KVBitsConfig(key=4, value=2)),
)
text = model.generate(prompt="Explain grouped-query attention.", max_new_tokens=64)
```

You can also use `TurboQuantConfig` in the `kv` argument. GPT-QModel creates one cache per decoder layer. Both policies reject sliding-window models. SealKV's packed encoder accepts power-of-two head widths from 8 to 256. TurboQuant requires a power-of-two head width of at least 8.

Use one prompt per call. The MLX adapter creates the cache before its prompt loop and shares it across that call's prompts. Omit `prompt_cache` and `max_kv_size` when a policy is active, since either non-`None` value causes an error. The packed caches support full-attention generation and cannot be trimmed or restored from saved cache state. [MLX generation adapter](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/gptqmodel/utils/mlx.py) · [SealKV cache](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/gptqmodel/utils/sealkv_mlx_cache.py) · [TurboQuant cache](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/gptqmodel/utils/turboquant_mlx.py)

The MLX TurboQuant cache commits new packed data, its token offset, and key-centering state after Metal evaluates the K/V readout. If evaluation raises, the previous cache state remains available and retrying the update appends the tokens once. [TurboQuant update and retry](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/docs/turboquant.md#turboquant-mlx-update-failure-and-retry)

With the MLX GPU active and head width 32, 64, 128, or 256, Metal fuses preparation of the packed block mean and residual during sealing. When using dense attention, eligible decode reconstructs both K and V directly into the attention inputs from up to four packed spans plus the protected first and recent tokens. Single-token decode compacts the packed spans as needed. [MLX cache dispatch](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/gptqmodel/utils/sealkv_mlx_cache.py)

On the MLX Qwen3 decoder, use `SealKVConfig(bits=KVBitsConfig(key=2, value=2))` or `SealKVConfig(bits=KVBitsConfig(key=3, value=2))` for direct packed Metal attention. It activates for unmasked single-token decode from 4,096 total tokens with head width 128, matching FP16 or BF16 query and cache dtypes, and 1, 2, or 4 query heads per KV head. It attends to packed blocks and the protected dense tokens under one softmax. Prefill, other cache settings, and unsupported decode inputs use standard MLX attention with transiently reconstructed K/V. [Qwen3 attention dispatch](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/gptqmodel/models/ports/qwen3/mlx_attention.py) · [Metal tile selection](MLX-Apple-Silicon#sealkv-packed-attention-on-metal)

Qubitium’s QK-Balanced Rate presets (`qk_balanced_rate2()`, `qk_balanced_rate3()`, and `qk_balanced_rate4()`) enable balancing across eligible MLX Qwen3 attention modules with head dimension 128. The `value_contrast_rate2()` preset enables the two-direction fit across eligible full-attention layers. Use a dynamic rule to reproduce the measured layer selection. Hybrid linear-attention layers retain their recurrent caches.

```python
from gptqmodel import GPTQModel, KVBitsConfig, SealKVConfig

# Qwen3-0.6B: balance only the measured layer.
kv = SealKVConfig(bits=KVBitsConfig(key=2, value=2), codebook="cptc-rate2",
                  dynamic={r"+:model\.layers\.0\.self_attn$": {"balance": True}})
model = GPTQModel.load(model_id, backend="mlx", kv=kv)

# Qwen3.6 hybrid: fit only the measured full-attention modules.
kv = SealKVConfig(bits=KVBitsConfig(2, 2), codebook="cptc-rate2", dynamic={
    r"+:language_model\.model\.layers\.(3|7)\.self_attn$": {"two_direction_fit": True},
})
```

[Checkpoint validation](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/docs/sealkv-k2v2-research.md#validating-module-selection-on-checkpoints) · [Qwen4 long-context results](MLX-Apple-Silicon#qwen4-two-direction-fit-at-long-context) · [Encode and decode timings](MLX-Apple-Silicon#two-direction-fit-timing-against-native-k2v2)

The value-scale variants use the same K2V2 cache layout and improved all 60 comparisons against the key-only fit on Qwen4-35B-A3B layers 3 and 7. The results measure attention-output error on fixed activations.

```python
from gptqmodel import SealKVConfig

per_token = SealKVConfig.value_contrast_rate2(value_scales="per-token")
four_token = SealKVConfig.value_contrast_rate2(value_scales="four-token")
```

[Qwen4 value-scale benchmark](MLX-Apple-Silicon#qwen4-value-scale-presets)

### Qwen4 encoder comparisons

The Qwen4 replay covers K2V2, K3V2, K3V3, K4V3, and K4V4. [Five-rate Qwen4 benchmark](MLX-Apple-Silicon#qwen4-encoder-comparison-across-five-rates)

## Source and further reading

- [TurboQuant implementation guide and benchmark results](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/docs/turboquant.md)
- [Runtime cache implementation](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/gptqmodel/utils/turboquant.py)
- [SealKV runtime cache](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/gptqmodel/utils/sealkv.py) · [CUDA kernels](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/gptqmodel/utils/sealkv_cuda.py)
- [MLX/Metal codec](https://github.com/ModelCloud/GPTQModel/blob/ccf72861fcec9970bcd941c20b66d6031bc07bed/gptqmodel/utils/sealkv_mlx.py)
