# TurboQuant and SealKV

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [Enable TurboQuant](#enable-turboquant)
- [Configuration](#configuration)
- [Attention and generation support](#attention-and-generation-support)
- [SealKV](#sealkv)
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

When centering applies, each cache layer averages the first non-empty chunk across its tokens and stores one FP32 vector per batch item and KV head. Later chunks reuse the same mean. FP32 storage protects finite BF16 and FP32 key means beyond FP16's range. During packing, unusually large centered key vectors are halved to leave headroom for FP32 arithmetic. Readout adds the mean in the same units, then restores the original scale before clamping to the cache dtype. Each layer uses an additional `batch_size * kv_heads * head_dim * 4` bytes for the mean, or 4 KiB for one batch item with 8 KV heads and a head dimension of 128. [Centering implementation](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/gptqmodel/utils/turboquant.py)

## Attention and generation support

These options apply to Torch generation. For MLX, see [Apple Silicon MLX generation](#apple-silicon-mlx-generation).

- Use a decoder-only model with at least one standard full-attention dynamic cache layer and a power-of-two attention head dimension of at least eight. Llama 3.1, Llama 3.2, Qwen2.5, and full-attention Qwen3 ports are examples.
- Sliding-window, chunked, and hybrid attention, as well as MLA and compressed or indexed cache layouts, are unsupported. Neither KV compression policy can be enabled together with [LeapQuant](LeapQuant).
- Use eager generation with the default cache implementation or `cache_implementation="dynamic"`. Generation rejects static or offloaded caches, compile requests, assistant decoding, prompt lookup, early-exit decoding, multi-token prediction, and custom generation callbacks. For an eager call, leave `compile_config` unset and use `disable_compile=True` if needed.
- The wrapper reads generation keywords first, then the supplied `generation_config`, then the model defaults. An effective `use_cache=False` bypasses packed cache creation. With caching enabled, a supplied `cache` must be a `TurboQuantDynamicCache` with the same policy as the model. `model.generate()` also accepts `past_key_values` as a legacy spelling.
- Cache keys and values must have matching shapes, devices, and FP16, BF16, or FP32 dtypes. Beam reorder, batch selection, and explicit batch repeats operate on packed data and the frozen key mean. Cache cropping, offloading, and conversion from a prepopulated dense cache are unsupported.

The cache stores packed codes and FP32 per-vector RMS values between attention calls. With QJL enabled, it also stores an FP16 key residual norm and a packed one-bit residual sketch. Each attention layer materializes its keys and values transiently in the activation dtype. If readout fails, the cache restores the sequence length, packed chunks, and centering state from the last successful update.

TurboQuant merges smaller neighboring packed chunks as the cache grows so single-token decoding does not leave a separate packed record for every token. [Packed cache readout](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/gptqmodel/utils/turboquant.py)

For Llama-3.1-8B at 8K context, the reported peak allocation above the pre-forward baseline was 3,100 MiB with the dense cache and 2,320 MiB with 4-bit keys and 3-bit values. The cache payload fell from 1,024 MiB to 244 MiB in that run.

In the reported 32K-token benchmark on Qwen2.5-0.5B with 4-bit keys and values, key centering lowered prefill perplexity from 253.93 to 33.74 with the default QJL key quantizer and from 154.90 to 20.27 with `use_qjl=False`. The dense cache scored 13.77. On Llama-3.1-8B at 4/3 with QJL, prefill perplexity was 7.7089 without centering and 7.7113 with it. [Benchmark protocol and results](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/docs/turboquant.md#validation)

## SealKV

SealKV can reuse a compatible complete CUDA prefill group as the packed decode arena. Batched decode also reuses compatible storage for the protected recent tokens while appending and sealing blocks. Batch reordering and repetition preserve the packed arena, so subsequent decode can continue to use it. [SealKV cache](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/gptqmodel/utils/sealkv.py)

```python
from gptqmodel import GPTQModel, SealKVConfig

policy = SealKVConfig(key_bits=4, value_bits=2)
model = GPTQModel.load("Qwen/Qwen3-0.6B", kv=policy)
output = model.generate("Explain grouped-query attention.", max_new_tokens=64)
```

SealKV keeps the first 128 tokens and up to 256 recent tokens in the input dtype. It compresses the middle into 16-token blocks, with block means and per-token scales stored alongside the packed codes.

| Field | Default | Behavior |
| --- | --- | --- |
| `key_bits`, `value_bits` | `4`, `4` | Independent packed payload widths per coordinate. Each accepts the integers `2`, `3`, and `4`. |
| `seed` | `0` | Integer seed for the rotation signs. |
| `codebook` | `"cptc"` | One codebook shared by keys and values. Choose `"cptc"`, `"cptc-rate2"`, `"cptc-rate3"`, or the QTIP variant `"1mad"`. |
| `fit_value_contrast` | `False` | Experimental seal-time key-scale fit for MLX with `key_bits=2`, `value_bits=2`, and `codebook="cptc-rate2"`. Use `SealKVConfig.value_contrast_rate2()` to select these settings. |

To try the rate-2 CPTC preset, use `SealKVConfig(key_bits=2, value_bits=2, codebook="cptc-rate2")`. For 3-bit keys and 2-bit values, try `key_bits=3, value_bits=2, codebook="cptc-rate3"`. The preset selects a lookup table independently of the two payload widths and requires no calibration. Budget separately for block means, scales, and the first and recent tokens kept in the input dtype. [Preset definitions](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/gptqmodel/utils/sealkv.py) · [SealKV experiments](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/docs/sealkv-k2v2-research.md)

SealKV uses the same full-attention and eager-generation cache requirements described above. With Triton on NVIDIA SM80+ and a power-of-two head width between 8 and 256, CUDA kernels accelerate Viterbi encoding and packed row replay. On Apple Silicon, MLX and Torch MPS caches use the Metal encoder, which updates two adjacent trellis states per thread. Other eligible CUDA configurations and CPU caches use the PyTorch codec. [Apple Silicon codec](MLX-Apple-Silicon#sealkv-on-torch-mps) · [Metal encoder](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/gptqmodel/utils/sealkv_mlx.py)

Native Llama and Qwen3 with eager or SDPA attention can read the packed cache directly during eligible single-token CUDA decode. The fused attention combines compressed blocks with the dense first and recent tokens under one softmax. Prefill, shorter caches, attention-weight requests, and other ports use the ordinary attention implementation with transiently reconstructed K/V. See the [SealKV paper](https://arxiv.org/abs/2612.02036) and [reference benchmarks](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/docs/turboquant.md#sealkv-quality-versus-bf16).

On the packed CUDA path, the kernel adjusts the number of tiles per attention split to the batch size, context length, and K/V widths. Batch-one decode can reuse scratch buffers across layers on the same CUDA stream outside graph capture. Sealing rotates keys and values together when their tensor layouts match. Appending a single sealed block copies it directly into the packed cache arena. Beam reordering and batch repetition can transform up to 128 compatible prefill groups together while keeping their records packed. [CUDA implementation](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/gptqmodel/utils/sealkv_cuda.py) · [Packed batch transforms](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/gptqmodel/utils/sealkv.py) · [PR #8235](https://github.com/ModelCloud/GPTQModel/pull/8235)

CUDA prefill seals complete 16-token blocks in groups capped at 8 to 64 blocks, depending on batch size and the number of KV heads. Each block keeps independent statistics and a separate packed record. Dense CUDA replay writes blocks directly into the destination, reusing contiguous packed data from the arena or prefill groups when available. For an arena prefix with at least 1,024 packed token rows across blocks, batches, and KV heads, replay processes multiple rows per tile. Eligible grouped batch-one decode can append to the dense tail inside the attention kernel when the new token stays within the tail window. If the first ordinary cache update fails, the layer discards the uncommitted initialization so the update can be retried. [SealKV cache](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/gptqmodel/utils/sealkv.py)

For complete CUDA blocks, a fused kernel packs the mean, computes the residual variance and BF16 scales, and runs Viterbi encoding. If FP32 variance overflows, the kernel recomputes the deviation in bounded units. With matching key/value tensor layouts, equal K/V bit widths, and at most 512 rows per side, one launch centers and encodes both sides. The unpaired launch handles up to 4,096 rows for 4-bit codes and up to 2,048 for other widths, subject to the scratch budget. [CUDA sealing and encoding](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/gptqmodel/utils/sealkv_cuda.py)

During dense CUDA replay, the prefill path reconstructs keys and values together and can process up to eight complete encoder groups in one call (up to sixteen from a context length of 32,768 tokens) when their packed storage can be reused. Each replay tile processes multiple token rows. Layers in the same cache also share rotation signs and the codebook when head width and device match. [Prefill replay and codec sharing](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/gptqmodel/utils/sealkv.py)

The grouped FP16/BF16 CUDA path can rotate queries once before the splits from 4096 context tokens for batches of at least eight, head width 128, at least 16 query heads, and two to 16 query heads per KV head. Grouped BF16 decode uses nearest-rounded TF32 operands for the score and value dot products when queries rotate early or the merge applies the inverse rotation. The result rounds to BF16 after the FP32 merge and inverse rotation. [Grouped rotation dispatch](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/gptqmodel/utils/sealkv_cuda.py)

For eligible head-width-128 CUDA calls with at least 16 query heads, K4V2 uses 16 packed tiles per attention split at batches 2–8 from 24,576 to fewer than 49,152 context tokens. From 49,152 through 65,536 tokens, batch two uses 16 tiles for K4V2 and eight for the other K/V bit-width pairs. [Attention split schedule](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/gptqmodel/utils/sealkv_cuda.py)

From a source checkout, time attention and cache updates separately on a supported NVIDIA GPU.

```bash
python scripts/benchmark_sealkv_attention.py --batch 1 8 --context 16384 65536
python scripts/benchmark_sealkv_attention.py --seal-latency --batch 1 8 --bits 2 4
```

Use `--decode-step` to measure a decode step that appends without sealing, `--prefill-seal` to measure initial packed-cache construction, or `--materialize` to measure reconstruction for dense attention. These are separate benchmark modes. Pass `--codebook` to select the shared preset for a run. [Benchmark script](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/scripts/benchmark_sealkv_attention.py)

The attention benchmark compares packed CUDA decode with PyTorch BF16 SDPA and excludes cache updates. Use `--all-pairs` to test every combination of widths selected by `--bits`, `--strip 1 2 4 8` to compare the number of packed tiles per split, or `--cuda-graph` to time graph replay. The sealing benchmark reports append-only latency, the first append that seals a block, and a later seal that can reuse the allocated arena. [Benchmark script](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/scripts/benchmark_sealkv_attention.py)

## Apple Silicon MLX generation

Pass either policy when loading a compatible packed, full-attention decoder with `backend="mlx"`.

```python
from gptqmodel import GPTQModel, SealKVConfig

model = GPTQModel.load(
    "./quantized-model",
    backend="mlx",
    kv=SealKVConfig(key_bits=4, value_bits=2),
)
text = model.generate(prompt="Explain grouped-query attention.", max_new_tokens=64)
```

You can also use `TurboQuantConfig` in the `kv` argument. GPT-QModel creates one cache per decoder layer. Both policies reject sliding-window models. SealKV's packed encoder accepts power-of-two head widths from 8 to 256. TurboQuant requires a power-of-two head width of at least 8.

Use one prompt per call. The MLX adapter creates the cache before its prompt loop and shares it across that call's prompts. Omit `prompt_cache` and `max_kv_size` when a policy is active, since either non-`None` value causes an error. The packed caches support full-attention generation and cannot be trimmed or restored from saved cache state. [MLX generation adapter](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/gptqmodel/utils/mlx.py) · [SealKV cache](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/gptqmodel/utils/sealkv_mlx_cache.py) · [TurboQuant cache](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/gptqmodel/utils/turboquant_mlx.py)

With the MLX GPU active and head width 32, 64, 128, or 256, Metal fuses preparation of the packed block mean and residual during sealing. When using dense attention, eligible decode reconstructs both K and V directly into the attention inputs from up to four packed spans plus the protected first and recent tokens. Single-token decode compacts the packed spans as needed. [MLX cache dispatch](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/gptqmodel/utils/sealkv_mlx_cache.py) · [Metal preparation measurements](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/docs/sealkv-k2v2-research.md#fused-prefill-preparation-on-metal)

On the MLX Qwen3 decoder, use `SealKVConfig(key_bits=2, value_bits=2)` or `SealKVConfig(key_bits=3, value_bits=2)` for direct packed Metal attention. It activates for unmasked single-token decode from 4,096 total tokens with head width 128, matching FP16 or BF16 query and cache dtypes, and 1, 2, or 4 query heads per KV head. It attends to packed blocks and the protected dense tokens under one softmax. A four-query-head group can use FP32 Metal matrix accumulation on long contiguous packed spans. Prefill, other cache settings, and unsupported decode inputs use standard MLX attention with transiently reconstructed K/V. [Qwen3 attention dispatch](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/gptqmodel/models/ports/qwen3/mlx_attention.py) · [Metal measurements](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/docs/sealkv-k2v2-research.md#packed-metal-attention-on-qwen3)

For experimental QK balancing, pass `kv=SealKVConfig.qk_balanced_rate2()`, `kv=SealKVConfig.qk_balanced_rate3()`, or `kv=SealKVConfig.qk_balanced_rate4()` when loading a Qwen3 MLX decoder with head width 128. These select K2V2 with `cptc-rate2`, K3V3 with `cptc-rate3`, and K4V4 with `cptc`, respectively. Each takes an optional keyword-only `seed` that defaults to `0`. The presets balance the first layer’s paired query and key normalization gains for prefill and decode, with no calibration data required. Rate 2 can use the packed Metal attention path above. Rates 3 and 4 replay packed cache blocks to standard MLX attention. [Preset definitions](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/gptqmodel/utils/sealkv.py) · [Qubitium’s SealKV QK-Balanced Rate research](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/docs/sealkv-k2v2-research.md#checkpoint-only-balancing-of-rope-pairs)

For experimental SealKV Value-Contrast Rate-2, pass `kv=SealKVConfig.value_contrast_rate2()` with `backend=BACKEND.MLX`. The preset uses 2-bit keys and values, the shared `cptc-rate2` codebook, and an optional keyword-only `seed` that defaults to `0`. It uses two directions from the current value block to refit the existing BF16 key scales at seal time. The packed format and decode path are the same as for shared rate-2, and the fit needs no calibration dataset. [Preset definition](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/gptqmodel/utils/sealkv.py) · [Value-Contrast Rate-2 measurements](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/docs/sealkv-k2v2-research.md#value-contrast-rate-2)

On Metal, MLX compiles the full sealing step. When sealing a single 16-token block, it encodes keys and values together before fitting the key scales. Multi-block seals encode the two streams separately. [MLX sealing code](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/gptqmodel/utils/sealkv_mlx_cache.py) · [Apple Silicon timings](MLX-Apple-Silicon#two-direction-fit-timing-against-native-k2v2)

For the mlx-lm Qwen3.5 MoE model class, which also loads Qwen3.6-35B-A3B, the preset fits full-attention layers 3 and 7 using zero-based layer indices. Other full-attention layers use shared rate-2, and linear-attention layers keep their recurrent caches. Supported non-hybrid MLX decoders apply the fit in every layer. [MLX cache selection](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/gptqmodel/utils/sealkv_mlx_cache.py)

## Source and further reading

- [TurboQuant implementation guide and benchmark results](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/docs/turboquant.md)
- [Runtime cache implementation](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/gptqmodel/utils/turboquant.py)
- [SealKV runtime cache](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/gptqmodel/utils/sealkv.py) · [CUDA kernels](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/gptqmodel/utils/sealkv_cuda.py)
- [MLX/Metal codec](https://github.com/ModelCloud/GPTQModel/blob/30e3ff4631aff57ba2d090a130f493411c3e1372/gptqmodel/utils/sealkv_mlx.py)
