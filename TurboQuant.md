# TurboQuant

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [Enable TurboQuant](#enable-turboquant)
- [Configuration](#configuration)
- [Attention and generation support](#attention-and-generation-support)
- [Source and further reading](#source-and-further-reading)

</details>
<!-- navigation:end -->

TurboQuant compresses the key/value cache that grows with context during standard softmax attention. Enable it per loaded model for generation with dense or quantized weights. The policy lives in memory for the current session. Saved weights and checkpoint metadata are unchanged.

## Enable TurboQuant

```python
from gptqmodel import GPTQModel, TurboQuantConfig

policy = TurboQuantConfig(key_bits=4, value_bits=3)
model = GPTQModel.load("Qwen/Qwen3-0.6B", kv_quant=policy)
output = model.generate("Explain grouped-query attention.", max_new_tokens=64)
```

TurboQuant is off by default. Call `model.enable_kv_quant(policy)` to enable it after loading or `model.enable_kv_quant(None)` to use the ordinary cache for new generations. Set the policy before creating the cache. If you manage `past_key_values` yourself, create a `TurboQuantDynamicCache` with `gptqmodel.utils.turboquant.make_turboquant_cache(model.config, policy)` before the first call and reuse it with the same policy.

## Configuration

| Field | Default | Behavior |
| --- | --- | --- |
| `key_bits` | `4` | Total key bit budget. Accepts `2`, `3`, or `4`. With QJL enabled, one bit is reserved for the residual sketch. |
| `value_bits` | `4` | Value codebook bit budget. Accepts `2`, `3`, or `4`. |
| `use_qjl` | `True` | Use a one-bit QJL residual sketch for keys. Set `False` to use the full key budget for the ordinary codebook. |
| `seed` | `0` | Integer seed for the randomized Hadamard sign patterns. |
| `codebook` | `"beta"` | Use the spherical-coordinate density with `"beta"` or the Gaussian alternative with `"gaussian"`. |

## Attention and generation support

- Use a decoder-only model with at least one standard full-attention dynamic cache layer and a power-of-two attention head dimension of at least eight. Llama 3.1, Llama 3.2, and full-attention Qwen3 ports are examples.
- Sliding-window attention, combined linear/full-attention cache layers, and MLA or compressed/indexed cache layouts are unsupported. TurboQuant and [LeapQuant](LeapQuant) cannot be enabled together.
- Use eager generation with the default cache implementation or `cache_implementation="dynamic"`. Static or offloaded caches, compiled generation, assistant decoding, and prompt lookup are unsupported. Use `disable_compile=True` if the generation configuration otherwise requests compilation. `use_cache=False` bypasses TurboQuant.

The cache stores packed codes and per-vector norms between attention calls. Each call materializes dense keys and values transiently in the activation dtype for the port's normal attention implementation. Packed storage reduces the retained cache footprint. Peak memory also includes the temporary dense tensors.

## Source and further reading

- [TurboQuant implementation guide and benchmark results](https://github.com/ModelCloud/GPTQModel/blob/1f5f2ffdb76c3e4af1aa24e54734b0470c43cb6b/docs/turboquant.md)
- [Runtime cache implementation](https://github.com/ModelCloud/GPTQModel/blob/1f5f2ffdb76c3e4af1aa24e54734b0470c43cb6b/gptqmodel/utils/turboquant.py)
