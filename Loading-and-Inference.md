# 💬 Loading and Inference

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [Overview](#overview)
- [🧭 Choose the right loading intent](#-choose-the-right-loading-intent)
- [🚀 Use it: load, generate, then check the result](#-use-it-load-generate-then-check-the-result)
- [Workflow at a glance](#workflow-at-a-glance)
- [Tokenizers and generation](#tokenizers-and-generation)
- [Standalone 4-bit inference](#standalone-4-bit-inference)
- [🔬 Go deeper: loader contracts and runtime details](#-go-deeper-loader-contracts-and-runtime-details)
- [Concepts](#concepts)
- [`GPTQModel.load`](#gptqmodelload)
- [Explicit loader entry points](#explicit-loader-entry-points)
- [Post-quantization projection fusion](#post-quantization-projection-fusion)
- [How quantized-checkpoint detection works](#how-quantized-checkpoint-detection-works)
- [Nested checkpoints and source trust](#nested-checkpoints-and-source-trust)
- [Checkpoint artifact checks](#checkpoint-artifact-checks)
- [GGUF identifier normalization](#gguf-identifier-normalization)
- [RoPE configuration compatibility](#rope-configuration-compatibility)
- [Loading adapters safely](#loading-adapters-safely)
- [Concurrent loading and state validation](#concurrent-loading-and-state-validation)
- [Requirements and compatibility boundaries](#requirements-and-compatibility-boundaries)
- [Environment variables and inference controls](#environment-variables-and-inference-controls)
- [Pitfalls and troubleshooting](#pitfalls-and-troubleshooting)
- [Source files](#source-files)
- [See also](#see-also)

</details>
<!-- navigation:end -->

<a id="loading-and-inference"></a>

Load the checkpoint you actually have, pick a compatible runtime, and generate text without starting a quantization job. **For:** application developers and anyone validating a saved model.

## Overview

`GPTQModel.load()` is the public entry point for saved quantized checkpoints, dense inference/evaluation, and source models prepared for quantization. It inspects the checkpoint and dispatches to `from_quantized()` or `from_pretrained()`; these two paths have different device, tokenizer, adapter, and backend behavior. Supplying a `QuantizeConfig` does not itself quantize weights: quantization is a separate `model.quantize(...)` operation.

This reference describes source revision [`814e5240f`](https://github.com/ModelCloud/GPTQModel/tree/814e5240f2aa9b5c9015c2681931af5a9670d38d). See [Installation and Quickstart](Installation-and-Quickstart) for installation and [Quantization Lifecycle](Quantization-Lifecycle) for source-model preparation and quantization.

## 🧭 Choose the right loading intent

| What you have | Use this when | Consider another path when |
| --- | --- | --- |
| Saved quantized checkpoint | `GPTQModel.load(path)` detects its saved configuration | You want to change its bits or layout; a new config does not rewrite stored tensors |
| Local checkpoint for a supported standalone decoder | [Use the standalone API](#standalone-4-bit-inference) for checkpoint conversion or loading without Transformers | You need the wider model registry, device placement, or tokenizer integration of `GPTQModel.load()` |
| Dense model for inference/baseline | `GPTQModel.load(path, quantize_config=None, device="accel:0")` | You intend to quantize; supply a method config before loading |
| Source model for quantization | `GPTQModel.load(path, quantize_config=...)`, then `model.quantize(...)` | You already have the final packed artifact |
| Published DeepSeek V4.1 Flash / Flash-1017 | [Use its dedicated loader](DeepSeek-V4.1-Flash-Module-Inventory#load-a-checkpoint) for indexed block-32 FP8/FP4 weights | You need padding, disk placement, adapters, or projection fusion |
| External engine | Select a compatible `BACKEND.VLLM`/`SGLANG` environment | You need that engine's HTTP server; these adapters do not start it |

**Prerequisites:** install a matching Torch/runtime build, obtain checkpoint access, and check the saved format against the [backend matrix](Inference-Backends). `AUTO` chooses among compatible installed implementations; it neither installs dependencies nor makes an unsupported model/shape/device valid. NVIDIA CUDA and AMD ROCm have distinct kernel contracts even though HIP uses Torch's `cuda:N` names.

## 🚀 Use it: load, generate, then check the result

### Basic quantized inference

```python
from gptqmodel import GPTQModel

model = GPTQModel.load(
    "ModelCloud/Llama-3.2-1B-Instruct-gptqmodel-4bit-vortex-v2.5",
    device="cuda:0",
)

output_ids = model.generate(
    "The capital city of France is",
    max_new_tokens=32,
    do_sample=False,
)
print(model.tokenizer.decode(output_ids[0], skip_special_tokens=True))
```

Native causal-model generation normally returns prompt plus continuation. Slice by the tokenized prompt length when only the continuation is wanted. Do not assume the same return type for every external runtime; see [Serving](Serving).

### Source-model loading is not inference-checkpoint detection bypass

```python
from gptqmodel import CalibrationConfig, GPTQModel, QuantizeConfig

model = GPTQModel.load(
    "/path/to/source-model",
    quantize_config=QuantizeConfig(bits=4, group_size=128),
)
# Quantize separately with a representative calibration dataset.
# model.quantize(CalibrationConfig(dataset=calibration_dataset), ...)
```

If `load()` detects an already-quantized checkpoint, supplying a non-`None` `quantize_config` raises `ValueError`. Omit it to use the settings stored in the checkpoint, or pass an unquantized source to quantize. Recognized native FP8/NVFP4 formats can still enter the source/re-quantization path; `AutoModuleDecoderConfig` does not let an ordinary packed GPTQ/AWQ checkpoint bypass detection. Lazy source access preserves checkpoint-native names and conversion relationships through replay and export without eagerly dequantizing and caching the whole model. See [native EXL3 export](Model-Definitions-and-Module-Tree#native-exl3-passthrough).

The bundled XVERSE loader honors `xverse_rope_persistent` in the checkpoint config. When absent, it checks the first available weight index (`model.safetensors.index.json`, then `pytorch_model.bin.index.json`) for keys ending in `.self_attn.rotary_emb.inv_freq` to determine whether to persist the rotary frequencies. Without an index, dense models default to persistent frequencies and MoE models to nonpersistent frequencies. The loader ignores the checkpoint’s private `_attn_implementation` hint. [XVERSE configuration](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/xverse/configuration_xverse.py)

For calibrated GPTQ or AWQ on causal XLM and ProphetNet, use the released checkpoint keys as published. Lazy loading resolves XLM's attention, MLP, and norm tensors from `transformer.attentions.{i}`, `transformer.ffns.{i}`, and `transformer.layer_norm1.{i}` / `transformer.layer_norm2.{i}`. For ProphetNet it resolves the runtime `mlp` and `mlp_layer_norm` from the published `feed_forward` and `feed_forward_layer_norm` keys. [XLM key map](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/xlm_causal/__init__.py) · [Checkpoint aliases](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/checkpoint_keys.py) · [Quantization round-trip tests](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_seq_decoder_quantization.py)

The bundled Zamba2 port can load checkpoints with `use_shared_attention_adapter=True`. It builds the per-layer adapters from the registered `q`, `k`, and `v` projections and adds their outputs to the base projections in shared attention. The config defaults to `use_shared_attention_adapter=False` and `adapter_rank=128`. [Zamba2 config](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/zamba2/configuration_zamba2.py) · [Shared attention](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/zamba2/modeling_zamba2.py)

The bundled Bailing Hybrid and OLMo Hybrid models both use an embedding multiplier of `1.0` in their shared forward path, preserving the scale of their token embeddings. [Bailing Hybrid model](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/bailing_hybrid/modeling_bailing_hybrid.py) · [OLMo Hybrid model](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/olmo_hybrid/modeling_olmo_hybrid.py)

The bundled Bamba, Bailing Hybrid, and OLMo Hybrid ports track cached tokens across their attention and recurrent or linear-attention layers, allowing generation with `use_cache=True`. Mellum applies its final RMSNorm before the language-model head. [Bamba](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/bamba/__init__.py) · [Bailing Hybrid](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/bailing_hybrid/modeling_bailing_hybrid.py) · [OLMo Hybrid](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/olmo_hybrid/modeling_olmo_hybrid.py) · [Mellum](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/mellum/__init__.py)

The bundled Laguna port loads the final RMSNorm from `model.norm` and applies it before the language-model head. GPT-2 and GPTBigCode initialize the attention output projection and MLP down projection with residual scaling when constructing a model from config. [Laguna decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/laguna/modeling_laguna.py) · [GPT-2 initialization](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/gpt2/modeling_gpt2.py) · [GPTBigCode initialization](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/gpt_bigcode/modeling_gpt_bigcode.py)

When constructing a bundled model that uses the generic initializer, a present `initializer_range` takes precedence and falls back to `0.02` if zero or null. If the field is absent, the initializer checks `init_std`, then `initializer_factor`, then the text config's `initializer_range` with a default of `0.02`. The generic initializer uses Xavier uniform weights and zero bias for LSTM layers. [Bundled model initializer](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/runtime/model_base.py)

The bundled Kimi Linear full-attention layer supports forward calls with its optional output gate absent. [Kimi Linear attention](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/kimi_linear/modeling_kimi_linear.py)

Bundled checkpoint converters resolve released projection names against the receiving model. For example, a converter targeting `attn.q_proj` can load into `self_attn.q` when the model registers that path. Models that require a rotary embedding permutation apply it to both `q_proj` and `k_proj` and their short names `q` and `k`. [Target mapping](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/auto/checkpoint.py) · [RoPE conversion](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/runtime/conversion_ops.py)

The bundled loader accepts released checkpoint names for three hybrid decoders. [Checkpoint mapping and loading tests](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_hybrid_decoder_released_keys.py)

- RecurrentGemma maps `temporal_block.q_proj` and `temporal_block.o_proj` to `temporal_block.q` and `temporal_block.out`.
- RWKV maps the time-mixing block from `attention` to `mixer` and the channel-mixing block from `feed_forward` to `mlp`.
- Reformer maps `attention.self_attention` to `self_attn.attention` and `feed_forward.dense.dense` to `mlp.dense.up`. It ignores legacy attention mask constants and uses `lm_head.bias` only when `lm_head.decoder.bias` is absent.

Dory's loader resolves the released attention and feed-forward keys from separate `backbone.layers` entries. The released layout uses `q_proj`, `k_proj`, `v_proj`, `o_proj`, and `g_proj` for attention and `gate_proj`, `up_proj`, and `down_proj` for the feed-forward block. The standalone loader uses the same mapping, and GPT-QModel uses its inverse for released-layout export. [Dory checkpoint mapping](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/dory.py) · [Dory export mapping](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/definitions/dory.py)

The bundled Molmo3 loader accepts released names such as `self_attn.q_proj` and `image_projector.gate_proj` and maps them to `self_attn.q` and `image_projector.gate`. It also splits fused `att_proj.weight` into query, key, and value weights. [Molmo3 checkpoint mapping](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/molmo3/checkpoint.py)

HY-V4 and HY-V4-VL resolve released tensor names against the model after renaming the enclosing modules. In standalone conversion, HY-V4 maps `model.embed_tokens.weight` to `model.token_embedding.weight`, and HY-V4-VL accepts `dense_h_to_4h` and `dense_4h_to_h` in the vision MLP. [HY-V4](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/hy_v4/__init__.py) · [HY-V4-VL](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/hy_v4_vl/modeling.py) · [Standalone text](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/hy_v4.py) · [Standalone vision](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/hy_v4_vl.py)

### Dense inference and evaluation without quantization

Use `quantize_config=None` to load an ordinary dense model for inference or evaluation. The architecture loads on CPU first, and GPT-QModel applies the requested placement. With neither `device` nor `placement`, dense loading uses `accel:auto`. A saved quantized checkpoint still follows the quantized loading path.

```python
baseline = GPTQModel.load(
    "/path/to/dense-source-model",
    quantize_config=None,
    device="accel:0",
)
```

Use `device="cpu"` for a CPU baseline or pass a concrete accelerator to place the full model there. See [placement options](#device-placement) for sharding or offload.

Eager and lazy loaders rebuild non-persistent buffers such as CLIP’s `position_ids` using a module-specific initializer or by constructing a matching module on CPU. When a constructor needs `config`, the loader checks the owning module first, then its nearest configured ancestor, then the root and fallback configs. This lets nested towers rebuild rotary buffers using their own settings. You can omit these buffers from the checkpoint. The loaders preserve existing values and shared storage between views. If a required value cannot be rebuilt or its shape differs from the expected shape, loading raises `NonPersistentBufferError` with the module path and buffer name. [Buffer restoration](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/structure.py#L906-L1161) · [Checkpoint loading](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/runtime/checkpoint_io.py#L827-L885)

When loading legacy Nemotron Omni checkpoints, the loader resolves attention names such as `attn.proj` for `self_attn.out`. It can also populate individual expert projections from fused `experts.up` and `experts.gate` banks. [Checkpoint translation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/weight_loader/translate.py)

### Activation dtype

The bundled GPT-OSS model keeps its decoder-block and final normalization weights in FP32 when loading the checkpoint, including when other weights load at a lower precision. RMSNorm returns activations in their input dtype, so FP16 inputs stay FP16 through normalization. [GPT-OSS model](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/gpt_oss/modeling_gpt_oss.py)

Choose the activation dtype when loading. The first eager forward locks the input dtype of quantized linear kernels, including EXL3 and native-checkpoint `TorchFP4Linear`, and fused projections check the locks of their source modules. A later input with a different dtype raises `RuntimeError`. A cast that changes a locked parameter or buffer's dtype also raises. An explicit cast to a different activation dtype raises even when the stored operands already have the requested dtype. A device move that preserves tensor dtypes is allowed by the lock. A quantized linear returns the input dtype unless its documented role requires a wider output.

Casting a model before the first forward preserves the stored dtypes of packed linear buffers declared as checkpoint-exact. Examples include Tetra's FP32 buffers, SINQ's `scales`, `sinq_scale`, `sinq_zero`, and bias, TWLA's scales, shifts, rotation factors, and clipping multiplier, and CPTC's bias. [Packed buffer cast implementation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/nn_modules/qlinear/_numerics.py)

To change dtype after a forward, reload the model with the desired `dtype` or build a fresh module. If a whole-model cast raises, reload before continuing because modules visited earlier in the cast may already have changed dtype. [Forward dtype contract](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/contracts/kernel/forward-dtype.md)

### ✅ A useful first-run checklist

1. Confirm which path loaded: dense, quantized native, or an external engine. Inspect the load logs and saved quantization config; a plausible reply is not evidence that the requested kernel ran.
2. Use a short greedy prompt first. Native generation usually includes prompt tokens; SGLang returns text, and MLX has its own text-return contract.
3. For an instruct model, apply its chat template explicitly. Compare exact prompt IDs against the dense baseline before diagnosing quality loss.
4. Only then increase batch/context size or add adapters, fusion, or multi-GPU placement. Those features have separate compatibility and memory requirements.

Next: [evaluate quality](Evaluation), [serve an API](Serving), or [plan memory and devices](Memory-Offload-and-Multi-GPU).


Public source for this guide: [gptqmodel/models/auto.py](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/auto.py) · [gptqmodel/models/loader.py](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/loader.py) · [gptqmodel/models/base.py](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/base.py). Examples and declarations target [revision `814e5240f`](https://github.com/ModelCloud/GPTQModel/tree/814e5240f2aa9b5c9015c2681931af5a9670d38d); source citations below use the same implementation revision.

<!-- workflow:start -->
## Workflow at a glance

![Loading intents and dispatch. Checkpoint detection distinguishes dense, source, and saved quantized models.](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/loading-and-inference.svg)

**Reading the diagram:** Alternative intents, not sequential phases. Detected quantized inputs normally take from_quantized even when QuantizeConfig is supplied; native-float source exceptions are documented in the page.

<details>
<summary>Text version of the workflow</summary>

- **Dense inference:** Dense checkpoint → No QuantizeConfig → Apply placement → Native generation.
- **Prepare quantization:** Source checkpoint → Supply QuantizeConfig → from_pretrained → Ready to quantize.
- **Saved quantized model:** Recognized metadata → from_quantized → Initialize runtime → Runtime generation.

</details>

[Open full-size SVG](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/loading-and-inference.svg)
<!-- workflow:end -->

## Tokenizers and generation

Ricursive Ripple (`model_type="ricursive"`) uses the bundled model and tokenizer. The port uses Transformers 5.26 cache and mask APIs. Its model config controls MLP row chunking with `mlp_chunk_size` (default 2048, zero disables it), and `logits_to_keep` limits the projected positions during unlabeled generation. See [Ricursive runtime behavior](Model-Definitions-and-Module-Tree#ricursive-ripple).

Falcon's bundled port uses the same model class for RoPE and ALiBi. For ALiBi checkpoints, use `attn_implementation="eager"` or `"sdpa"`. The port adds the position bias to the causal mask and rejects Flash Attention for those checkpoints. [Falcon implementation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/falcon/modeling_falcon.py)

On the bundled Kimi K3, LocateAnything and OpenVLA models, `set_decoder(replacement)` replaces the module at `language_model.model` used by the forward pass. Save the original with `get_decoder()` before swapping if you want to restore it later. [Decoder replacement tests](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_multimodal_decoder_replacement.py)

### Tokenizer ownership

`load_hf_tokenizer()` selects the bundled tokenizer for ported checkpoints and uses the bundled Tokenicer wrapper for normalization. `BaseQModel` stores the Tokenicer wrapper on `model.tokenizer`. The underlying wrapped model's `.tokenizer` holds the tokenizer itself. See [tokenizer normalization](HuggingFace-Integration#tokenizer-normalization).

Importing `gptqmodel` defers loading Tokenicer. Tokenicer remains an installed dependency and loads on demand for operations such as screening checkpoint chat templates, compiling calibration templates, and reading native tokenizer assets that use its engines. [Package requirements](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/requirements.txt) · [Template screening](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/artifact_security.py) · [Calibration rendering](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/calibration.py)

| Setting | Behavior |
|---|---|
| Supplied tokenizer | `GPTQModel.load(..., tokenizer=...)` uses the supplied tokenizer on the standard source and quantized loaders and on [DeepSeek V4.1 Flash](DeepSeek-V4.1-Flash-Module-Inventory#load-a-checkpoint). Pass a compatible `PreTrainedTokenizerBase` object, such as the result of `AutoTokenizer.from_pretrained()` for the original source model. Omitting `tokenizer` or passing `None` uses the checkpoint's tokenizer. The standard `quantize()` API also accepts `tokenizer=...`. |
| `tokenizer_trust_remote_code` | Separate tokenizer custom-code request in `from_pretrained()` or `from_quantized()`. It defaults to the original model-trust request, which `load()` passes explicitly. Executing checkpoint tokenizer Python also requires the [checkpoint Python permission](HuggingFace-Integration#model-ports-and-checkpoint-python). |
| Pad/EOS metadata | Tokenicer uses the tokenizer's valid pad token or falls back to its EOS metadata, then aligns the model config's `pad_token_id`. The standard loader preserves a `pad_token_id` declared in the checkpoint's `generation_config.json`, including explicit `null`, even when you pass `quantize_config=`. If you explicitly supply a tokenizer with a pad ID, that ID takes precedence in the loaded generation config. |
| Chat template | Plain string `generate()` tokenizes text; it does not automatically turn it into a chat conversation. Apply the model's template explicitly. |

For models that require a text tokenizer, the standard loaders raise `ValueError` if the checkpoint has no usable tokenizer. This includes an effectively empty tokenizer that Transformers might construct from the model config alone. Restore the tokenizer assets for that checkpoint or pass the matching source tokenizer object when loading. Models such as Decision Transformer that consume named tensors can load without a tokenizer. [Tokenizer validation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/hf.py) · [Loader](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/loader.py)

For BlenderBot Small, the legacy tokenizer can use TokeNicer's already-loaded compiled pair engine for ASCII word merges. It keeps the Python merge path for non-ASCII words or when the compiled engine is unavailable. In Qwen's package-owned ByteLevel tokenizer path, `convert_tokens_to_string()` preserves the decode cache, and warm or short decodes can proceed while a cache table is being built. [BlenderBot Small tokenizer](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/legacy_bpe.py) · [Owned ByteLevel decode](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/owned_bytelevel.py)

When a model type registers a generic tokenizer backend and the checkpoint declares a different class, the native loader prefers the serialized `tokenizer.json`. Without that file, it can use a recognized class declared in `tokenizer_config.json` or the model config. For example, Granite checkpoints that declare `GPT2Tokenizer` can load `vocab.json` and `merges.txt`. [Tokenizer class selection](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/auto/__init__.py#L644-L672)

### `BaseQModel.generate`

```python
def generate(self, inputs=None, **kwargs):
    ...
```

Generation normally runs under `torch.inference_mode()`. XLA devices and models with GPT-QModel `CpuOffload` or `AlignDevicesHook(offload=True)` use `torch.no_grad()`. This preserves version counters when offload hooks rematerialize layer tensors, so an ordinary forward can still follow `generate()`. If `pad_token_id` is omitted or `None`, the wrapper supplies the tokenizer's ID as a per-call argument when it has a tokenizer. Pass a concrete `pad_token_id` to override that argument. Dispatch differs by execution path:

| Input/path | Behavior |
|---|---|
| Native text string | Tokenizes with `return_tensors="pt"`, `padding=True`, `padding_side="left"`, normalizes the attention mask, and moves inputs to the prompt device. |
| Native list of strings | Batched tokenization with the same padding and device policy. |
| Tensor/token mapping | Normalizes supported higher-rank attention masks, then delegates to native generation. Place caller-provided tensors and mappings on the intended input device before passing them in. |
| String without a tokenizer | Raises rather than guessing a tokenizer. |
| Runtime with `_runtime_generate` | Delegates to the engine-specific generation adapter. Native Transformers' entire generation API is not guaranteed there. |

For text prompts, GPT-QModel uses the model device when it is materialized. If that device is `meta`, as with whole-model disk offload, it uses the input embedding hook's execution device. If the hook has no execution device, it tries the first materialized parameter or buffer and then CPU. See the [generation implementation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/base.py).

Native generation kwargs are passed to the underlying model. For external vLLM/SGLang, use supported sampling parameters and `max_new_tokens`, not Transformers' prompt-inclusive `max_length`. See [Serving](Serving) for the conversion tables and return types.

For a model already resident on one accelerator, dispatch omits redundant per-layer alignment hooks to avoid retaining GPU tensors through reference cycles. Place tensors on the execution device before a direct forward such as `model.model(**inputs)`; do not rely on a hook to move CPU inputs. The string-based `generate()` path above still tokenizes and moves its inputs. Multi-device and offload maps retain placement hooks. See [load-time memory ownership](Memory-Offload-and-Multi-GPU#quantized-checkpoint-loading-and-dispatch).

### LeapQuant recurrent-state quantization

The bundled FalconMamba port preserves convolution history and recurrent state when continuing from cache with multiple new tokens. Its padding mask also applies to batch-of-one and single-token calls. [FalconMamba cache and mask handling](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/falcon_mamba/modeling_falcon_mamba.py)

FalconMamba's `use_associative_scan` config defaults to `True`. On NVIDIA CUDA with gradients disabled, queries of at least 64 tokens use a parallel scan in windows of up to 256 tokens, carrying the recurrent state between windows. Set `use_associative_scan=False` to select the sequential recurrence for all queries. [Config](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/falcon_mamba/configuration_falcon_mamba.py) · [Scan dispatch](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/falcon_mamba/modeling_falcon_mamba.py)

Use `GPTQModel.load(..., state_quant=LeapQuantConfig())` to compress recurrent linear-attention state on native Kimi K3, dense Qwen3.5, and GLM-5.3 ports with eligible layers. Leave `cache_implementation` at the port's default and use unpadded input. See [LeapQuant](LeapQuant) for configuration, supported ports, and cache limits.

<a id="turboquant-kv-cache-quantization"></a>

### TurboQuant and SealKV KV-cache quantization

Pass `kv=TurboQuantConfig()` or `kv=SealKVConfig()` to `GPTQModel.load` to compress the KV cache for supported decoder-only softmax attention. For Torch eager generation, use the default cache selector or `cache_implementation="dynamic"`. If supplying an existing cache, build it with the model's policy. An effective `use_cache=False` skips cache creation on this path. [Torch generation requirements](TurboQuant#attention-and-generation-support)

On Apple Silicon, both policies also work with `backend="mlx"` for compatible packed, full-attention decoders. Generate one prompt per call and leave `prompt_cache` and `max_kv_size` unset. [MLX generation example and limits](TurboQuant#apple-silicon-mlx-generation)

### Continuous generation

For a supported native generation model resident on one device, `model.continuous_batcher()` admits requests between decode steps. Use `model.continuous_dispatch()` to step the dispatcher yourself. The scheduler requires unquantized KV, can reuse complete pages for eligible text prefixes, and accepts processor or encoder inputs on compatible models. See the [API, defaults, and eligibility](Serving#continuous-generation).

### Static-cache generation and compilation

The bundled `DynamicSlidingWindowLayer` normally keeps up to `sliding_window - 1` past tokens. With `sliding_window=1`, the current forward sees the incoming tokens and the layer retains no K/V storage for the next step. If you enable past recording with `activate_past_recording()`, use `crop(0)` to trim the recorded states to the working window or a negative count such as `crop(-1)` to discard the newest token before trimming.

On an untouched or reset layer, `crop(0)` and negative crop counts leave the cache empty. Positive counts raise `ValueError`. [Sliding-window cache implementation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/runtime/cache.py#L276-L420)

When `transformers.cache_utils` is loaded, model-specific caches pass `isinstance` checks against their nearest matching Transformers base class. For example, a subclass of the bundled `DynamicCache` satisfies both the Transformers `DynamicCache` and `Cache` checks. [Cache compatibility](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/runtime/cache.py#L46-L74)

DeepSeek V2 and EXAONE restore caller-supplied caches if a forward pass fails. Both require exact classes from GPT-QModel or `transformers.cache_utils` and reject subclasses and offloaded caches before writing. If the cache creates layers lazily, set `layer_class_to_replicate` to `DynamicLayer`. [Cache rollback](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/runtime-cache-rollback.md)

| Model | Accepted cache classes | Existing layers | Error for unsupported cache classes or layers |
| --- | --- | --- | --- |
| [DeepSeek V2](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/deepseek_v2/modeling_deepseek_v2.py#L87-L124) | `DynamicCache` | `DynamicLayer` | `TypeError` |
| [EXAONE](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/exaone/modeling_exaone.py#L43-L96) | `Cache`, `DynamicCache`, `StaticCache` | `DynamicLayer` or `StaticLayer` | `ValueError` |

The released Qwen4 port requires the default cache selector or `cache_implementation="dynamic"` when caching is enabled. The port creates a `Qwen4Cache` to keep the sparse attention indexer's partial group and completed group centers alongside the KV tensors. Reuse the cache returned by the model for a manual continuation. [Qwen4 cache and generation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/qwen4/modeling_qwen4.py)

Beam reorder, batch repeat, and batch selection apply the same row indices to KV, recurrent state, and compression state. Caches containing recurrent layers reject assisted generation and rollback. To return to an earlier position with one of these caches, reset it and prefill the retained prefix. For an indexed cache without recurrent layers, rolling back compressed groups requires sufficient history from `activate_past_recording()`. [Qwen4 cached decoding](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/qwen4.md#cached-decoding)

For released Qwen4 dense and MoE conditional models, pass prepared image or video inputs through `generate()` using `pixel_values` with `image_grid_thw` or `pixel_values_videos` with `video_grid_thw`, plus `mm_token_type_ids` when supplied by the processor. The conditional port also exposes `mm_encoder_outputs` for prepared encoder outputs. [Qwen4 conditional generation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/qwen4/modeling_qwen4.py) · [Released vision generation tests](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_qwen4_released_ports.py)

For native Transformers generation, GPT-QModel checks the selected quantized linear kernels before delegating. If any kernel lacks `SUPPORTS_COMPILE=True`, the wrapper supplies `disable_compile=True` unless the caller selected a compile policy. This includes native EXL3 (`ExllamaV3Linear`): its runtime-handle path breaks the graph even though the class is not a `BaseQuantLinear`. Skipping auto-compilation avoids graph breaks that can slow decoding. `cache_implementation="static"` still selects a static cache; it does not require compilation.

| Caller choice | Behavior |
| --- | --- |
| `disable_compile=True` or `False` | Preserved, including an explicit request to compile despite the kernel policy. |
| Supplied `generation_config` with non-`None` `disable_compile` or `compile_config` | Its compile policy is preserved. |
| Explicit `compile_config=...` keyword | Preserves the caller's compilation request, including when the call also supplies a `generation_config` with no compile policy. |
| No compile choice, at least one kernel opts out | Adds `disable_compile=True`; if a supplied generation config needs this default, a deep copy is changed, leaving the caller's object intact. |
| Dense model, or all selected kernels have `SUPPORTS_COMPILE=True` | Leaves Transformers' compile policy unchanged. |

For an already loaded native model:

```python
# Keep the static cache and explicitly request eager generation.
output = model.generate(
    "Explain quantization briefly.",
    cache_implementation="static",
    disable_compile=True,
    max_new_tokens=64,
)
```

`disable_compile=False` explicitly permits Transformers compilation. `TorchFP8Linear`, `AwqTorchLinear`, `BitsAndBytesLinear`, and the portable `MacaqLinear`, `QQQTorchLinear` and `VPTQLinear` opt in. This does not change AUTO backend selection: native QQQ and VPTQ CUDA still opt out, as does MLX QQQ. Use `BACKEND.QQQ_TORCH` or `BACKEND.VPTQ_TORCH` to select the portable path explicitly. Marlin, ExLlamaV2, GPTQ Torch, and Paro retain the default opt-out. The policy also inspects kernels inside an optimized model's `_orig_mod`. An engine-bound `_runtime_generate` delegates before this native policy runs.

An opt-in requires both a zero-graph-break `torch.compile(fullgraph=True)` trace and faster measured compiled decoding on the claimed hardware. It is not a guarantee for every device or shape. Compiled FP8/AWQ reductions can change a greedy token relative to eager execution; use `disable_compile=True` when comparing against the eager baseline.

These generation controls are separate from `QuantizeConfig(compile=...)`, which controls the Torch kernel's dequantization compiler. For compile levels and eager CUDA-graph capture declarations, see [Kernel capabilities](Kernel-Backends-Reference#compile-and-cuda-graph-capabilities), the [generation policy source](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/base.py), and the [policy guide](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/generation-compile-policy.md).

Explicit `model.optimize(backend="inductor", mode=None, fullgraph=False)` (also exposed through the deprecated `model.compile(...)` alias) compiles the quantized model's **forward in place**, so direct calls and native `generate()` enter it. `model.compiled` indicates that the compiled-forward wrapper was installed, not that lazy compilation has already succeeded. The first call pays compilation cost, repeated optimization does not stack wrappers, and supported deferred compiler failures fall back to eager. Unquantized models skip `optimize()`.

`optimize()` prepares eligible eval-mode CPU int4pack layers before tracing. This avoids tracing the dense fallback just because no eager forward has run yet. See [CPU int4pack compilation](Kernel-Backends-Reference#cpu-aten-int4).

For attached LoRA adapters, `optimize()` aligns and locks the projection factors to the model dtype before tracing the first forward. An adapter already locked to a different dtype raises. See [EoRA runtime loading](EoRA#runtime-loading).

The wrapper holds only a weak reference to the underlying model. After calls that trace new Dynamo frames, it collects reference cycles left by the trace without clearing the compiled-frame cache; cached calls do not trigger collection. Dropping the last model reference can therefore release its weights without a manual `gc.collect()`. PyTorch's allocator can still reserve the freed memory for reuse.

Each explicitly compiled forward uses the device of the first accelerator input, then the input embedding or the first accelerator parameter or buffer if needed. The caller's current device is restored even if the forward raises. This keeps Inductor's device defaults on the intended GPU during recompilation without changing tensor placement. The compiled `TorchLinear` dequantization path uses the same scope for direct kernel calls. See the [compiled forward device scope](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/multi_gpu_quantization.md#compiled-forward-device-scope).

With the default `fullgraph=False`, the compiled forward lets Dynamo handle compiler failures in the affected frame. It can run that frame eagerly without restarting earlier work that already updated the KV cache, recurrent state, or offload hooks. `fullgraph=True` does not enable this frame-level suppression. Ordinary model errors are not compile fallbacks. See the [compile wrapper](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/torch.py).

When Dynamo is already tracing a model forward, GPT-QModel's nested compile wrappers inline their original bodies without changing Dynamo configuration. This avoids a graph break that could fail static-cache generation with overwritten CUDA graph outputs, including with portable VPTQ. The compiled-forward proxy also skips reading Dynamo's global frame counter during an outer trace, so changes to that counter no longer force static-cache generation to retrace on every call.

With PyTorch's Dynamo trace predicate, trace-only behavior is local to the traced frame. An unrelated eager thread keeps its normal kernel caches and dispatch while another thread compiles. See [concurrency](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/concurrency.md).

Check the [kernel's CPU compile level and limitations](Kernel-Backends-Reference#compile-and-cuda-graph-capabilities) before requesting a full graph. The automatic generation policy above does not undo a forward explicitly compiled by `optimize()`: `disable_compile=True` disables Transformers' own auto-compilation, not that explicit forward replacement.

### Checkpoint generation defaults

Native BLOOM and Falcon align ALiBi's key-validity mask to the cache capacity. This covers a static cache with unused slots and prepared four-dimensional attention masks. [Shared ALiBi mask handling](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/attention.py)

Native MPT uses ALiBi when `attn_config.alibi=True` (the default). With ALiBi disabled, learned positions are used only when `learned_pos_emb=True` (also the default). The checkpoint's `no_bias=False` enables attention and MLP projection biases. During training, `embedding_fraction` scales gradients into the token table for ID-based inputs and defaults to `1.0`. All three dropout settings default to `0.0`. The port applies `emb_pdrop` to embeddings, `attn_config.attn_pdrop` to attention probabilities, and `resid_pdrop` to residual branches. [MPT configuration](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/mpt/configuration_mpt.py) · [Decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/mpt/modeling_mpt.py) · [Projection layers](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/mpt_layers.py)

For native MPT with `attn_config.prefix_lm=True`, pass a two-dimensional `prefix_mask` of shape `(batch_size, sequence_length)` or a prepared four-dimensional attention mask. Prefix tokens can attend to one another, while the suffix remains causal. The checkpoint's `logit_scale` can be a number or `"inv_sqrt_d_model"`. The default `None` leaves logits unscaled. [Native MPT](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/mpt/modeling_mpt.py)

MPT's `expansion_ratio` sets the MLP width to `d_model * expansion_ratio` (default ratio `4`). With `attn_config.attn_type="multiquery_attention"`, the native model loads compact QKV weights with one key/value head. An explicit `attn_config.softmax_scale=0.0` is used as supplied. The default `None` uses the inverse square root of the head width. [MPT config](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/mpt/configuration_mpt.py) · [MPT layers](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/mpt_layers.py)

Native GPTNeo eager local attention uses logical token positions when decoding with a static cache, so its window follows the current token even when the cache has unused capacity. GPTBigCode with `add_cross_attention=True` reuses encoder keys and values across decoding steps when it initializes the cache. Its quantization plan keeps the cross-attention projections dense for standard text calibration. [GPTNeo attention](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/gpt_neo/modeling_gpt_neo.py) · [GPTBigCode cache](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/gpt_bigcode/modeling_gpt_bigcode.py) · [GPTBigCode definition](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/definitions/gpt_bigcode.py)

Falcon's native SDPA path accepts compact grouped K/V heads. Its ALiBi bias uses the full masked key capacity with a static cache. For native MPT with `attn_uses_sequence_id=True`, provide `token_type_ids` during training and cover the cached prefix plus current tokens when using sequence IDs for continuation. The IDs prevent attention across documents, and ALiBi is built for the active key axis. [Falcon and MPT model ports](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/transformers5-model-ports.md#mpt-sequence-ids)

When loading a generative model through a bundled port’s `from_pretrained()` without a GGUF file, an explicit `generation_config` takes precedence. Otherwise the loader reads `generation_config.json` from the checkpoint and falls back to `config.json` if the generation file is missing. [Checkpoint loading](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/runtime/checkpoint_io.py) · [Generation settings](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/runtime/generation_mixin.py)

For the standard Transformers generation configuration, native loading no longer unconditionally forces `generation_config.do_sample=True`. An absent `do_sample` stays unset (greedy decoding by default), an explicit `True` stays enabled, and an explicit `False` is preserved when its sampling fields are consistent. Saving likewise does not add sampling merely to satisfy Transformers' strict configuration-save validation.

If Transformers' strict generation-config save check asks you to fix the configuration, the writer can use the config's `to_json_file()` serializer to write `generation_config.json`. If no fallback serializer exists, the original `ValueError` reaches the caller. [Config writer](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/writer.py)

Re-saving a loaded quantized checkpoint preserves the live model's generation settings, including sampling parameters and an `eos_token_id` list defined only in `generation_config.json`. The writer deep-copies `model.model.generation_config` onto its checkpoint-facing save shell instead of using defaults derived from `config.json`; ordinary saves and EXL3 serialize the live model directly. This preserves caller changes without replacing the live generation-config object. See the [generation-config round-trip contract](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/generation-config-round-trip.md) and [checkpoint saving](Packing-Formats-and-Compatibility#writer-behavior-and-container-files).

There is a compatibility-repair exception: an explicit `do_sample=False` combined with a non-default sampling field is changed to `True` on load and by the post-save file sanitizer. The checked fields are `temperature != 1.0`, `top_p != 1.0`, any non-`None` `min_p`, `typical_p != 1.0`, `epsilon_cutoff != 0.0`, `eta_cutoff != 0.0`, and `top_k != 50` when `penalty_alpha` is absent; `None` values do not trigger the comparisons. An absent `do_sample` is not repaired this way, even when sampling fields are present. For reproducible greedy native inference, pass `do_sample=False` explicitly to `generate()` rather than relying on a contradictory checkpoint. See the [generation compatibility helpers](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/hf.py) and [config writer](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/writer.py).

### Explicit chat-template example

```python
messages = [{"role": "user", "content": "Explain weight-only quantization briefly."}]
inputs = model.tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    return_tensors="pt",
    return_dict=True,
)
inputs = inputs.to(model.device)
output_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False)
continuation = output_ids[0, inputs["input_ids"].shape[1]:]
print(model.tokenizer.decode(continuation, skip_special_tokens=True))
```

The example requests a mapping with `return_dict=True`, preserving the attention mask and moving all input fields together. Without that option, tokenizer versions may return a tensor or a mapping. The native wrapper/server contain compatibility handling, but custom calling code should not assume `.shape` exists on every template result. For precise prompt comparisons, inspect the rendered template and token IDs before evaluating quantization quality.

`BaseQModel.forward()` delegates to the wrapped model. External runtimes are generation integrations, not a guarantee that native forward/logits APIs work on the engine object.

<a name="standalone-4-bit-llama-inference"></a>

## Standalone 4-bit inference

Use `gptqmodel_torch` to convert a supported local checkpoint and run greedy token generation. The standalone wheel requires Python 3.11+, `torch>=2.15.0`, `datashoal==0.1.5`, `pypcre>=0.9.2`, and `tokenicer>=0.1.14`. It can run without Transformers. The converter and loader use checkpoint config to select a decoder. They accept either `model.safetensors` or `model.safetensors.index.json` and its shards. [Build and install the standalone wheel](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#install-the-standalone-runtime) · [Wheel metadata](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/scripts/standalone-wheel.toml)

```python
from gptqmodel_torch import load_checkpoint
from gptqmodel_torch.checkpoint import quantize_checkpoint

quantize_checkpoint("./dense-model", "./model-int4", group_size=128)
model = load_checkpoint("./model-int4", device="cpu")

with model.continuous_batcher() as batcher:
    first = batcher.submit([1, 42, 17], max_new_tokens=12)
    second = batcher.submit([1, 42, 31], max_new_tokens=8)
    print(first.result(), second.result())
```

- **Convert.** Use a destination that does not exist. The converter applies asymmetric groupwise round-to-nearest to the selected projections by default. It writes 4-bit safetensors in AWQ GEMM (`checkpoint_format="gemm"`, the default), GPTQ v1 (`"gptq"`), or GPTQ v2 (`"gptq_v2"`) and copies available tokenizer and processor files. Embeddings, norms, and the language head remain floating point. Choose `group_size=16`, `32`, `64`, or `128` (default), or use `-1` for one group per output channel. A positive group size must divide each packed projection's input width. Output widths must be divisible by eight, and GPTQ also requires input widths divisible by eight. For conversion with activation data, see [Standalone calibrated GPTQ](GPTQ#calibrate-a-local-checkpoint). [Converter](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/checkpoint.py)
- **Load.** Call `load_checkpoint()` directly for a compatible 4-bit checkpoint in one of those layouts. AWQ GEMM requires asymmetric weights with zero points. GPTQ requires `int32` packing and a uniform quantization configuration. It can load the checkpoint's activation-order group map and reconstruct a missing `g_idx` when the metadata explicitly sets `desc_act=false`. `device` defaults to `"cpu"` and also accepts one CUDA device. `dtype` defaults to the checkpoint embedding dtype and accepts `torch.float16`, `torch.bfloat16`, or `torch.float32`. Packed weights and zero points stay `int32`, and GPTQ scales retain their on-disk dtype. [Loader](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/llama_loader.py) · [GPTQ layout checks](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/gptq.py)
- **Decode.** Tokenize prompts and decode the returned IDs separately with the checkpoint's tokenizer. Each future returns only the newly generated token IDs. Use `continuous_dispatch()` for manual stepping. Both scheduler paths use `page_size=16`, `max_batch_size=8`, and `max_prefix_pages=256` by default. [Decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/llama.py)

On POSIX with Python 3.11 or 3.12, the shared standalone CPU loader copies checkpoint tensors into memory during `load_checkpoint()` so resident models do not hold a file descriptor per mapped tensor. This applies automatically when loading multiple models in the same process. [CPU checkpoint loader](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/llama_loader.py)

Standalone AWQ projections prepare the range-safe decode dtype when their scale buffers are materialized. This also applies to direct PyTorch `load_state_dict()` calls. Copy loads use the destination scale buffer's dtype, while assignment loads use the assigned tensor's dtype. [AWQ projection loading](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#standalone-awq-projection-loading)

For local assets, call `gptqmodel_torch.load_tokenizer("/path/to/packed/tokenizer.json")` using the tokenizer bundled with the standalone wheel. Pass `asset_format="sentencepiece"` for a binary SentencePiece model or `asset_format="tiktoken"` for a BPE rank file. The first native asset load compiles the Cython engine. Use the checkpoint's token mapping and prompt formatting with raw assets. Standalone conversion copies `spiece.model`, `sentencepiece.bpe.model`, `source.spm`, `target.spm`, and `target_vocab.json` when present. [Local asset formats](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#tokenize-text-from-local-checkpoint-assets)

For Qwen BPE assets, pass the local vocabulary, merges, and tokenizer config to `load_tokenizer("vocab.json", asset_format="qwen_bpe", merges_file="merges.txt", tokenizer_config_file="tokenizer_config.json")`. [Qwen tokenizer forwarding test](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_standalone_tokenizer.py)

Call `gptqmodel_torch.supported_model_types()` to list the exact registry keys in your installation. A registered decoder still checks its architecture, configuration, and tensor layout. For config-defined decoders, conversion validates the decoder shape before opening weight shards. Decoders that derive their layout from the tensor index open the shards first. [Decoder registry](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/llama.py) · [Converter](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/checkpoint.py) · [Standalone coverage and verification](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md)

| Checkpoint family | Registered `model_type` keys |
| --- | --- |
| Dense text | `apertus`, `apertus1p5_text`, `arcee`, `baichuan`, `biogpt`, `bitnet`, `bloom`, `chatglm`, `codegen`, `cohere`, `cohere2`, `cohere_compass_text`, `cpmant`, `ctrl`, `cwm`, `deci`, `diffllama`, `doge`, `dory`, `ernie4_5`, `exaone`, `exaone4`, `exaone4_5_text`, `falcon`, `gemma`, `gemma2`, `gemma3_text`, `gemma3n_text`, `gemma4_text`, `gemma4_unified_text`, `glm`, `glm4`, `gpt-sw3`, `gpt2`, `gpt_bigcode`, `gpt_neo`, `gpt_neox`, `gpt_neox_japanese`, `gpt_pangu`, `gptj`, `granite`, `helium`, `hunyuan_v1_dense`, `hyperclovax`, `instella`, `internlm`, `internlm2`, `internlm3`, `iquestcoder`, `jais2`, `llama`, `mimo`, `minicpm`, `ministral`, `ministral3`, `mistral`, `mllama_text_model`, `mobilellm`, `modernbert-decoder`, `mpt`, `nanbeige`, `nanochat`, `nemotron`, `nemotron-nas`, `olmo`, `olmo2`, `olmo3`, `openai-gpt`, `opt`, `persimmon`, `phi`, `phi3`, `qwen`, `qwen2`, `qwen3`, `refinedWeb`, `refinedWebModel`, `seed_oss`, `smollm3`, `stablelm`, `stablelm_epoch`, `starcoder2`, `telechat`, `vaultgemma`, `xglm`, `xlnet`, `yi`, `youtu` |
| Dense or mixture of experts | `k2_horizon`, `xverse` |
| Text with routed experts and model-specific attention | `kolibri1`, `kolibri1_1`, `lara_mini`, `minimax`, `xing4_0` |
| Mixture of experts | `afmoe`, `aria_text`, `axk1`, `beam`, `cohere2_moe`, `dbrx`, `dbrx_converted`, `deepseek_v2`, `deepseek_v3`, `deepseek_v32`, `deepseek_v4`, `dots1`, `ernie4_5_moe`, `ergo`, `exaone_moe`, `flex_olmo`, `flint`, `glm4_moe`, `glm4_moe_lite`, `glm_moe_dsa`, `granitemoe`, `granitemoeshared`, `grinmoe`, `hunyuan_v1_moe`, `jetmoe`, `kimi_k2`, `laguna`, `llama4_text`, `mellum`, `mimo_v2_flash`, `minimax_m2`, `mixtral`, `olmoe`, `param2moe`, `phimoe`, `qwen2_moe`, `qwen3_moe`, `sarvam_mla`, `sarvam_moe`, `solar_open` |
| Causal decoders with optional source states | `bart`, `bert`, `bert-generation`, `big_bird`, `bigbird_pegasus`, `blenderbot`, `blenderbot-small`, `camembert`, `data2vec-text`, `electra`, `ernie`, `marian`, `mbart`, `megatron-bert`, `mvp`, `pegasus`, `plbart`, `prophetnet`, `rembert`, `roc_bert`, `roberta`, `roberta-prelayernorm`, `roformer`, `trocr`, `xlm-roberta`, `xlm-roberta-xl`, `xmod` |
| Recurrent and state-space text | `falcon_mamba`, `mamba`, `mamba2`, `rwkv`, `xlstm` |
| Hybrid attention text | `bamba`, `falcon_h1`, `granite_swa`, `granitemoe_swa`, `granitemoehybrid`, `hymba`, `jamba`, `lfm2`, `lfm2_moe`, `lfm3`, `nemotron_h`, `nemotron_h_puzzle`, `olmo_hybrid`, `qwen3_next`, `qwen3_5_text`, `qwen3_5_moe_text`, `qwen4_text`, `qwen4_dense_text`, `qwen4_moe_text`, `qwen4_exp_text`, `recurrent_gemma`, `spark2_5`, `zamba`, `zamba2` |
| [Hybrid MLA and recurrent delta attention](#dbrx-and-raon1-mini-text) | `raon1_mini` |
| [IQuest Loop Coder](Supported-Models#iquestloopcoderqmodel) with shared decoder layers | `iquestloopcoder` |
| Recurrent text with tokenwise exit selection | `ouro` |
| Retentive and reversible text | `brumby`, `reformer` |
| Diffusion text | `dream`, `llada2_moe`, `nemotron_labs_diffusion` |
| [Diffusion with images](#nemotron-labs-diffusion-vlm) | `nemotron_labs_diffusion_vlm` |
| [Byte generation](#byte-latent-transformer-byte-generation), [trajectory prediction](#decision-transformer-trajectory-prediction), and [option scoring](#jev-gev-and-d3-option-scoring) | `blt`, `decision_transformer`, `jev` |
| Diffusion with optional images | `diffusion_gemma` |
| Hierarchical recurrent text | `hrm_text` |
| Inkling text | `inkling_text`, `inkling2_loop_text`, `inkling2_text` |
| Inkling prepared media | `inkling_mm_model`, `inkling2_loop`, `inkling2` |
| Intern-S1 and Ovis prepared images and video | `interns1`, `ovis2_5`, `ovis2_6_moe`, `ovis2_6_next` |
| [More prepared image and video routes](#more-prepared-image-and-video-routes) | `agnes`, `intern_s2_preview`, `kimi_k25`, `mage_vl`, `minimax_m3_vl`, `molmo3`, `qwen_drive`, `zdtaichu5_0` |
| [Kimi K3](#kimi-k3-text-and-prepared-media), [GLM-5.3-Flash, Muse Glimmer, and SenseNova Loop](#glm-53-flash-muse-glimmer-and-sensenova-loop) | `kimi_k3`, `glm5_next`, `muse_glimmer`, `sensenova_loop` |
| [MiniCPM-o audio and vision](#minicpm-o-26-and-45-prepared-media-and-pcm) | `minicpmo` |
| [Ovis 1.x and Ovis2 prepared crops](#ovis-1x-and-ovis2-prepared-crops) | `ovis`, `ovis2` |
| [Grounding and action prediction](#locateanything-and-openvla-7b-with-prepared-images) | `locateanything`, `openvla` |
| Audio decoders | `musicgen_decoder`, `musicgen_melody_decoder`, `moshi` |
| Discrete text and image tokens | `Emu3`, `emu3_text_model` |
| Text feature extraction | `glm4v_moe_text`, `qwen2_vl_text`, `qwen2_5_vl_text` |
| Vision and text | `aria`, `cohere_compass`, `deepseek_v41`, `deepseek_vl`, `exaone4_5`, `fuyu`, `gemma3`, `glm_ocr`, `glm4v`, `glm4v_moe`, `internvl`, `internvl_chat`, `lfm2_vl`, `lfm3_vl`, `llama4`, `llava`, `llava_qwen2`, `mistral3`, `mllama`, `qwen2_vl`, `qwen2_5_vl`, `qwen3_vl`, `qwen3_vl_moe`, `qwen3_5`, `qwen3_5_moe`, `qwen4`, `qwen4_dense`, `qwen4_exp`, `qwen4_moe`, `qwen4dense`, `qwen4moe`, `smolvlm` |
| Vision and text (prepared images, video, or page tiles) | `deepseek_ocr2`, `deepseek_vl_v2`, `ernie4_5_moe_vl`, `ernie4_5_vl_moe`, `got_ocr2`, `granite_docling`, `hunyuan_vl`, `hy_v4_vl`, `llava_onevision1_5`, `minicpmv`, `minicpmv4_6`, `unlimited_ocr`, `unlimited-ocr` |
| [Nemotron 3 Nano Omni prepared images and video](#nemotron-3-nano-omni-prepared-images-and-video), [prepared audio](#nemotron-3-nano-omni-prepared-audio) | `nemotronh_nano_omni_reasoning_v3` |
| Vision, audio, and text | `apertus1p5`, `dots3_note`, `gemma3n`, `gemma4`, `gemma4_unified`, `phi4_multimodal`, `phi4mm`, `qwen2_5_omni`, `qwen3_omni_moe` |
| Audio and text | `glmasr`, `qwen2_audio`, `voxtral`, `whisper` |

The standalone loader normalizes legacy checkpoint fields before building layers. For example, LFM2 can infer its attention and convolution schedule from legacy fields, PhiMoE preserves LongRoPE settings on reload, and GRIN-MoE normalizes its sliding-attention schedule from the checkpoint. Flat Qwen2-VL text fields normalize to `text_config`. Qwen2-VL and GLM-4V MoE text-only checkpoints preserve custom multimodal rotary sections, and EXAONE 4.5 resolves its text and vision settings from the nested config. [Checkpoint configuration tests](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_standalone_model_config.py)

- OLMo 3 uses every fourth layer for full attention when `layer_types` is absent. The other layers use sliding attention with a default window of 4,096 tokens. Legacy `rope_scaling` supplies full-attention rotary settings when the corresponding `rope_parameters` entry is missing. [OLMo 3 config](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/dense_decoder_config.py)
- For Gemma and Gemma 2, the standalone loader validates query/KV head geometry before building layers. It resolves Gemma's legacy `hidden_act="gelu"` to tanh GELU. Gemma 2's `hidden_activation="gelu"` selects exact GELU. [Gemma config](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/gemma_config.py)
- For Gemma 4, each layer that shares KV must have an earlier producer of the same attention type and the same number of KV heads. Layers of a given attention type must also agree on rotary width. The standalone loader checks these settings before constructing the layers. [Gemma 4 config](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/gemma_config.py)

Hy3 accepts `n_routed_experts`, `n_shared_experts`, `routed_scaling_factor`, and `norm_topk_prob` in checkpoint config. Legacy names take precedence when present. The loader resolves the routed expert count in the order `num_experts`, `num_local_experts`, then `n_routed_experts`. It maps `num_shared_experts`, `router_scaling_factor`, and `route_norm` to the corresponding canonical fields. [Grouped-expert configuration](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/grouped_expert_config.py)

Llama supports full causal attention with standard, Llama 3, linear-scaled, dynamic NTK, or LongRoPE rotary embeddings. Dynamic NTK uses the full prompt during prefill. Standalone Llama and Phi-3 LongRoPE select short or long factors per request based on whether the last position reaches the original context length. The Llama-specific `quantize_llama_checkpoint()` and `load_llama_checkpoint()` remain available. Standard dense Mistral uses the configured `sliding_window` in all layers (4096 if omitted, or `null` for full attention). Dense Qwen2.5 text checkpoints use `model_type="qwen2"`. Qwen2 supports YaRN, and conversion preserves its query, key, and value biases.

For Qwen2, sliding layers require `use_sliding_window=true`. The window defaults to 4096 tokens when enabled. Use `layer_types` to declare `full_attention` or `sliding_attention` per layer. If `layer_types` is omitted, sliding attention starts at the zero-based layer index `max_window_layers`, which defaults to 28. [Model validation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/llama.py)

Hunyuan v1 text supports the dense 7B (`hunyuan_v1_dense`) and A13B MoE (`hunyuan_v1_moe`) checkpoint layouts. Both support weight-only conversion and loading in AWQ GEMM or GPTQ. The dense 7B route also supports calibrated GPTQ. The decoder applies rotary embeddings before per-head Q/K normalization. The standalone A13B runtime keeps `mlp.router.wg` in FP32 and selects the configured number of experts per token in each layer. The standalone converter accepts both the released `mlp.gate.wg` and canonical `mlp.router.wg` weight paths. [Hunyuan decoders](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/hunyuan.py) · [Checkpoint key normalization](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/checkpoint_keys.py)

The original MiMo 7B text route (`mimo`) uses the Qwen2 projection layout and paged KV cache. It supports weight-only AWQ GEMM and GPTQ conversion as well as calibrated GPTQ. Conversion copies the dense multi-token prediction (MTP) tensors into the output checkpoint. Ordinary greedy generation uses the causal decoder. [MiMo decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/llama.py) · [Checkpoint converter](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/checkpoint.py)

During continuous decoding, the dispatcher can release active KV pages that fall outside each sliding window. Full-attention layers keep their active history. The separate `max_prefix_pages` limit bounds reusable prefix pages. For models that require full-prompt prefill, a new request prefills separately from active decoding requests, even when their prompts have the same length. [Continuous dispatch](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/dispatch.py)

Standalone DeepSeek V2, DeepSeek V3, and Kimi-K2 store compressed latent KV and rotary keys in the paged cache. The Qwen3-Next and Qwen3.5 text decoders combine full-attention KV with gated-delta recurrent state. The integrated Qwen3-Next quantization plan also covers the dense MLP projections used by mixed dense and expert checkpoints. [DeepSeek and Kimi decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/deepseek.py) · [Qwen hybrid decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/qwen_hybrid.py) · [Integrated Qwen3-Next module plan](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/definitions/qwen3_next.py)

Released Qwen4 MoE text checkpoints use `model_type="qwen4_moe_text"`. The route supports packed shared and routed experts, cached continuation, and interleaved greedy decoding. The checkpoint tests cover AWQ GEMM and GPTQ v2 on CPU and CUDA using reduced dimensions from the released 35B text config. [Qwen4 decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/qwen4.py) · [Checkpoint tests](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_standalone_qwen4.py)

For cache-free packed text prefill with `cu_seq_lens_q`, released Qwen4 resets its PLE n-gram context and gated-delta history at packed sequence boundaries. The outputs are rejoined in the original token order. [Qwen4 packed text prefill](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/qwen4.md#packed-text-prefill)

XGLM and BioGPT support standalone causal decoding. XGLM computes sinusoidal positions and BioGPT loads learned position embeddings. The checkpoint tests cover AWQ GEMM, GPTQ v1, and GPTQ v2 conversion and cached decoding. [XGLM and BioGPT decoders](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/xglm.py) · [Checkpoint tests](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_standalone_xglm_biogpt.py)

Dense GLM and GLM4 checkpoints use full causal attention. Conversion accepts fused gate/up weights and packs them as separate projections. Mamba2 conversion packs the input and output projections. Its decoder retains convolution history and grouped recurrent state for cached token generation. [GLM decoders](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/glm.py) · [Mamba2 decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/mamba2.py)

Falcon-H1 and Bamba retain convolution and recurrent state alongside their attention KV cache during continuous decoding. ModernBERT Decoder uses the full or sliding attention type configured for each layer. [Falcon-H1](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/falcon_h1.py) · [Bamba](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/bamba.py) · [ModernBERT Decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/modernbert_decoder.py)

PhiMoE (`phimoe`) supports the released Phi-3.5-MoE causal architecture, including LongRoPE. The checkpoint reader accepts legacy `block_sparse_moe` expert names as well as the current `mlp` layout. [PhiMoE decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/phimoe.py) · [Expert index normalization](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/mixtral.py)

For PanGu Alpha (`gpt_pangu`), supply a safetensors checkpoint for both conversion and load. The published 2.6B checkpoint uses legacy PyTorch weights, so convert the source container to safetensors before running standalone INT4 conversion. PanGu includes a calibrated GPTQ plan that replays the final top-query block with the checkpoint’s learned query embedding. [PanGu decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/classic_gpt.py) · [Calibration plan](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/calibration.py)

Dense Doge support covers the Doge-20M layout with per-KV-head masks and Q/K normalization. Its learned key ranking uses the full KV history. Nanbeige4.2 keeps separate KV slots for each pass through the shared layers and supports weight-only AWQ and GPTQ for the released two-loop layout. XVERSE supports dense, 256K dense, and MoE text checkpoints. Use `group_size=64` or `32` for XVERSE MoE checkpoints with 1,728-channel expert projections. The released Marin-32B checkpoint uses the existing `qwen3` route when its config declares that type. [Doge](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/doge.py) · [Nanbeige](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/nanbeige.py) · [XVERSE](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/xverse.py) · [Standalone checkpoint coverage](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#reusing-port-implementations)

### LFM2 and LFM3 text

LFM3-1.7B and LFM3-1.7B-Base use `model_type="lfm3"`. Convert the dense safetensors checkpoint to INT4 with `quantize_checkpoint()` using AWQ GEMM (`checkpoint_format="gemm"`) or GPTQ v2 (`checkpoint_format="gptq_v2"`), then load it with `load_checkpoint()` for continuous text generation. The decoder keeps the attention gates, short depthwise convolutions, sandwich norms, and tied embedding in floating point. The loader maps the released `self_attn.gate_proj.weight` key to `self_attn.g_proj.weight`. Full and sliding attention use separate rotary settings and paged KV caches, and convolution layers keep request-local history. [Standalone decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/lfm3.py) · [Hybrid cache](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/hybrid_decoder.py)

Both dense `lfm2` and `lfm3` support [calibrated GPTQ conversion](GPTQ#calibrate-a-local-checkpoint) with `calibration_data`. The calibration plan replays the attention or convolution block appropriate to each layer. [Calibration plans](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/calibration.py)

The standalone `lfm2_moe` route accepts the released `feed_forward` layout with per-expert `w1`, `w3`, and `w2` weights. It also accepts dense checkpoints written by GPT-QModel's bundled port with an `mlp` container, `router` weights, and fused `gate_up_proj` and `down` expert banks. [LFM2-MoE checkpoint normalization](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/lfm2_moe.py)

### dots.llm1 and K-EXAONE text

dots.llm1 base and instruction checkpoints use `model_type="dots1"`. For weight-only conversion with `quantize_checkpoint()`, pass `group_size=64` to fit both the 10,944-channel dense projections and the 1,408-channel expert projections. Use `checkpoint_format="gemm"` for INT4 AWQ GEMM or `checkpoint_format="gptq_v2"` for GPTQ v2. The decoder uses grouped-query attention with per-head Q/K normalization, sigmoid expert routing, and full or sliding paged attention by layer. [dots.llm1 decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/dots1.py)

K-EXAONE 236B-A23B and K-EXAONE 2.0 750B-A37B use `model_type="exaone_moe"`. Both support weight-only INT4 AWQ GEMM or GPTQ v2 conversion and continuous decoding with paged KV. The runtime keeps each sparse layer’s `mlp.router.weight` and `mlp.router.e_score_correction_bias` in FP32. Conversion preserves the dense multi-token prediction tensors under `mtp.*`. The 2.0 release uses `sliding_windows` and `swiglu_limits` to set per-layer attention windows and SwiGLU clipping. A window of zero selects full attention. [K-EXAONE decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/exaone.py)

### AFMoE, MiniMax M2, Solar Open, and Laguna text

For these routes, use `quantize_checkpoint()` with `checkpoint_format="gemm"` for weight-only INT4 AWQ GEMM or `checkpoint_format="gptq_v2"` for GPTQ v2. Load the output with `load_checkpoint()` and pass token IDs for generation. Continuous decoding uses paged KV.

| Checkpoint family | Standalone conversion and decoding |
| --- | --- |
| Arcee Trinity (`afmoe`) | Supports the Trinity Nano Preview, Mini, and Large Preview layouts. The decoder uses rotary embeddings on sliding-window layers. Conversion packs the attention channel gate alongside the other attention projections. [AFMoE decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/afmoe.py) |
| MiniMax M2 family (`minimax_m2`) | Converts local BF16 or the released block-scaled FP8 safetensors for M2, M2.1, M2.5, and M2.7. The converter applies the FP32 inverse scales in bounded row tiles and rounds to BF16 before packing. Load the resulting INT4 checkpoint for standalone CPU or CUDA generation. [FP8 conversion](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/fp8_checkpoint.py) · [MiniMax M2 decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/minimax_m2.py) |
| Solar Open 100B (`solar_open`) | Accepts split or fused expert weights. Full causal attention uses full-head YaRN. Router weights and the expert score correction stay in FP32. [Solar Open decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/glm4_moe.py) |
| Laguna (`laguna`) | Supports the floating-point layouts of Laguna XS.2, XS 2.1, and S 2.1 for standalone text decoding. Conversion packs attention and dense, shared, and routed MLP projections, while attention output gates and router weights stay in floating point. Sparse layers accept `mlp.router.weight` and map the released `mlp.experts.e_score_correction_bias` to `mlp.router.e_score_correction_bias`. The decoder takes query-head counts and rotary settings from the layer configuration and supports both full and sliding attention. [Laguna decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/laguna.py) · [Laguna attention](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/laguna_attention.py) |

### MiniMax-Text-01

Use `model_type="minimax"` with the original MiniMax-Text-01 checkpoint. Convert local floating-point safetensors to weight-only INT4 AWQ GEMM or GPTQ v2. For sequential GPTQ, pass unpadded token IDs as `calibration_data`. The standalone CPU and CUDA decoder keeps Lightning Attention state per request and uses paged KV for the softmax attention layers. [MiniMax-Text-01 decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/minimax01.py) · [Calibration plan](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/calibration.py)

The converter uses validated shard headers to locate weights when the checkpoint has the known shard index from the published MiniMax-Text-01 release. The standalone reader also allows the release's FP32 token embedding to exceed the default per-tensor materialization limit. [Checkpoint reader](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/checkpoint.py)

### Standalone text model support

Use `quantize_checkpoint()` with a local safetensors source. For weight-only INT4, choose `checkpoint_format="gemm"` (AWQ GEMM) or `"gptq_v2"`. Reload with `load_checkpoint()` for token generation. [Converter](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/checkpoint.py) · [Architecture coverage](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md)

New standalone Llama exports use `self_attn.q`, `self_attn.k`, and `self_attn.v`. Phi-3 and Spark standalone exports use `self_attn.fused_qkv`. Standalone loading and conversion accept the legacy split names `q_proj`/`k_proj`/`v_proj` and `proj_q`/`proj_k`/`proj_v` for Llama, and `qkv`, `qkv_proj`, `q_k_v_proj`, or `query_key_value` for Phi-3 and Spark. [Projection aliases](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/attention_keys.py) · [Checkpoint key translation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/loader.py)

The standalone Sarvam-30B (`sarvam_moe`) and Param2MoE (`param2moe`) loaders accept fused attention tensors named `qkv` or `query_key_value`. They split the weight and any bias into `q`, `k`, and `v` using the checkpoint's query and key/value head counts. [Fused attention checkpoint mapping](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/glm4_moe.py)

| Model | Checkpoint and decoding notes |
| --- | --- |
| Brumby (`brumby`) | Convert Brumby-14B-Base with INT4 AWQ GEMM, GPTQ v1, or GPTQ v2, including [calibrated GPTQ](GPTQ#calibrate-a-local-checkpoint). The retention gates stay dense. Cached continuation and continuous dispatch run on CPU and CUDA. For chunked retention, radix prefix reuse stops before the first compression boundary. [Brumby decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/brumby.py) |
| Param2-17B-A2.4B-Thinking (`param2moe`) | Convert local safetensors with INT4 AWQ GEMM or GPTQ v2, including [calibrated GPTQ](GPTQ#calibrate-a-local-checkpoint). The packed decoder supports paged KV, continuous dispatch, and radix prefix reuse. The official shards require access from the publisher. [Param2MoE decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/glm4_moe.py) · [Published layout](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#param2moe-text-generation) |
| Reformer (`reformer`) | Use a causal checkpoint with `is_decoder=true`. When axial embeddings are enabled, the axis lengths must cover the position limit and their widths must sum to `hidden_size`. Convert a local safetensors export of Crime and Punishment or Enwik8 to INT4 AWQ GEMM or GPTQ v2, including [calibrated GPTQ](GPTQ#calibrate-a-local-checkpoint). Cached continuation processes one token at a time. Continuous dispatch keeps pages and LSH hash state private to each request. [Reformer decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/reformer.py) |
| Spark X2.5 and X2.6 (`spark2_5`) | Convert the 1.7B or 4B releases with weight-only INT4 or [calibrated GPTQ](GPTQ#calibrate-a-local-checkpoint). The converter packs fused QKV, attention output, and MLP projections and keeps optional head gates dense. Cached and continuous decoding support full and sliding attention with per-layer rotary settings. [Spark decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/spark.py) |
| Ouro 1.4B and 2.6B (`ouro`) | Convert with weight-only INT4. Cached and continuous decoding retain a separate KV slot for each physical layer and recurrent step. For direct model calls, pass a zero-based `exit_at_step` or a cumulative probability `exit_threshold` to select logits. The model still runs all recurrent steps to populate the cache. [Ouro decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/ouro.py) |
| Xing4.0 (`xing4_0`) | Convert the Xing4.0-29B-A4B safetensors with weight-only INT4 or [calibrated GPTQ](GPTQ#calibrate-a-local-checkpoint). CPU and CUDA generation use paged compressed MLA and support radix prefix reuse. Conversion retains auxiliary draft-block tensors at their original names and dtypes. [Xing4.0 decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/xing4_0.py) |
| Kolibri 1 and 1.1 (`kolibri1`, `kolibri1_1`) | Convert BF16 or 128 × 128 block-scaled FP8 safetensors with weight-only INT4 or [calibrated GPTQ](GPTQ#calibrate-a-local-checkpoint). CPU and CUDA generation use paged KV. Kolibri 1.1 shares producer-owned KV pages and selects sparse keys per query. [Kolibri decoders](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/kolibri.py) |
| Lara Mini (`lara_mini`) | Convert dense safetensors with weight-only INT4 or [calibrated GPTQ](GPTQ#calibrate-a-local-checkpoint). Conversion accepts the fused Gated DeltaNet input projection. CPU and CUDA decoding combine recurrent state with sliding and global KV pages. [Lara Mini decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/lara_mini.py) |
| Tencent Hy3 (`hy_v3`) | Convert Hy3 or Hy3-preview BF16 safetensors, or the scalar-scaled Hy3-FP8 release. Use weight-only INT4 or [calibrated GPTQ](GPTQ#calibrate-a-local-checkpoint). Packed CPU and CUDA generation supports paged KV and radix prefix reuse. [Hy3 decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/hy_v3.py) |
| Ricursive Ripple (`ricursive`) | Convert the BF16 Ripple-65B Preview or Base Preview with weight-only INT4 or [calibrated GPTQ](GPTQ#calibrate-a-local-checkpoint). Packed CPU and CUDA generation supports full and sliding KV pages and radix prefix reuse. [Ripple decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/ricursive.py) |
| Dots3 Note text (`dots3_note_text`) | Use the text-only metadata and tensor layout for weight-only INT4 or [calibrated GPTQ](GPTQ#calibrate-a-local-checkpoint). The decoder uses paged sparse MLA and sliding attention. Use `dots3_note` for the published conditional checkpoints. [Dots3 Note Preview](#dots3-note-prepared-media) |
| gpt-oss 20B and 120B (`gpt_oss`) | Load the original MXFP4 safetensors directly for paged generation, or convert to INT4 with `group_size=64` or `32`. [Checkpoint handling](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/gpt_oss_checkpoint.py) |
| Bailing GQA (`bailing_moe`) | Ling and Ring GQA layouts have weight-only conversion and paged decoding. This includes Lite, Mini 2.0, Flash 2.0, and 1T, as well as Ling Plus. [GQA decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/bailing.py) |
| Ling 2.6, 3.0, and 3.1 Flash (`bailing_hybrid`) | Continuous decoding combines compressed MLA pages with Lightning attention state on 2.6 or KDA state on 3.x. Conversion accepts the released block-scaled FP8 projections for 3.1. Set `bailing_v3_profile` to `"3.0"` or `"3.1"` in `config.json` if a custom geometry needs an explicit profile. [Hybrid decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/bailing_hybrid.py) · [3.x profiles](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/bailing_v3.py) |
| MiniMax M3 text (`minimax_m3_vl_text`) | Use `gptqmodel_torch.checkpoint.quantize_minimax_m3_text_checkpoint(source, destination)` to extract and pack the language model from the local BF16 release. The text decoder supports paged generation on CPU and CUDA. MiniMax M3 text and vision both compute expert router logits in FP32, including when the router weights are BF16. Standalone text loading keeps the sparse `mlp.router.weight` tensors and score-correction bias in FP32. [M3 text workflow](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#minimax-m3-text-and-vision-generation) · [Expert routing](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/minimax_m3.py) |
| MOSS Moon-003 (`moss`) | Convert the trusted Base, SFT, or SFT-plugin PyTorch archives to safetensors first. The packed decoder supports paged generation. [Moon-003 conversion](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#moss-moon-003-text-generation) |
| LongLLaMA Base 3B (`longllama`) | Use `group_size=64` for the released feed-forward width. Continuous decoding keeps Focused Transformer memory private to each request. [LongLLaMA workflow](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#decode-longllama-with-focused-transformer-memory) |
| Solar Open 2 and Kimi Linear 48B (`solar_open2`, `kimi_linear`) | Continuous decoding combines KDA state with paged GQA for Solar Open 2 or paged MLA for Kimi Linear. [Solar Open 2 decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/solar_open2.py) · [Kimi Linear decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/kimi_linear.py) |
| MiniCPM3 and MiniCPM5 MoE (`minicpm3`, `minicpm5_moe`) | Load the official packed safetensors directly, or convert floating-point safetensors with optional [GPTQ calibration](GPTQ#calibrate-a-local-checkpoint). The original MiniCPM3-4B floating-point release needs conversion from its PyTorch archive first. The official MiniCPM5-15B-A2.5B-GPTQ repository declares AWQ GEMM. The [MiniCPM5 MoE loader](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/minicpm5_moe.py) maps both `self_attn.q` and `self_attn.q_proj` checkpoint keys to the fused query and gate projection `self_attn.q_gate_proj`. [MiniCPM3](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#minicpm3) · [MiniCPM5 MoE](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#minicpm5-moe) |
| CPM-Ant (`cpmant`) | Use local safetensors with a complete weight index for the 10B release. The learned prompt stays dense. For a direct cached continuation, pass the full text prefix including the new tokens. Continuous dispatch keeps prefill pages request-local. [CPM-Ant workflow](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#decode-cpm-ant-with-its-learned-prompt) |
| Causal XLNet (`xlnet`) | Use `XLNetLMHeadModel` with `attn_type="uni"`. Conversion packs the feed-forward projections and leaves relative attention dense. [XLNet decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/xlnet.py) |
| JetMoE (`jetmoe`) | Convert the Base or Chat BF16 safetensors. Weight-only conversion and [calibrated GPTQ](GPTQ#calibrate-a-local-checkpoint) cover both attention and feed-forward experts. Both routers break score ties by expert ID. [JetMoE workflow](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#jetmoe-text-generation) |
| Nemotron-H Puzzle (`nemotron_h_puzzle`) | Each block can use its own expert widths and routing counts. The standalone loader accepts published `num_experts_per_tok` in MoE entries of `block_configs` and `mtp_block_configs`, and maps `mixer.{q_proj,k_proj,v_proj,o_proj}` to `mixer.{q,k,v,out}`. Conversion preserves separate MTP tensors. Continuous dispatch uses the main decoder. [Nemotron-H Puzzle decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/nemotron_h.py) |
| Zamba2 (`zamba2`) | The 1.2B and 2.7B layouts pack Mamba2 input/output projections and the hybrid bridge and keep the shared transformers and their adapters dense. The standalone loader resolves the mixer directly from flat checkpoint fields such as `n_mamba_heads`, `mamba_d_state`, and `mamba_ngroups`. It also accepts a grouped `mixer` mapping. [Mixer configuration](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/hybrid_config.py) · [Zamba2 decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/zamba2.py) |
| OLMo Hybrid (`olmo_hybrid`) and RecurrentGemma (`recurrent_gemma`) | Both support calibrated GPTQ and request-local recurrent state with paged attention. OLMo Hybrid accepts released configs without rotary positions and joins the separate query, key, and value convolution kernels on load. RecurrentGemma retains its recurrent state in FP32. [OLMo Hybrid decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/olmo_hybrid.py) · [RecurrentGemma decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/recurrent_gemma.py) |
| K2-Horizon (`k2_horizon`) | The dense, sparse, and MoVA variants support weight-only conversion. Calibrated GPTQ also observes MoVA's routed attention-value projections. The released checkpoints support `group_size=128`. The sparse MLP router loads from the published `mlp.gate` path into `mlp.router` and stays in floating point. [K2-Horizon decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/k2_horizon.py) · [Quantization plan](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/definitions/k2_horizon.py) |
| Hymba (`hymba`) | Use `group_size=32` or `64` for NVIDIA's 1.5B Base and Instruct releases. The packed decoder supports continuous decoding with shared, global, and sliding KV and request-local recurrent state. [Hymba workflow](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#hymba-base-and-instruct) |
| Dory (`dory`) | Continuous decoding honors `recurrent_kv_cache_mode`. The default `"per_loop"` gives each pass its own KV slots. `"last_loop"` commits KV from the final pass to shared slots. [Dory decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/dory.py) |
| GLM-5, GLM-5.1, and GLM-5.2 (`glm_moe_dsa`) | Convert BF16 or dynamic block-scaled FP8 safetensors with optional [GPTQ calibration](GPTQ#calibrate-a-local-checkpoint). GLM-5.2 shared indexer layers reuse token selections from the preceding full indexer and cache their own rotary keys and latent KV. [Sparse MLA decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/glm_moe_dsa.py) |
| Flint and Flint 1.1 (`flint`) | Supports [calibrated GPTQ](GPTQ#calibrate-a-local-checkpoint). The decoder applies RoPE in sliding layers and handles attention sinks during paged decoding. Routed layers use sigmoid scores and an ungated shared expert. Standalone loading keeps the `mlp.router.weight` tensors in FP32. [Flint decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/flint.py) |
| MiMo-V2-Flash and MiMo-V2-Flash-Base (`mimo_v2_flash`) | Converts the released block-FP8 weights, including the head-aligned scale grids for full-attention keys, and accepts [GPTQ calibration](GPTQ#calibrate-a-local-checkpoint). The decoder supports the distinct KV layouts of full and sliding layers. [MiMo-V2-Flash decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/mimo_v2_flash.py) |
| Ergo (`ergo`) | Load the original MXFP4 safetensors directly on CPU or CUDA. Weight-only conversion from MXFP4 or BF16 packs the attention, feed-forward, shared, and routed expert projections into INT4. [Ergo workflow](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#ergo-text-generation) |
| ChatGLM3-6B and GLM-4-9B-Chat (`chatglm`) | Convert the causal safetensors release. Packed tensors retain the checkpoint's fused QKV and SwiGLU projection names. For the raw tokenizer assets, use Tokenicer's `asset_format="sentencepiece"` for ChatGLM3 or `asset_format="tiktoken"` with the checkpoint's regex and special-token map for GLM-4. [ChatGLM decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/chatglm.py) |
| Beam 1.0 (`beam`) | Convert the causal BF16 or per-output-channel E4M3FN safetensors to weight-only INT4. Continuous decoding retains KV pages according to each layer's sliding or global attention window. Use the causal model for this route. [Beam workflow](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#decode-beam-10-text) |
| Klear Base and Instruct (`klear`) | Convert the 46B-A2.5B BF16 releases with weight-only INT4 or [calibrated GPTQ](GPTQ#calibrate-a-local-checkpoint). Packed checkpoints support paged KV and continuous decoding. [Klear decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/klear.py) |
| A.X-K2 (`axk2`) | Convert floating-point or released block-FP8 safetensors with weight-only INT4 or calibrated GPTQ. The fused query and output-gate projection is packed, while the sparse indexer stays in floating point. [A.X-K2 decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/axk2.py) |
| ZAYA1 (`zaya`) | Convert the original alternating attention/expert or reshaped Hugging Face BF16 and FP32 layouts with weight-only INT4. Each request retains its own convolution history and delayed value state during paged decoding. [ZAYA1 decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/zaya.py) · [Original checkpoint layout](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/zaya_legacy.py) |
| LongCat Flash (`longcat_flash`) | Convert Chat, Thinking, and Thinking-2601 BF16 or block-FP8 safetensors with weight-only INT4 or calibrated GPTQ. Both `LongcatCausalLM` and `LongcatFlashForCausalLM` resolve to this route. Continuous dispatch keeps separate KV for the two attention calls in each block. [LongCat Flash decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/longcat_flash.py) |
| Hy4-preview text (`hy_v4`) | Convert the causal backbone with weight-only INT4. The paged cache retains latent and rotary keys, and shared indexer layers reuse token selections from the preceding full indexer. Conversion omits the auxiliary draft predictor. [Hy4-preview decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/hy_v4.py) |
| MiMo-V2.5-Pro and Pro-Base (`mimo_v2`) | Convert the released fused block-FP8 text checkpoints with weight-only INT4 or calibrated GPTQ. Conversion deinterleaves the released tensor-parallel rows into contiguous Q, K, and V ranges under `self_attn.fused_qkv.weight`. Use the fused QKV layout with an explicit attention schedule. [MiMo-V2 decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/mimo_v2.py) |

For custom Reformer checkpoints, `local_chunks` and `lsh_chunks` group the chunk length, before/after counts, and attention dropout. The defaults for both are 64 tokens, one preceding chunk, and zero following chunks. `lsh_hash` holds the number of hash rounds (default 1), bucket count or factors, and seed. Explicit `num_buckets` values must be positive even integers. Continuing a populated standalone cache requires the same `num_hashes` used for prefill. Conversion writes the original checkpoint fields, including `local_attn_chunk_length`, `lsh_attn_chunk_length`, `num_hashes`, `num_buckets`, and `hash_seed`. [Reformer configuration](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/reformer_config.py) · [Cache continuation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/reformer.py)

Bamba and Granite MoE Hybrid accept a `mixer` group for state-space heads, groups, state size, convolution width, chunk size, and biases. Checkpoints retain the corresponding `mamba_*` keys, including `mamba_n_heads` and `mamba_n_groups`. For standalone linear-attention layers, an omitted `mamba_d_head` defaults to 64 for Bamba and to the expanded width divided by the head count for Granite MoE Hybrid. [Mixer fields](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/ssd_config.py) · [Standalone defaults](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/hybrid_config.py)

### ERNIE 4.5 text

The dense `ernie4_5` and MoE `ernie4_5_moe` text decoders support weight-only conversion and packed inference with 4-bit AWQ GEMM, GPTQ v1, and GPTQ v2. Both use full causal attention with interleaved rotary embeddings and paged KV caching. Use `calibration_data` with the dense `ernie4_5` model for [calibrated GPTQ](GPTQ#calibrate-a-local-checkpoint). [Standalone decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/ernie45.py) · [Calibration plans](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/calibration.py)

The MoE decoder supports routed and shared experts and keeps router weights and score-correction bias in FP32. Conversion copies the checkpoint's draft (multi-token prediction) tensors when present. Standalone generation runs the main decoder layers. [Router and checkpoint tests](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_standalone_ernie45.py)

### Granite SWASH

The dense `granite_swa` and MoE `granitemoe_swa` decoders load 4-bit AWQ GEMM, GPTQ v1, and GPTQ v2 checkpoints. Both support weight-only conversion from dense safetensors. The MoE route supports routed experts and optional shared experts. For calibrated GPTQ conversion with `calibration_data`, use the dense `granite_swa` model. [Dense decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/granite.py) · [MoE decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/granitemoe.py) · [Calibration plans](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/calibration.py)

Both decoders use one learned attention sink per head. The checkpoint's `layer_types` selects full or sliding attention per layer. Omit it to use full attention every fourth layer starting at layer 0 and sliding attention in the other layers. The default `sliding_window` is 128 tokens. `layer_rope_theta` sets the rotary base for each layer. A base of zero skips rotary embeddings for that layer. [Layer schedule](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/granite.py)

### DBRX and Raon1-Mini text

For `dbrx` and `dbrx_converted` safetensors, pass unpadded token-ID rows as `calibration_data` to `quantize_checkpoint()` with `checkpoint_format="gptq_v2"`. Both source layouts use the same GPTQ calibration groups and produce the split expert layout for packed loading and continuous decoding. [DBRX calibration plan](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/calibration.py) · [DBRX decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/dbrx.py)

For an original `dbrx` checkpoint, the standalone reader accepts `Wqkv.weight` or `fused_qkv.weight` under `norm_attn_norm.attn` or `norm_attn_norm.self_attn`. It exposes the fused tensor as separate `q.weight`, `k.weight`, and `v.weight` entries under `norm_attn_norm.self_attn`. [DBRX checkpoint normalization](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/dbrx.py)

The `raon1_mini` route converts dense weights or the published final and preview MXFP8 checkpoints to AWQ GEMM or GPTQ v2. Use `group_size=32` for the released projection widths. Sequential GPTQ accepts unpadded token-ID rows. For inference, call the packed model with token IDs or use continuous dispatch. Supply `reasoning_effort` on a direct forward or at dispatcher creation to override the checkpoint's default. Keep the effort fixed while extending a cached sequence. [Raon1-Mini conversion](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#raon1-mini-text) · [Raon1-Mini decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/raon1_mini.py)

### DeepSeek V4.1 mixed checkpoints

`load_checkpoint()` supports the original block-32 mixed FP8/FP4 DeepSeek V4.1 checkpoint and its standalone INT4 GPTQ v2 conversion. Both use BF16 compute and unpadded prompts. For image prefill, pass `input_ids`, `pixel_values`, and `image_grid_thw` from a compatible processor. If the checkpoint has Engram tables, install the standalone wheel with its `engram` extra and keep the local `tokenizer.json`. [Model inputs](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/deepseek_v41/model.py)

The standalone loader and converter accept the published tensor names directly. During inventory validation, they resolve `layers.N.attn` and `mtp.N.attn` to `self_attn` under the same layer and apply the [published vision key mappings](DeepSeek-V4.1-Flash-Module-Inventory#whole-checkpoint-view).

For conversion, use `quantize_checkpoint(source, destination, checkpoint_format="gptq_v2", group_size=32)` with a new destination directory. This route uses round-to-nearest and preserves the source layouts of the Engram tables, media tower, and draft head. [Checkpoint loader and converter](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/deepseek_v41/checkpoint.py) · [Standalone installation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#install-the-standalone-runtime) · [Integrated model and checkpoint layout](DeepSeek-V4.1-Flash-Module-Inventory)

### Dream v0 diffusion generation

Convert the local Dream-v0-Instruct-7B or Dream-v0-Base-7B safetensors to INT4 AWQ GEMM or GPTQ v2. Released checkpoints declare `model_type="Dream"` and `architectures=["DreamModel"]`, which select the `dream` decoder. The converter retains the generation configuration and tokenizer assets. [Decoder resolution](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/llama.py#L1102-L1120) · [Released layouts](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#dream-v0)

Pass a rank-two integer tensor to `model.diffusion_generate(input_ids, max_new_tokens=32, steps=16, alg="entropy")`. The default tensor result contains the prompt followed by the completed continuation. For multiple requests, use `model.continuous_dispatch(generation_kwargs={"steps": 16, "alg": "entropy"})`. Each request emits continuation tokens after its final refinement pass. The model recomputes keys and values as the canvas changes. [Dream decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/dream.py)

The standalone Dream asset loader prefers native TokeNicer when the supplied vocabulary, merges, and Dream tokenizer configuration qualify. If the installed TokeNicer or token rules cannot use the native route, the loader uses the existing BPE implementation. The explicit `tokenizer.json` loader also uses native TokeNicer for qualified Qwen2, Qwen3, and Qwen4 serialized graphs, with the serialized fast tokenizer available as fallback. [Standalone asset selection](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/local_asset.py)

### LLaDA2 MoE block diffusion

The `llada2_moe` route converts LLaDA2 safetensors to weight-only INT4 AWQ GEMM or GPTQ v2, and supports [sequential GPTQ calibration](GPTQ#calibrate-a-local-checkpoint). For 2.0 and 2.1, set `llada_version` in the local source `config.json` to `"2.0"`, `"2.0-mini-preview"`, `"2.0-flash-preview"`, `"2.0-cap"`, or `"2.1"` to match the checkpoint. The loader identifies 2.2 by the integer `expert_capacity`, `block_size`, `delete_token_id`, and `split_token_id` fields. [Checkpoint normalization](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/llada.py)

For one prompt row, call `model.generate(input_ids, gen_length=32, block_length=32, steps=8)`. For concurrent requests, call `model.continuous_dispatch(generation_kwargs={"block_length": 32, "steps": 8})`. The dispatcher rounds `page_size` up to a multiple of `block_length`. It can reuse complete pages of committed prompt or generated tokens across requests. The default `max_prefix_pages=256` bounds the shared pages. Set it to `0` to disable reuse. [Block diffusion sampler](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/llada_sampling.py) · [Paged dispatcher](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/diffusion_dispatch.py)

In the LLaDA2 streaming sampler, only EOS in the generated span can end the response. The `2.0-mini-preview` sampler includes the prompt in its result. The other versions using this sampler return continuation tokens. [EOS handling](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/llada_sampling.py)

### Nemotron-Labs Diffusion text generation

Use `quantize_checkpoint()` for the 3B, 8B, and 14B Base and Instruct text checkpoints (`nemotron_labs_diffusion`). Weight-only INT4 conversion supports AWQ GEMM and GPTQ v2, preserves the `encoder` and `diffusion_head` weight names, and copies the tokenizer assets. The 3B and 8B Base releases use a 4,096-position rotary configuration. Extended-context text releases are also supported. [Checkpoint support](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#nemotron-labs-diffusion-text) · [Standalone decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/nemotron_labs_diffusion.py)

Use `model.ar_generate(input_ids, max_new_tokens=32)` for causal generation or `model.generate(input_ids, max_new_tokens=32, block_length=8)` for block diffusion. Each returns token IDs including the prompt and a model evaluation count. Use `model.continuous_dispatch()` for concurrent diffusion requests. Only finalized tokens extend the cache. Dispatch can reuse the prompt KV when the ordered batch of complete prompts and the attention mode match. Partial matches run a full prefill. Each request gets a writable tail page. Set `max_prefix_pages=0` to disable cross-request reuse. [Generation and dispatch](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/nemotron_labs_diffusion.py)

For batched causal generation, rows that emit EOS are padded while unfinished rows continue, using EOS as the padding token if the config has no pad token. For block diffusion, one row reaching EOS leaves the rest of the batch refining its unresolved positions. [Standalone batched generation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/nemotron_labs_diffusion.py) · [Bundled Transformers sampler](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/nemotron_labs_diffusion/generation.py)

On the bundled Transformers model, `linear_spec_generate()` caps committed tokens at `max_new_tokens`. Pass `max_thinking_tokens` and `end_think_token_id` together to insert the thinking terminator at the budget boundary if the model has yet to emit it and the output budget has room. A zero thinking budget inserts the terminator as the first generated token. [Linear speculative decoding](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/nemotron_labs_diffusion/generation.py)

### Nemotron-Labs Diffusion VLM

Convert the released 8B VLM (`nemotron_labs_diffusion_vlm`) with `quantize_checkpoint()` to INT4 AWQ GEMM or GPTQ v2. The Pixtral vision tower and projector stay in floating point. For prepared prompts, pass `pixel_values` and integer `image_sizes` in height-width order with the expanded image placeholders in `input_ids`.

To prepare images locally, import `NemotronLabsDiffusionVLMProcessor` from `gptqmodel_torch.nemotron_labs_diffusion_processor` and call `from_checkpoint(path)`. Pass Pillow images or RGB uint8 CHW tensors in prompt order to `processor.process_messages(messages, images=images, add_generation_prompt=True)`. Move the returned CPU tensors to the model device and pass them to `model.generate(**inputs, max_new_tokens=32, block_length=8)` for direct diffusion generation. Continuous dispatch takes `pixel_values` and `image_sizes` as `processor_inputs`. The same prepared fields work for [GPTQ calibration](GPTQ#calibrate-a-local-checkpoint). [Processor](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/nemotron_labs_diffusion_processor.py) · [VLM decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/nemotron_labs_diffusion_vlm.py)

### DiffusionGemma diffusion generation

The bundled DiffusionGemma port loads checkpoints that store one copy of tied encoder and decoder tensors. It resolves the layerwise tie declarations when binding the checkpoint, so corresponding layers share the loaded weights. [Checkpoint ties](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/checkpoint-and-runtime-contracts.md#pattern-based-tensor-ties)

The `diffusion_gemma` route converts the released 26B-A4B checkpoint to weight-only INT4 AWQ GEMM or GPTQ v2. Set `group_size=64` for this checkpoint because its 704-wide expert projections require a group size that divides 704. The tied token embedding, routers, and vision tower stay in floating point. [Supported checkpoint layout](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#diffusiongemma) · [Converter](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/checkpoint.py)

Call `model.generate(input_ids, max_new_tokens=256)` with rank-two token IDs. Direct generation returns the prompt and completed canvases and rounds the continuation budget up to a whole canvas. For image prompts, also pass prepared `pixel_values`, `image_position_ids`, and `mm_token_type_ids`. With `model.continuous_dispatch()`, supply those fields per request in `processor_inputs`. The dispatcher caps the emitted continuation at the request's `max_new_tokens`. [Sampler](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/diffusion_gemma.py) · [Dispatcher](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/diffusion_dispatch.py)

The dispatcher can reuse complete text prefix pages across requests. On CUDA with FP16 or BF16, it reuses prefill only for the same ordered group of complete prompts. A new group runs a fresh batched prefill to preserve projection rounding. Image-conditioned pages stay private. The converter also accepts [text rows for sequential GPTQ](GPTQ#calibrate-a-local-checkpoint). [Prefix cache and CUDA policy](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/diffusion_dispatch.py)

The default `canvas_length` is `256`. An explicit `self_conditioning_intermediate_size` takes precedence. If omitted, standalone conversion and the native local safetensors config loader can infer it from the self-conditioning gate weight. If no gate shape is available, the width falls back to `text_config.intermediate_size`. [Native config](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/diffusion_gemma/configuration_diffusion_gemma.py) · [Width resolution](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/diffusion_gemma_config.py)

### HRM-Text

The `hrm_text` route converts HRM-Text-1B to weight-only INT4 AWQ GEMM or GPTQ v2 and runs packed generation on CPU or CUDA. The converter splits fused attention and MLP projections and keeps the token embedding, language head, and low-stream seed dense. [Standalone HRM-Text](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/hrm_text.py)

For PrefixLM checkpoints, pass a `token_type_ids` tensor matching `input_ids` at prefill, using `1` for instruction positions that attend bidirectionally. For continuous decoding, pass one row as `processor_inputs={"token_type_ids": [...]}` with the prompt. The scheduler completes bidirectional prefill before appending response tokens and keeps those pages private to the request. Ordinary causal prompts can reuse radix pages. [PrefixLM tests](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_standalone_hrm_text.py)

### Standalone checkpoint inspection

Run either command with one or more local checkpoint directories.

```sh
python -m gptqmodel_torch.checkpoint_inspection --config-only ./model-a ./model-b
python -m gptqmodel_torch.checkpoint_inspection ./model-a ./model-b
```

`--config-only` reports the resolved model type and config metadata. The trusted config registry covers the integrated GPT-QModel registrations. Full inspection also checks safetensors headers and INT4 AWQ GEMM or GPTQ projection layout, and reports stored bytes and logical packed weight count. The command emits one JSON record per directory and exits nonzero if any fail. Config recognition and header validation can succeed before standalone inference support exists for that architecture. [Inspection command and coverage](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#inspect-checkpoint-configs-and-packed-tensors)

The [standalone registry audit](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#what-the-audit-measures) reports `published_checkpoint_route` when a pinned release uses another model type. Marin-32B Base declares `qwen3`. Standalone loading and calibrated GPTQ support both `qwen3` and the `marin` alias with the same Qwen3 layout. [Pinned Marin-32B Base config](https://huggingface.co/marin-community/marin-32b-base/blob/f19b346615212ff9a6d92c10861a9cdb100cbf97/config.json)

### Standalone conditional inference

Use the causal decoder checkpoint for BART, mBART, Pegasus, Blenderbot, Blenderbot Small, PLBART, Marian, MVP, TrOCR, or BigBird-Pegasus. Pass decoder prefix tokens as `input_ids`. To condition on a source, pass `encoder_hidden_states` shaped `[batch, source_length, d_model]` from the matching encoder. TrOCR uses `cross_attention_hidden_size` for the source width when configured. Optionally pass `encoder_attention_mask` shaped `[batch, source_length]`. Zeros mask source positions. For continuous decoding, pass one encoded source per request through `processor_inputs` using the same field names. Marian checkpoints with separate source and target vocabularies use `decoder_vocab_size` for both the target embedding and the language head. [BART-family decoders](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/bart.py)

BERT-family checkpoints must declare `is_decoder: true` and use a supported causal head. BERT and RoBERTa-family decoders use absolute position embeddings. The RoBERTa-family layouts are `RobertaForCausalLM`, `CamembertForCausalLM`, `XLMRobertaForCausalLM`, and `Data2VecTextForCausalLM`. The standalone runtime also accepts the causal `RobertaPreLayerNormForCausalLM`, `ElectraForCausalLM`, `MegatronBertForCausalLM`, `RemBertForCausalLM`, and `XLMRobertaXLForCausalLM` layouts. Pass precomputed `encoder_hidden_states` and an optional `encoder_attention_mask` for cross-attention. For a BERT-family decoder, cross-attention additionally requires `add_cross_attention=True`. [BART decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/bart.py) · [BERT-family decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/bert.py)

For `model_type="roformer"`, use a causal `RoFormerForCausalLM` checkpoint with `is_decoder: true`. The decoder reads the checkpoint's rotary position table and also rotates attention values when `rotary_value: true`. The sharded conversion tests cover AWQ GEMM and GPTQ v2. [RoFormer checkpoint tests](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_standalone_bert.py)

RoCBert can receive prompt-aligned `input_shape_ids` and `input_pronunciation_ids`. For continuous decoding, provide these features in each request’s `processor_inputs`. [RoCBert input handling](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/roc_bert.py)

XGLM decoders built with `add_cross_attention=True` accept the same source tensors. [XGLM decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/xglm.py)

For ProphetNet (`ProphetNetForCausalLM`), pass decoder token IDs and optional prepared `encoder_hidden_states` and `encoder_attention_mask`. For `ngram > 1`, direct forward additionally exposes `logits_ngram` with shape `[batch, ngram - 1, length, vocabulary]`. Continuous greedy decoding uses the first prediction stream. For BigBird (`big_bird`), use `BigBirdForCausalLM` with `is_decoder: true` and `attention_type: "original_full"`. [ProphetNet decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/prophetnet.py) · [BigBird causal validation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/bert.py)

ProphetNet uses the same `relative_position` settings for its content and future prediction streams. The checkpoint fields are `num_buckets` (default 32) and `relative_max_distance` (default 128). At least two buckets are required, and the maximum distance must exceed half the bucket count rounded down. [ProphetNet relative positions](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/prophetnet_config.py)

#### Causal XLM generation

Use a safetensors checkpoint with the `XLMWithLMHeadModel` architecture, `model_type="xlm"`, and `causal=true`. Weight-only conversion packs the attention and MLP projections. For direct forward, pass per-token `langs` when needed. For continuous decoding, pass `processor_inputs={"lang_id": language_id}` with optional prompt-aligned `langs`. If you pass only `langs`, the final prompt language also conditions generation. The decoder scores a temporary mask position and commits the real tokens to the paged cache. Explicit language inputs use private pages. [Standalone XLM](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/xlm.py)

#### X-MOD language selection

Use an `XmodForCausalLM` safetensors checkpoint with `model_type="xmod"` and `is_decoder=true`. The published X-MOD Base masked-LM checkpoint needs a causal safetensors export for this route. Weight-only INT4 AWQ GEMM or GPTQ v2 packs the self-attention and feed-forward projections. The language adapters, norms, and optional encoder cross-attention stay in floating point. [Causal decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/bert.py) · [Checkpoint requirements](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md)

Pass `lang_ids` as one integer index into the checkpoint's `languages` list per batch row. A new forward uses the configured `default_language` if you omit `lang_ids`. A cached continuation reuses its language selection. For continuous decoding, submit `processor_inputs={"lang_ids": [language_id]}` for each single request. The same request can supply `encoder_hidden_states` and `encoder_attention_mask` when the checkpoint enables cross-attention. [Language selection and dispatch](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/xmod.py)

#### Decode a Whisper segment

Load a packed `WhisperForConditionalGeneration` checkpoint. For each request, pass one fixed-length log-Mel segment shaped `[1, num_mel_bins, 2 * max_source_positions]` and the decoder prefix IDs for the language, task, and timestamp mode you want. `WhisperWaveformProcessor` produces `input_features` and `attention_mask` from a mono floating-point or signed `int16` PCM tensor at the checkpoint's sampling rate. It pads or truncates each recording to one configured segment. [Waveform processor](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/whisper_audio.py)

```python
from gptqmodel_torch import load_checkpoint
from gptqmodel_torch.whisper_audio import WhisperWaveformProcessor


def decode_segment(directory, mono_pcm, sampling_rate, decoder_prefix_ids, eos_id):
    model = load_checkpoint(directory, device="cpu")
    prepare = WhisperWaveformProcessor.from_checkpoint(directory)
    source = prepare(mono_pcm, sampling_rate=sampling_rate)
    engine = model.continuous_dispatch()
    engine.submit(
        0,
        decoder_prefix_ids,
        processor_inputs=source,
        max_new_tokens=32,
        eos_token_ids=[eos_id],
    )
    generated = []
    finished = False
    while not finished:
        for _, token, finished in engine.step():
            generated.append(token)
    return generated
```

The dispatcher encodes the segment once and keeps cross-attention state per request. When calling the conditional model directly, pass `decoder_input_ids` with `input_features` or `encoder_outputs`. With `WhisperForCausalLM`, pass `input_ids` and optionally `encoder_outputs=(hidden_states,)` for conditioning on already encoded audio. The causal dispatcher takes those states via `processor_inputs={"encoder_outputs": (hidden_states,)}` at submission. [Whisper decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/whisper.py) · [Checkpoint and dispatch details](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#decode-a-whisper-segment)

`WhisperForCausalLM` uses a private copy of its config for decoder-only operation, so a conditional-generation model can still use the original config for audio input. For `ParakeetForCTC`, supplying `labels` keeps the encoder's valid input lengths available for CTC loss even if the caller sets `output_attention_mask=False`. [Whisper implementation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/whisper/modeling_whisper.py) · [Parakeet implementation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/parakeet/modeling_parakeet.py)

### Qwen2-VL text features

Load a headless Qwen2-VL or Qwen2.5-VL text checkpoint with `load_checkpoint()`. Call `model(input_ids=ids, use_cache=True)` and read `last_hidden_state` for one feature vector per token. Pass the returned `cache` on the next call to continue the sequence. For token generation, load the corresponding conditional-generation checkpoint with its trained language head. [Standalone text implementation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/qwen2_vl.py) · [Notes and parity coverage](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#reusing-port-implementations)

If an older build raises `RecursionError` while constructing a headless text decoder, use a build containing the root token embedding fix. It resolves the embedding directly on the text backbone, including in the headless Qwen2-VL and GLM-4V MoE routes. [Standalone decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/llama.py) · [PR #8024](https://github.com/ModelCloud/GPTQModel/pull/8024)

<a name="standalone-image-conditioned-inference"></a>

### Byte Latent Transformer byte generation

During loading and quantization, GPT-QModel maps the local encoder and decoder’s `cross_attn_layers` checkpoint projections `q_proj`, `k_proj`, `v_proj` and `o_proj` to `q`, `k`, `v` and `out`, respectively. [Attention key mapping](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/attention_keys.py)

Convert the Hugging Face-layout BLT-1B checkpoint (`blt`) with weight-only AWQ GEMM or GPTQ v2. The entropy patcher, local byte encoder and decoder, hash embedding, and byte output head retain their source representation. Use the converted checkpoint's `tokenizer.json` with `load_tokenizer()` or pass byte IDs directly to `model.generate_tokens(input_ids, max_new_tokens=...)`. Continuous dispatch recomputes patch boundaries from each request's complete byte prefix. [Standalone BLT](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/blt.py)

### Decision Transformer trajectory prediction

Convert a local `decision_transformer` safetensors checkpoint to AWQ GEMM or GPTQ v2. The converter packs the trajectory encoder and keeps its embeddings and prediction heads in floating point. Call the model with batched `states`, `actions`, `returns_to_go`, `timesteps`, and an optional binary `attention_mask`. Read `state_preds`, `action_preds`, and `return_preds` on the result. Sequential GPTQ accepts rows with the same named fields in `calibration_data`. The trajectory API requires no tokenizer. [Standalone Decision Transformer](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/decision_transformer.py)

<a id="jev-and-d3-option-scoring"></a>

### JEV, GEV, and D3 option scoring

Convert JEV-9B, GEV-26B-Decide, or D3 (`jev`) to INT4 AWQ GEMM or GPTQ. JEV-9B and GEV conversion fold the publisher's adapter before packing. After preparing the decision checkpoint, the converter maps the released backbone keys to their standalone runtime names. The decision heads stay in FP32. Call the scorer with `input_ids` and equally shaped `marks`, `num_options`, and `question_type_ids`. Marks are one-based token positions. Question types `0`, `1`, and `2` select `noul`, `choice`, and `score`. Split the returned flat `logits` or `probabilities` by the flattened option counts. [Checkpoint key mapping](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/checkpoint.py)

D3 accepts prepared image and video patches with their grids and `mm_token_type_ids`. GEV uses the Gemma 4 MoE backbone and its prepared image and video inputs. Use the [local image processor](#prepare-gemma-4-still-images-locally) for still images. Use `group_size=64` for the released GEV checkpoint. This route runs the published System 1 option head in one forward pass. Sequential GPTQ accepts unpadded text rows and also supports prepared media rows for D3. [Option scoring](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/jev.py) · [Checkpoint conversion](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/jev_checkpoint.py) · [Gemma 4 media inputs](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#gemma-4-media-inputs)

### Standalone media inputs

#### Image, video, and audio inputs

The standalone loader accepts LLaVA in the Hugging Face CLIP/Llama composite layout, DeepSeek-VL with a SigLIP vision tower and Llama text decoder, and Llama 4 in the `Llama4ForConditionalGeneration` layout. Conversion packs supported decoder projections and keeps the vision tower and projector dense. Supply `input_ids` with one image placeholder per projected visual feature and the processor's `pixel_values`. For continuous batching, pass the pixels through `batcher.submit(ids, max_new_tokens=12, processor_inputs={"pixel_values": pixels})`. The dispatcher consumes the image during prompt prefill and then continues from the cached state. [LLaVA decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/llava.py) · [DeepSeek-VL decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/deepseek_vl.py) · [Llama 4 decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/llama4.py)

The standalone Llama 4 text decoder uses the same eager grouped-query attention as the native port, including when it runs inside the image-conditioned model. This fixes image-prompt logit differences caused by attention rounding changing the choice of expert when router scores were nearly tied. [Llama 4 decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/llama4.py) · [PR #6987](https://github.com/ModelCloud/GPTQModel/pull/6987)

Standalone LLaVA (`llava`), InternVL Chat (`internvl_chat`), and the LLaVA-Qwen2 route (`llava_qwen2`, including FastVLM) accept vision MLP keys named `mlp.up` and `mlp.down` from saved checkpoints. The loader maps them to `mlp.fc1` and `mlp.fc2` in the vision tower. [LLaVA key mapping](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/llava.py) · [InternVL Chat key mapping](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/internvl_chat.py) · [LLaVA-Qwen2 key mapping](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/fastvlm/model.py)

Gemma 3 accepts preprocessed `pixel_values`. Qwen2-VL and Qwen2.5-VL accept flattened image patches with `image_grid_thw` or video patches in `pixel_values_videos` with `video_grid_thw`. For Qwen2-Audio prefill, supply `input_features` and the matching `feature_attention_mask`. Use the checkpoint's processor to construct the matching input tensors and prompt tokens. [Gemma 3 decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/gemma3_vision.py) · [Qwen vision decoders](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/qwen2_vl.py) · [Qwen2-Audio decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/qwen2_audio.py)

Qwen3-VL and Qwen3-VL-MoE use processor-expanded `input_ids`, `mm_token_type_ids`, and the same patch and grid argument names. Keep the timestamp tokens in video prompts. Both routes support image, video, and mixed-media prefill with DeepStack features. The MoE converter also accepts fused source experts and packs the expert projections separately. [Qwen3-VL decoders](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/qwen3_vl.py) · [Checkpoint coverage](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#reusing-port-implementations)

Standalone Qwen3-VL-MoE can initialize both dense and routed MLP layers when opening a packed checkpoint. [MLP construction](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/qwen3_vl.py) · [PR #6971](https://github.com/ModelCloud/GPTQModel/pull/6971)

The Qwen3.5 multimodal routes use `qwen3_5` and `qwen3_5_moe` with the same prepared image or video patches, grid metadata, and `mm_token_type_ids`. Their decoder retains both paged KV and gated-delta state. [Qwen3.5 multimodal decoders](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/qwen3_vl.py)

The Qwen4 conditional generators support the dense `qwen4`, `qwen4_dense`, and `qwen4dense` keys, the released `qwen4_moe` and `qwen4moe` keys, and experimental `qwen4_exp`. They take the same prepared media inputs as Qwen3.5. A causal architecture, `language_model_only: true`, or the exact legacy Qwen4-Exp 35B text configuration selects the text decoder. Text decoder tensors live under `model`; conditional decoder tensors live under `model.language_model`. The MoE converter handles sharded per-layer embeddings and preserves local `tokenizer-compat` assets when present. [Qwen4 multimodal decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/qwen3_vl.py) · [Per-layer embeddings](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/qwen4_ple.py)

North Micro Vision (`cohere_compass`) takes expanded prompt IDs, `pixel_values`, and `image_grid_thw`. EXAONE 4.5 (`exaone4_5`) takes flattened image or video patches with their matching grid tensors. Its decoder uses sequential positions for all prompt tokens, including media placeholders, and weight-only conversion preserves the floating-point vision tower and the `mtp.*` tensors. [North Micro Vision decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/cohere_compass_vl.py) · [EXAONE 4.5 decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/exaone_vision.py)

GLM-OCR (`glm_ocr`, `GlmOcrForConditionalGeneration`) accepts text, image, or video prompts. For media, pass expanded `input_ids`, `mm_token_type_ids`, and flattened image patches as `pixel_values` with `image_grid_thw` or video patches as `pixel_values_videos` with `video_grid_thw`. For continuous decoding, pass the media fields in each request’s `processor_inputs`. Conversion packs the main text projections and preserves any draft layer tensors in the output checkpoint. Ordinary generation uses the main decoder. [GLM-OCR decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/glm_vision.py) · [Processor input handling](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/qwen2_vl.py)

For Mllama (`MllamaForConditionalGeneration`), pass tiled `pixel_values`, `aspect_ratio_ids`, and `aspect_ratio_mask`. Include the processor's `cross_attention_mask` to preserve token-to-image visibility. The text-only `mllama_text_model` route uses `MllamaForCausalLM` checkpoints. [Mllama decoders](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/mllama.py)

SmolVLM and SmolVLM2 checkpoints with a Llama text decoder accept `pixel_values` shaped `[batch, images, channels, height, width]` and an optional `pixel_attention_mask`. [SmolVLM decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/smolvlm.py)

Gemma 4 and Gemma 4 Unified take processor-produced `pixel_values` and `image_position_ids` for images, `pixel_values_videos` and `video_position_ids` for video, or `input_features` with an optional `input_features_mask` for audio. For regular Gemma 4, these are flattened RGB patches with two-axis positions for vision and batched mel spectrograms with time masks for audio. Pass the checkpoint processor's expanded `input_ids` and `mm_token_type_ids` with the media tensors. [Gemma 4 media inputs](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#gemma-4-media-inputs) · [Gemma 4 Unified decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/gemma4_unified.py)

Gemma 4 and Gemma 4 Unified text-only dispatch substitute the text padding ID for media placeholders before embedding and preserve the original IDs in generated output. Gemma 4's standalone vision tower centers patches before casting them to the input projection's dtype, then pools and standardizes features in FP32 before returning them in the activation dtype. [Text dispatch](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/gemma4_unified.py) · [Vision tower](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/gemma4_media.py)

#### Prepare Gemma 4 still images locally

Use `Gemma4ImageProcessor.from_checkpoint(checkpoint_dir)` for a local `gemma4` checkpoint with a patch vision tower or for GEV-26B-Decide. It reads the checkpoint's image processor and tokenizer assets and accepts Pillow images or `torch.uint8` RGB tensors in CHW order. Supply one image per `<|image|>` marker in the rendered prompt, in prompt order.

```python
from gptqmodel_torch.gemma4_image import Gemma4ImageProcessor

prepare = Gemma4ImageProcessor.from_checkpoint(checkpoint_dir)
inputs = prepare("Describe <|image|>.", images=image)
output = model(**inputs)
```

Set `add_special_tokens=False` if the rendered chat template already supplies special tokens. The optional `max_soft_tokens` override accepts 70, 140, 280, 560, or 1120. It defaults to the checkpoint's setting, or 280 when omitted there. The processor returns expanded `input_ids`, `attention_mask`, and `mm_token_type_ids`, plus `pixel_values` and `image_position_ids` for the supplied images. [Gemma 4 image processor](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/gemma4_image.py)

#### Gemma 4 26B-A4B MoE

Convert the released `gemma4` checkpoint to INT4 AWQ GEMM or GPTQ with `group_size=64` for its 704-wide expert projections. Sequential GPTQ takes unpadded token-ID rows. The converter packs fused expert banks as individual gate, up, and down projections and leaves the router gains, branch norms, token embeddings, and vision tower in floating point. The packed model accepts text and the prepared Gemma 4 image and video inputs above, both directly and through continuous dispatch. Text requests can reuse prefix pages. Media requests keep their own pages. [Checkpoint conversion and generation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#gemma-4-26b-a4b-moe) · [Gemma 4 decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/gemma4.py)

#### Prepare Qwen-VL still images locally

Use `QwenVLImageProcessor.from_checkpoint(path)` from `gptqmodel_torch.qwen_image` for Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Qwen3.5, and SenseNova Loop still images. Pass a rendered prompt with one `<|image_pad|>` marker per image and the checkpoint's vision delimiters. Supply Pillow images or RGB uint8 CHW tensors in prompt order as `processor(prompt, images=images)`. It returns `input_ids`, `pixel_values`, `image_grid_thw`, and `mm_token_type_ids`. For continuous decoding, submit the IDs as the prompt and the other fields as `processor_inputs`. [Qwen-VL image processor](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/qwen_image.py)

#### Prepare Qwen-VL video locally

Use `QwenVLVideoProcessor.from_checkpoint(path)` from `gptqmodel_torch.qwen_video` with those same families. Pass a rendered prompt with one `<|video_pad|>` marker per clip and decoded uint8 RGB tensors shaped `[frames, 3, height, width]` in prompt order. For example, `processor(prompt, videos=frames, source_fps=30.0)` prepares a single clip recorded at 30 FPS. Submit its `input_ids` as the prompt and its prepared tensors, including `pixel_values_videos`, `video_grid_thw`, and `mm_token_type_ids`, as `processor_inputs`.

By default, Qwen2-VL and Qwen2.5-VL keep the supplied frames. To sample, pass `do_sample_frames=True` and choose `num_frames` or `fps`. Supply `source_fps` when sampling those families by FPS. Qwen2.5-VL emits `second_per_grid_ts`. Qwen3-VL, Qwen3.5, and SenseNova Loop build timestamped groups and default to sampling at 2 FPS unless their processor assets override that value. [Qwen-VL video processor](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/qwen_video.py)

#### Prepare Qwen2-Audio prompts from PCM

Use `Qwen2AudioProcessor.from_checkpoint(path)` from `gptqmodel_torch.qwen2_audio`. Pass the rendered prompt with one `<|AUDIO|>` marker per recording, then call `processor(prompt, audio=pcm, sampling_rate=16000)` for the published Qwen2-Audio release. Supply mono unit-amplitude floating-point or signed int16 PCM. The checkpoint settings determine the sample rate, segment length, and mel bins. The published release uses 16 kHz, 30-second segments, and 128 bins. Resample recordings to the checkpoint rate before calling. The processor pads or truncates each recording and expands the matching marker. Submit the returned `input_ids` and use `input_features` and `feature_attention_mask` as `processor_inputs` for dispatch. [Qwen2-Audio processor](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/qwen2_audio.py) · [PCM preparation example](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#prepare-qwen2-audio-from-pcm)

#### Nemotron 3 Nano Omni prepared images and video

Convert the BF16 `nemotronh_nano_omni_reasoning_v3` checkpoint to weight-only INT4 AWQ GEMM or GPTQ v2 with `group_size=64`. The converter retains the C-RADIO tower, Parakeet tower, and media projectors in floating point. For an image prompt, pass normalized `pixel_values` shaped `[patches, 3 * patch_size ** 2]` and `image_grid_hw` with one height-width patch grid per image. For a video prompt, pass normalized `pixel_values_videos` shaped `[frames, 3, height, width]` with a single prompt row. In the released checkpoint, use token ID 18 once per projected patch group before any video pruning. Use separate requests for images and videos.

Pass the tensors directly with `input_ids` or use `processor_inputs` for continuous dispatch. Each media request owns its cache pages and recurrent state. Text requests can reuse cached prompts. [Nemotron Omni decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/nemotron_omni.py) · [Prepared media contract](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#nemotron-3-nano-omni-prepared-images-and-video)

#### Nemotron 3 Nano Omni prepared audio

Supply floating-point log-mel frames as `input_features` with shape `[clips, frames, 128]` for the published BF16 checkpoint. For clips of different lengths, supply a binary, right-padded `input_features_mask` of shape `[clips, frames]`, with 1 for valid frames. Use audio placeholder token ID 27 once per projected feature. With a mask, the count is the valid frame count divided by eight and rounded down, plus one, capped at the encoded clip length. An unmasked batch uses all encoded frames for each clip.

The Parakeet tower and audio projector stay in floating point through weight-only conversion. A prompt can combine audio with prepared images or prepared video. Pass the same fields in `processor_inputs` for continuous dispatch, where each audio request owns its prefill state. [Nemotron Omni decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/nemotron_omni.py) · [Prepared audio contract](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#prepared-mel-audio)

#### Gemma 3n text, image, and audio

Use the base standalone wheel for `gemma3n_text` (`Gemma3nForCausalLM`). Install the standalone wheel with its `gemma3n` extra (`gptqmodel-torch[gemma3n]`) for `Gemma3nForConditionalGeneration`. The extra adds `timm>=1.0.22` for the MobileNetV5 vision tower.

The standalone loader accepts the released E2B and E4B checkpoints' `k_proj.weight` and `v_proj.weight` tensors on KV-sharing consumer layers, as well as the canonical `k.weight` and `v.weight` spellings. It checks their shape and dtype before discarding them. Those layers read the KV cache from their producer layers. [Gemma 3n checkpoint normalization](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/gemma3n.py)

Pass the checkpoint processor's expanded `input_ids` with `pixel_values` for images or `input_features` and `input_features_mask` for audio. For continuous decoding, pass the prepared media tensors as `processor_inputs` for each request. The decoder retains its shared KV pages across decode steps. [Gemma 3n media inputs](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#gemma-3n-text-image-and-audio) · [Wheel metadata](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/scripts/standalone-wheel.toml)

#### GLM-4V and Voxtral prepared media

Standalone GLM-4V (`glm4v`) and GLM-4V MoE (`glm4v_moe`) support weight-only INT4 AWQ GEMM and GPTQ v2 conversion of the text projections. Use `group_size=64` for the released GLM-4V MoE geometry. For images, supply expanded prompt IDs, `mm_token_type_ids`, flattened `pixel_values`, and `image_grid_thw`. For video, supply `pixel_values_videos` and `video_grid_thw` with the prompt and modality IDs. Provide the prepared media fields in each request's `processor_inputs` for continuous decoding. The `glm4v_moe_text` route returns cached language features without the vision tower. [GLM-4V decoders](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/glm_vision.py)

Voxtral Mini 3B and Small 24B (`voxtral`) support weight-only AWQ GEMM or GPTQ v2 conversion of the text projections. For the released checkpoints, pass log-Mel `input_features` shaped `[segments, 128, 3000]` and include 375 audio placeholders (token ID 24) per segment in recording order. For continuous decoding, pass the features in `processor_inputs={"input_features": features}` when submitting the request. Audio encoding runs during prefill, with KV pages kept private to the request. [Voxtral workflow](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#decode-text-from-prepared-voxtral-audio)

#### GLM-ASR prepared audio

The standalone `glmasr` route packs the GLM-ASR-Nano-2512 text decoder in weight-only AWQ GEMM or GPTQ v2. The audio tower, projector, and tied embeddings stay in floating point. Supply log-Mel `input_features` shaped `[segments, 128, frames]` and an `input_features_mask` shaped `[segments, frames]`. Pad the feature tensor so the stride-two encoder output has a whole number of four-frame groups. For each segment, put `ceil(valid_mel_frames / 2) // 4` occurrences of token ID `59260` in the prompt, in segment order. Pass both tensors in `processor_inputs` for continuous decoding. [GLM-ASR decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/glmasr.py) · [Continuous dispatch example](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#decode-text-from-prepared-glm-asr-audio)

The standalone GLM-ASR loader accepts both the released audio MLP names `fc1` and `fc2` and the `up` and `down` names from dense checkpoints written by the bundled port. [Audio checkpoint normalization](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/glmasr.py)

#### Microsoft GIT images and video

Use the `git` route with the causal safetensors checkpoint. Weight-only INT4 AWQ GEMM or GPTQ v2 packs the decoder's attention and feed-forward projections. The CLIP tower, visual projection, and learned frame positions stay in floating point. Pass `pixel_values` shaped `[batch, channels, height, width]` for images or `[batch, frames, channels, height, width]` for video, along with the prompt token IDs. Pass the pixels in each request's `processor_inputs` for continuous decoding. For direct cached decoding, supply them during prefill and use the returned cache for subsequent tokens. [GIT decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/git.py)

#### MOSS transcription and diarization

For `moss_transcribe_diarize`, use `MossTranscribeDiarizeWaveformProcessor.from_checkpoint(path)` with mono 16 kHz PCM. The processor returns `input_features`, a per-chunk `input_features_mask`, and a sample-level `padding_mask`. Pass all three in each request's `processor_inputs`. With the released merge size of four, include `ceil(valid_mel_frames / 8)` audio markers (ID `151671`) per chunk in recording order and keep the prompt's timestamp markers. Weight-only AWQ GEMM and GPTQ v2 pack the Qwen3 text projections. The Whisper tower, projector, and tied embeddings stay in floating point. [MOSS waveform processor and decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/moss_transcribe_diarize.py)

#### OmniASR LLM waveform decoding

For the generative `omniasr` checkpoint, use `OmniAsrWaveformProcessor.from_checkpoint(path)` and call it with mono PCM and `sampling_rate=16000` for the released processor. It returns `input_values` shaped `[audio, 1, samples]` and a sample-level `padding_mask`. Use the processor's `audio_token_counts(padding_mask)` to count the audio markers (ID `10289` for the release) in the prompt for each clip. For continuous decoding, pass both tensors in `processor_inputs`. Weight-only INT4 AWQ GEMM and GPTQ v2 pack the Llama text projections and keep the waveform encoder and projector in floating point. [OmniASR processor and decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/omniasr.py)

#### MiMo-V2.5 prepared media

MiMo-V2.5 and V2.5-Base use the `mimo_v2` route with the vision and audio encoder configs. Pass expanded prompt IDs with `pixel_values` and `image_grid_thw` for images, `video_pixel_values` and `video_grid_thw` for video, or `audio_codes` for audio. You can also supply projected `image_embeds`, `video_embeds`, or `audio_embeds` shaped `[tokens, hidden]`. Use the checkpoint's modality placeholder IDs and match one placeholder to each projected row. Supply the media only at prefill, through each request's `processor_inputs` for continuous decoding. [MiMo-V2.5 media decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/mimo_v2_media.py)

Conversion packs the text projections and retains the vision tower, speech embeddings, and audio encoder in floating point. Use weight-only AWQ GEMM or GPTQ, or pass token IDs as `calibration_data` for calibrated GPTQ. [Converter](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/checkpoint.py) · [Calibration plans](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/calibration.py)

For vision attention sinks, the standalone loader accepts keys under `visual.` ending in `.self_attn.sinks` or `.self_attn.attention_sink_bias` and resolves both to `.self_attn.sinks`. [MiMo-V2.5 checkpoint normalization](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/mimo_v2_media.py)

#### Dots3 Note prepared media

Convert the published BF16 or block-FP8 Preview safetensors with `quantize_checkpoint()`. The `dots3_note` route packs the causal text projections with AWQ GEMM or GPTQ v2 and keeps the media towers dense. The same checkpoint supports text continuation and media-conditioned decoding on CPU and CUDA.

Supply flattened image patches as `pixel_values` with `image_grid_thw`, video patches as `pixel_values_videos` with `video_grid_thw`, or log-Mel chunks as `input_features` with `chunk_sample_lengths` in waveform samples. You can also supply projected features through `mm_encoder_outputs`, keyed by `"image"`, `"video"`, or `"audio"`. Use the checkpoint's chat template and expand the prompt to one placeholder ID per projected feature. Pass the prepared inputs in each continuous-decoding request's `processor_inputs`. Media prefill pages stay private to the request. [Standalone Dots3 Note decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/dots3_note.py)

#### Granite Docling V2 page tiles

Convert the 500M or 2B BF16 safetensors with weight-only INT4 AWQ GEMM or GPTQ v2. The text projections are packed, and the vision tower, connector, optional density router, and tied vocabulary weights stay in floating point. The decoder supports prepared tiles on CPU and CUDA.

Supply `pixel_values` shaped `[batch, tiles, 3, 512, 512]` and use `pixel_attention_mask` to mark valid tiles in padded batches. Expand each tile to 64 image placeholder IDs for the 500M coarse route, or 256 for the 500M fine route and the 2B checkpoint. The 500M model can call `predict_fine_route(pixel_values, pixel_attention_mask)` before prompt expansion. For a 500M fine batch, pass an all-true `tile_fine_mask` with one entry per row. Omit the mask for the 500M coarse route and the 2B checkpoint. Pass the prepared tensors as `processor_inputs` for continuous decoding. Use the integrated route for raw page preparation and calibrated GPTQ. [Standalone Docling decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/granite_docling.py)

#### LLaVA-OneVision-1.5 prepared images and video

The `llava_onevision1_5` route supports INT4 AWQ GEMM and GPTQ v2 conversion of the 4B and 8B Instruct checkpoints. Conversion packs the language decoder projections and keeps the vision encoder, merger, embeddings, and language head in floating point. [OneVision decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/llava_onevision15.py)

For CPU or CUDA generation, pass expanded prompt IDs and `pixel_values` with `image_grid_thw` for images, or `pixel_values_videos` with `video_grid_thw` for video. Supply one flattened floating-point row per patch and one `[frames, height, width]` grid row per media item. Each spatially merged patch group needs one media placeholder in the prompt. For continuous decoding, pass the prepared media fields as `processor_inputs`. Media-conditioned KV pages stay private to their request, while text-only requests can reuse prefix pages. The same prepared inputs can be used for [sequential GPTQ calibration](GPTQ#calibrate-a-local-checkpoint).

Use `gptqmodel_torch.onevision15_processor.OneVision15Processor.from_checkpoint(path)` to prepare tensors from a rendered prompt and local checkpoint sidecars. Pass one `<|image_pad|>` or `<|video_pad|>` marker per media item, in prompt order. Pass images as RGB uint8 CHW tensors or Pillow images. Pass each decoded video as a uint8 `[frames, 3, height, width]` tensor with frames already selected. The processor uses the local `tokenizer.json` via Tokenicer and returns CPU tensors for inference or calibration. [Standalone OneVision processor](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/onevision15_processor.py)

#### DeepSeek-VL2 prepared image tiles

The `deepseek_vl_v2` route supports Tiny, Small, and full DeepSeek-VL2. Use `group_size=64` for INT4 AWQ GEMM or GPTQ v2 conversion of the published checkpoints. Tiny uses grouped-query attention, and Small and full use compressed MLA. Sequential GPTQ accepts unpadded text token IDs and [prepared image rows](GPTQ#calibrate-a-local-checkpoint). [DeepSeek-VL2 decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/deepseek_vl2.py)

For CPU or CUDA generation, supply `images` shaped `[batch, tiles, 3, height, width]`, integer `images_spatial_crop` shaped `[batch, max_images, 2]`, and a boolean `images_seq_mask` shaped like `input_ids`. Each active crop row holds `[width_tiles, height_tiles]`. Pad unused crop rows with `[0, 0]`. Put the global tile first for each image, followed by its local tiles in row-major order. For continuous decoding, pass those fields as `processor_inputs`. Media-conditioned KV pages stay private to their request, while text-only requests can reuse prefix pages.

#### Apertus 1.5 prepared images and audio

The `apertus1p5` route converts local dense or supported per-channel E4M3FN safetensors to INT4 AWQ GEMM or GPTQ v2. The image and audio tokenizers stay in FP32. Packed generation runs on CPU and CUDA. [Apertus media decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/apertus_media.py) · [Checkpoint conversion](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/checkpoint.py)

The standalone loader maps the released vision bottleneck weights under `model.vision_tokenizer.encoder.mid.attn_1` to `model.vision_tokenizer.encoder.mid.self_attn`. [Apertus checkpoint normalization](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/apertus_media.py)

Pass RGB images normalized to `[-1, 1]` as `pixel_values` with integer `image_sizes` in `[height, width]` order. For audio, pass floating-point 24 kHz mono samples as `input_features` with a right-padded binary `feature_attention_mask`. Expand the prompt to one placeholder per image code cell or started audio hop. Continuous dispatch accepts these fields as `processor_inputs` and keeps media-conditioned KV pages private to the request. The same input fields work for [sequential GPTQ](GPTQ#calibrate-a-local-checkpoint). [Prepared input tests](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_standalone_apertus_media.py)

#### Phi-4 multimodal prepared images and speech

The published Microsoft checkpoint uses `phi4mm`. The `phi4_multimodal` route accepts the native tensor layout. Weight-only INT4 AWQ GEMM and GPTQ v2 conversion pack the base text projections while keeping the media towers and speech and vision adapters in floating point. Use the integrated Phi-4 processor for raw media preparation. [Standalone Phi-4 decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/phi4_media.py) · [Integrated processor](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/phi4/processing_phi4.py)

The standalone loader accepts canonical and released vision and audio tensor names in either layout. For example, it resolves the vision pooling head's `head.self_attn` to `head.attention` and the speech encoder's `self_attn.q` or `self_attn.q_proj` to `self_attn.linear_q`. [Media checkpoint key mapping](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/phi4_media.py) · [Checkpoint compatibility test](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_standalone_phi4_media.py)

For images, pass `image_pixel_values`, `image_sizes`, and `image_attention_mask`. For speech, pass `audio_input_features`, `audio_embed_sizes`, and optionally `audio_attention_mask`. The decoder also accepts the processor names `input_image_embeds` and `input_audio_embeds`. Supply expanded prompt IDs with one placeholder per media feature. For continuous dispatch, pass the media fields as `processor_inputs`. Each media request retains its own KV pages and adapter selection. Text-only requests use the base decoder. [Prepared inputs and dispatch test](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_standalone_phi4_media.py)

#### GOT-OCR2 and DeepSeek-OCR2 prepared images

Convert either model with weight-only AWQ GEMM or GPTQ v2 and keep its vision tower in floating point. For GOT-OCR2 (`got_ocr2`), pass normalized `pixel_values` shaped `[images, 3, 1024, 1024]`. For the released model, expand each image to 256 occurrences of token ID `151859`. [GOT-OCR2 decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/got_ocr2.py)

For the released DeepSeek-OCR2 checkpoint use `group_size=64`. The loader accepts `deepseek_ocr2` and resolves the original `deepseek_vl_v2` checkpoint with architecture `DeepseekOCR2ForCausalLM` to the same decoder. Pass global `pixel_values` shaped `[images, 3, 1024, 1024]`. If using local crops, pass `pixel_values_local` shaped `[tiles, 3, 768, 768]` and `num_local_patches` with one tile count per image, including zeros. Reserve `144 * tile_count + 257` occurrences of token ID `128815` for each image. [DeepSeek-OCR2 decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/deepseek_ocr2.py)

For both routes, supply images in prompt order. For continuous decoding, submit the prepared inputs as `processor_inputs` with the expanded prompt tokens.

DeepSeek-OCR2 also accepts the Transformers SAM tensor names under `model.vision_tower.sam_encoder`. In each layer, `attn.qkv` resolves to `self_attn.fused_qkv`. The loader resolves `layer_norm1` and `layer_norm2` to `input_layernorm` and `post_attention_layernorm` in both the layers and the neck. [SAM key mapping](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/deepseek_ocr2.py)

#### HunyuanOCR and Unlimited-OCR prepared images

Use weight-only INT4 conversion with `checkpoint_format="gemm"` or `"gptq_v2"`. Conversion packs the language projections and retains the vision modules in floating point. Supply the tensors below to the decoder during prefill, or submit them as `processor_inputs` with the expanded prompt for continuous decoding. Continuous decoding keeps image-conditioned KV pages private to the request.

- **HunyuanOCR (`hunyuan_vl`).** Use `group_size=128` for the released 1.5 and 1.0 checkpoints. Pass flattened `pixel_values` of shape `[patches, 768]` and an integer `image_grid_thw` tensor with one `[1, height, width]` row per image in prompt order. Use even patch-grid heights and widths. For each image, reserve one contiguous span of `(height / 2) * (width / 2 + 1) + 2` occurrences of token `120120`. This includes row separators and two boundary tokens. [HunyuanOCR decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/hunyuan_vl.py)
- **Unlimited-OCR (`unlimited_ocr` or `unlimited-ocr`).** Use `group_size=64` for the Baidu checkpoint. Pass normalized global `pixel_values` shaped `[images, 3, 1024, 1024]`. If using local tiles, pass `pixel_values_local` shaped `[tiles, 3, 640, 640]` and provide `num_local_patches` and `patches_grid` in image order. Each grid is `[columns, rows]`. Reserve `273 + 10 * rows * (10 * columns + 1)` occurrences of token `128815` per image with local tiles, or 273 for a global view alone. Reference sliding-attention layers retain access to the full prompt and use a generated-token window of 128 positions by default. Continuous text decoding shares only complete prompt pages. [Unlimited-OCR decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/unlimited_ocr.py)

#### Qwen2.5-Omni Thinker from prepared media

The `qwen2_5_omni` route converts the 3B and 7B checkpoints to weight-only AWQ GEMM or GPTQ v2. The packed Thinker generates text on CPU and CUDA and the export retains the Talker tensors. Standalone conversion writes the released tensor names for the Thinker's text, audio, and vision towers, including `fc1` and `fc2` in the audio tower and the `attn` container in the vision tower. Speech synthesis uses the integrated model. [Thinker checkpoint export](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/qwen2_5_omni.py)

Pass prompt IDs with the checkpoint's media wrappers and expanded placeholders. Pair `pixel_values` with `image_grid_thw`, and `pixel_values_videos` with `video_grid_thw`. Optional `video_second_per_grid` defaults to one second per temporal patch. For audio, pass log-Mel `input_features` with `feature_attention_mask` or `audio_feature_lengths`. Use the processor's interleaved placeholders when audio and video share a segment. Pass these same fields as `processor_inputs` for continuous decoding. [Thinker decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/qwen2_5_omni.py)

#### Qwen3-Omni Thinker from prepared media

The `qwen3_omni_moe` route converts the Instruct, Thinking, and Captioner checkpoints to weight-only INT4 AWQ GEMM or GPTQ v2 and supports sequential GPTQ. It packs the Thinker language projections and retains the audio and vision encoders in floating point. The standalone Thinker generates text. Raw media preprocessing and speech generation use the integrated model. [Converter and decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/qwen3_omni.py) · [Calibration plan](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/calibration.py)

Use the same patches, grids, and log-Mel fields as [Qwen2.5-Omni](#qwen25-omni-thinker-from-prepared-media). Set `video_second_per_grid` to retain fractional video timing and use the release's nested vision and audio markers for synchronized audio. For a direct forward call with synchronized media, pass `use_audio_in_video=True`. For continuous dispatch, pass the prepared tensors in `processor_inputs`. The dispatcher recognizes the nested markers from the prompt, keeps media pages private, and can reuse text-only prefixes. [Prepared media and positions](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/qwen2_5_omni.py) · [Qwen3-Omni audio windows](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/qwen3_omni.py)

The standalone and native audio encoders follow the released windowing. Convolution restarts every `2 * n_window` input frames. The attention window uses `n_window_infer` in input frames and spans at least one convolution chunk. [Shared window calculation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/log_mel_encoder.py)

#### Legacy MiniCPM-V prepared media

The standalone `minicpmv` route supports the original MiniCPM-V and versions 2, 2.5, 2.6, 4.0, and 4.5. INT4 AWQ GEMM and GPTQ v2 conversion pack the language projections and retain the vision tower and resampler in floating point. GPTQ also accepts [prepared media for calibration](GPTQ#calibrate-a-local-checkpoint). [MiniCPM-V decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/minicpmv.py)

For the fused patch encoder used by legacy MiniCPM-V and MiniCPM-o, the standalone loader maps the released vision block names `norm1` and `norm2` to `input_layernorm` and `post_attention_layernorm`. The same name mapping applies to the Nemotron Omni RADIO blocks. Checkpoint export uses the released norm names and writes the fused attention projection as `attn.qkv`. [Vision block checkpoint mapping](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tile_encoder.py) · [Nemotron Omni mapping](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/nemotron_omni.py)

For MiniCPM-V 2.5, 2.6, 4.0, and 4.5, the standalone loader also accepts `mlp.up` and `mlp.down` in vision tower keys under `vpm.` and maps them to `mlp.fc1` and `mlp.fc2`. [MiniCPM-V checkpoint normalization](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/minicpmv.py)

Call `prepare_tiles()` with resized, normalized CHW tiles for one prompt. It returns nested `pixel_values` and, for versions 2.5 through 4.5, `tgt_sizes`. Supply `image_bound` with one list of half-open token intervals per prompt, in media order. Each interval marks the positions to replace with resampled image features. MiniCPM-V 4.5 also accepts `temporal_ids` for grouped video frames. Pass these fields in `processor_inputs` for continuous dispatch. Media requests keep their prompt pages private.

#### MiniCPM-V 4.6 prepared images and video

The `minicpmv4_6` route packs the Qwen3.5 language projections with weight-only AWQ GEMM or GPTQ v2. GPTQ v2 also accepts [prepared images and video for sequential calibration](GPTQ#calibrate-a-local-checkpoint). The vision tower, spatial mergers, and tied embeddings remain floating point.

Call `prepare_tiles()` on the loaded model with normalized CHW images or frames. For images, pass its `pixel_values` and `target_sizes` outputs. For video, pass the corresponding outputs as `pixel_values_videos` and `target_sizes_videos`. Expand the prompt placeholders for the selected `downsample_mode`. The default is `"16x"` unless the checkpoint specifies a mode. Use `"4x"` to skip the vision window merger. For continuous decoding, pass the same fields in `processor_inputs`. [MiniCPM-V decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/minicpmv46.py)

#### Hy4 prepared images and video

The `hy_v4_vl` route converts dense Hy4 safetensors to weight-only INT4 AWQ GEMM or GPTQ v2. It packs the language projections and keeps the vision tower and projector in floating point. Packed autoregressive generation runs on CPU or CUDA. [Hy4 decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/hy_v4_vl.py)

Pass flattened, row-major RGB patches in `pixel_values` with `image_grid_thw` or `pixel_values_videos` with `video_grid_thw`. Each frame needs `(height // merge) * (width // merge + 1)` placeholders, where height and width are patch counts and `merge` is the spatial merge size. Supply patches in prompt order. The decoder derives `mm_token_type_ids` from the placeholder IDs and validates the field when supplied. For continuous decoding, pass the prepared fields as `processor_inputs`. Media requests retain private rotary position offsets, and text-only requests can reuse radix pages.

#### ERNIE 4.5 VL MoE prepared images and video

The standalone loader maps `mlp.gate.weight` and `mlp.gate.weight_1` to `mlp.text_moe.router.weight` and `mlp.vision_moe.router.weight`, respectively. It keeps both router weights in FP32 and splits the score correction bias between the two routers. [ERNIE loader](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/ernie45_vl.py)

Both `ernie4_5_moe_vl` and `ernie4_5_vl_moe` support standalone weight-only INT4 AWQ GEMM and GPTQ v2 conversion. The vision tower and resampler stay floating point. Pass expanded prompt IDs and prepared `pixel_values` with `image_grid_thw` or `pixel_values_videos` with `video_grid_thw`. Supply the processor's `mm_token_type_ids` for rotary positions and `moe_mm_token_type_ids` for expert routing, including the media delimiters in the routing mask. For continuous decoding, pass the media fields and masks in `processor_inputs`. [ERNIE VL decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/ernie45_vl.py)

#### InternVL prepared image and video inputs

Use `internvl` for `InternVLForConditionalGeneration` checkpoints and `internvl_chat` for the original `InternVLChatModel` layout. Weight-only INT4 AWQ GEMM and GPTQ v2 pack language projections and keep the vision tower and projector dense. Both routes take prepared `pixel_values` shaped `[tiles, 3, height, width]`. Order image tiles and video frames to match the placeholder groups in `input_ids`. During continuous decoding, pass the media arguments in `processor_inputs` when submitting the request. The dispatcher processes the media during prefill. [Hugging Face layout](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#decode-from-internvl-image-tiles-and-video-frames) · [Original chat layout](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#decode-original-internvl-chat-checkpoints)

The original `internvl_chat` route also accepts checkpoints that place the decoder under `model.language_model` and the output head under top-level `lm_head`. The loader maps them to `language_model.model` and `language_model.lm_head` respectively. [InternVL Chat checkpoint mapping](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/internvl_chat.py)

Standalone InternVL Chat, LLaVA, and legacy Ovis inherit the checkpoint attention aliases declared by their text decoder. For example, a Llama text decoder accepts the published `self_attn.q_proj`, `self_attn.k_proj`, and `self_attn.v_proj` names and maps them to its canonical `q`, `k`, and `v` slots during checkpoint loading and conversion. [Checkpoint index normalization](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/checkpoint.py) · [InternVL Chat](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/internvl_chat.py) · [LLaVA](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/llava.py) · [Legacy Ovis](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/ovis_legacy.py)

- For the released InternVL3.5-HF 1B, 2B, and 4B checkpoints, each 448 × 448 tile corresponds to 256 occurrences of image token ID `151671`. The decoder reads `image_token_id` and `image_seq_length` from the checkpoint config. [InternVL decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/internvl.py)
- For original InternVL Chat checkpoints, use the checkpoint tokenizer's `<IMG_CONTEXT>` ID as `img_context_token_id` if the config omits it. You can supply projected `visual_features` in place of pixels or use `image_flags` to select tiles. The checkpoint's text decoder can be Llama, Phi-3, InternLM2, Qwen2, Qwen3, or Qwen3 MoE. Merge any vision or language LoRA weights into the base checkpoint first. [InternVL Chat decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/internvl_chat.py)

#### Intern-S1 and Intern-S1 Mini prepared images and video

The `interns1` route supports both the dense Qwen3 decoder in Intern-S1 Mini and the Qwen3 MoE decoder in Intern-S1. Weight-only INT4 AWQ GEMM and GPTQ v2 pack the language projections while retaining the vision tower, projector, routers, embeddings, and output head in floating point. Both checkpoints also support [sequential GPTQ](GPTQ#calibrate-a-local-checkpoint). [Standalone decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/internvl.py)

For the published checkpoints, pass normalized images and sampled video frames together as `pixel_values` shaped `[tiles, 3, 448, 448]`, in prompt order. Each tile uses 256 occurrences of token ID `152957`. For continuous decoding, pass `pixel_values` in the request's `processor_inputs`. Media-conditioned requests keep private KV pages, and text-only requests can share prefix pages. [Prepared input tests](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_standalone_interns1.py) · [Checkpoint coverage](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#intern-s1-mini-and-intern-s1)

#### More prepared image and video routes

Use `quantize_checkpoint()` with local safetensors and load the result with `load_checkpoint()`. These routes accept prepared prompt IDs and media tensors. For continuous decoding, pass each request's prepared fields via `processor_inputs`. Floating-point sources in the table support weight-only INT4 AWQ GEMM or GPTQ v2. See [sequential GPTQ](GPTQ#calibrate-a-local-checkpoint) for routes that also take calibration rows. [Converter](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/checkpoint.py)

| Checkpoint | Prepared inputs and conversion notes |
| --- | --- |
| Molmo3-4B and 8B (`molmo3`) | Pass `pixel_values`, `image_token_pooling`, `image_grids`, `image_position_ids`, `image_num_crops`, and `mm_token_type_ids` for prepared image or video crops. The standalone route generates tokens. The integrated route handles structured grounding with point or mask feedback. [Decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/molmo3.py) |
| MiniMax M3 BF16 (`minimax_m3_vl`) | Pass `pixel_values` and `image_grid_thw` for images or `pixel_values_videos` and `video_grid_thw` for video. Use one prompt placeholder per merged patch. The converter retains the vision tower and both projectors, including the FP32 temporal patch convolution. The MXFP8 and M3.1 Flash sources are outside this conversion route. [Decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/minimax_m3_vl.py) |
| ZDTaichu-5.0 (`zdtaichu5_0`) | Pass normalized tiles as `pixel_values` or `pixel_values_videos` with their corresponding grids. Provide `mm_token_type_ids` matching the prompt, with `0` for text, `1` for images, and `2` for video. Preserve the thumbnail and video separator layout produced by the integrated processor. [Decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/taichu.py) |
| Intern-S2 Preview 35B and 397B (`intern_s2_preview`) | Use paired patches and grids. Weight-only conversion accepts the BF16 and block-scaled FP8 releases. For video, preserve the publisher's per-temporal-patch timestamp and vision wrapper tokens. Conversion retains the time-series and MTP tensors. This runtime generates text from text or visual inputs. [Decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/qwen3_vl.py) · [Checkpoint layouts](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#intern-s2-preview-35b-and-397b) |
| Mage-VL (`mage_vl`) | Use flat `pixel_values`, `image_grid_thw`, and per-patch `patch_positions`. The native processor uses these fields for video frames too. The direct video form takes `pixel_values_videos`, `video_grid_thw`, and `patch_positions` with video placeholders. For checkpoint tensors under `model.visual`, the loader maps vision `mlp.up` and `mlp.down` to the CLIP runtime's `mlp.fc1` and `mlp.fc2`. [Decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/mage_vl.py) |
| Qwen-Drive 1.0 4B (`qwen_drive`) | Use the published VLM checkpoint with its nested `vlm_config` and `vlm.*` tensors. Use the Qwen3.5 media fields, including `mm_token_type_ids` and the corresponding patches and grids. Conversion retains the `vlm.*` checkpoint layout and the shared token embedding. The VLM generates text from prepared media. The separately published planner and perception modules have their own entry points. [Decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/qwen3_vl.py) · [Input and conversion tests](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_standalone_qwen_drive.py) |
| Agnes 3.0 Flash Preview (`agnes`) | Pass prepared patches and the matching `image_grid_thw` or `video_grid_thw` with `mm_token_type_ids`. Conversion accepts the BF16 release's indexed parallel FFN shard and preserves the dense vision tower and MTP weights. The standalone route uses the main decoder for generation. Calibrated GPTQ targets the delta attention output at `delta_attn.out`. [Decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/agnes.py) · [Calibration groups](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/calibration.py) |
| Kimi K2.5 (`kimi_k25`) | Pass `pixel_values` / `image_grid_thw` or `pixel_values_videos` / `video_grid_thw`. The publisher's mixed form uses `pixel_values` and `grid_thws` with a common placeholder for images and video. For the published packed INT4 checkpoint, use `group_size=32` and `checkpoint_format="gptq_v2"` without calibration data to preserve the expert values. [Decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/kimi_k25.py) · [INT4 repacker](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/kimi_k25_checkpoint.py) The standalone loader maps the released MoonViT block's `norm0` and `norm1` to `input_layernorm` and `post_attention_layernorm`, its attention output keys `attn.proj` and `wo` to `self_attn.proj`, and `mlp.fc0` and `mlp.fc1` to `mlp.up` and `mlp.down`. [Vision key mapping](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/kimi_k25.py) |

#### Kimi K3 text and prepared media

The bundled Kimi K3 port assigns visual features only to the image slots in each expanded prompt row, including right-padded batches. [Kimi K3 image merging](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/kimi_k3/modeling_kimi_k3.py)

`load_checkpoint()` reads the released compressed-tensors MXFP4 checkpoint and keeps its expert weights packed. `quantize_checkpoint()` also supports weight-only AWQ GEMM and GPTQ conversion, and [activation-calibrated GPTQ](GPTQ#calibrate-a-local-checkpoint).

Checkpoint inspection and loading validate the packed expert weights and their block-32 scales using the normalized projection names `gate`, `up`, and `down`. The released `w1`, `w3`, and `w2` keys map to those names, respectively. [Expert key mapping](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/kimi_linear.py) · [Packed expert validation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/kimi_k3_checkpoint.py)

For MoonViT-V2 image and video prompts, pass `pixel_values` shaped `[patches, channels, height, width]` and `grid_thws` with one time-height-width triple per item. Supply those same fields as `processor_inputs` for continuous dispatch. Media requests keep private pages. Text requests can reuse radix prefixes. [Kimi K3 decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/kimi_k3.py) · [Checkpoint support](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/kimi_k3_checkpoint.py)

#### GLM-5.3-Flash, Muse Glimmer, and SenseNova Loop

| Checkpoint | Standalone conversion and inference |
| --- | --- |
| GLM-5.3-Flash (`glm5_next`) | Convert the released block-FP8 checkpoint with weight-only AWQ GEMM or GPTQ v2 at group size 128. The decoder runs the target layers and preserves the optional next-token prediction weights. For prepared images or video, supply the patches and corresponding grids. If you supply `mm_token_type_ids`, use 1 for image tokens and 2 for video tokens. [GLM-5.3-Flash decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/glm5_next.py) |
| Muse Glimmer (`muse_glimmer`) | Convert to AWQ GEMM or GPTQ v2. Use flattened raster-order image or video patches with a `[frames, height, width]` grid per item and `frames * height * width / 4` matching placeholders. GPTQ accepts prepared rows for calibration. [Muse Glimmer decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/muse_glimmer.py) |
| SenseNova Loop (`sensenova_loop`) | Convert the BF16 final or Preview release to AWQ GEMM or GPTQ, or load the publisher's AWQ checkpoint. Supply the Qwen3.5 image or video patches, grids, and `mm_token_type_ids`. Prepared-media GPTQ measures both visits to shared projections and packs each physical projection once. [SenseNova Loop decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/sensenova_loop.py) |

GLM-5.3-Flash's standalone Kimi Delta Attention (KDA) layers use the canonical `self_attn.q`, `self_attn.k`, and `self_attn.v` paths for loading projection weights and running the forward pass. [Standalone KDA projections](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/glm5_next_attention.py)

The standalone Muse Glimmer loader accepts `model.vision_adapter.up` and `model.vision_adapter.down` from the bundled port by mapping them to the released `model.vision_adapter.fc1` and `model.vision_adapter.fc2` keys. [Standalone Muse Glimmer checkpoint mapping](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/muse_glimmer.py)

For SenseNova Loop AWQ checkpoints with `quantization_config.embedding`, `inspect_checkpoint()` recognizes both `token_embedding` and `embed_tokens` under `model` or `model.language_model`. It checks the shapes and dtypes of `qweight`, `qzeros`, and `scales` against the row-major embedding layout. [Checkpoint inspection](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/checkpoint_inspection.py)

These routes take prepared tensors as `processor_inputs` for continuous dispatch. Media requests hold private cache pages and text requests can reuse radix prefixes.

#### MiniCPM-o 2.6 and 4.5 prepared media and PCM

Convert the dense `minicpmo` checkpoints to AWQ GEMM or GPTQ for text generation with images, video frames, or audio. The published 2.6 GPTQ and int4 checkpoints use GPTQ v1 with group sizes 128 and `-1`, respectively. For vision input, pass `pixel_values`, `tgt_sizes`, and half-open `image_bound` spans. For audio, pass `audio_features`, per-prompt `audio_feature_lens`, and half-open `audio_bounds` spans. The corresponding prepared inputs work for GPTQ calibration and continuous dispatch.

Use `MiniCPMOWaveformProcessor.from_checkpoint(path)` from `gptqmodel_torch.minicpmo_audio` to turn mono 16 kHz PCM into `audio_features` and `audio_feature_lens`. Call `processor(waveforms, sampling_rate=16000)` and supply the prompt's `audio_bounds` alongside the result. Use the integrated MiniCPM-o route for speech output and live duplex streaming. [Standalone decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/minicpmo.py) · [Waveform processor](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/minicpmo_audio.py)

The MiniCPM-o audio encoder accepts the released Whisper-style `audio_config.num_mel_bins` and `audio_config.encoder_layers` fields as aliases for `mel_bins` and `layers_hidden`. When both names are present, the encoder uses `mel_bins` and `layers_hidden`. The defaults are 80 mel bins and 24 layers when neither spelling is present for the respective field. The waveform processor uses the same mel width and rejects a mismatched `audio_processor.feature_size`. [Audio config](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/minicpmo.py) · [Processor config](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/minicpmo_audio.py)

#### Ovis 1.x and Ovis2 prepared crops

Use `ovis` for publisher layouts from the original CLIP, Ovis1.5/1.6 SigLIP, and Ovis2 AIMv2 releases. Use `ovis2` for the community AIMv2 layout. Conversion packs the language projections and keeps the visual tower and vocabulary tables in floating point. Releases distributed as PyTorch archives need a local safetensors export before conversion. [Supported layouts](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md#ovis-1x-and-ovis-2-prepared-media) · [Decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/ovis_legacy.py)

Publisher prompts use one `pixel_values` crop tensor shaped `[crops, channels, height, width]` per prompt row. Use `-200` per crop for Ovis1.0 and Ovis1.5, or `-300` with the publisher's boundary and partition markers for Ovis1.6 and Ovis2. Supply video frame crops in prompt order. Community Ovis2 uses a flat crop tensor and the configured number of positive image-token slots per crop. [Media expansion](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/ovis_legacy.py)

For the publisher AIMv2 tower, the standalone loader maps released `mlp.fc1`, `mlp.fc3`, and `mlp.fc2` keys to runtime `mlp.gate`, `mlp.up`, and `mlp.down`, respectively. Checkpoint export uses the released keys. For CLIP and SigLIP, the loader accepts `up` and `down` as aliases for `fc1` and `fc2`. It also resolves `self_attn` to `attention` in the SigLIP pooling head and the community Ovis2 vision tower. [Ovis checkpoint normalization](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/ovis_legacy.py)

#### LocateAnything and OpenVLA-7B with prepared images

- **LocateAnything-3B (`locateanything`).** Use normalized patch tensors in `pixel_values` with one even `[height, width]` patch-grid row per image in `image_grid_hws`, or supply precomputed `visual_features`. Use one placeholder per projected feature. `generate_tokens()` accepts one unpadded prompt and supports the `slow`, `fast`, and `hybrid` modes. Continuous dispatch runs ordinary autoregressive requests. The caller prepares images and maps the output tokens back to image coordinates. [Grounding decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/locateanything.py)
- **OpenVLA-7B (`openvla`).** Supply the processor's six normalized channels as `pixel_values` with shape `[batch, 6, 224, 224]`. Use `predict_action_tokens()` for greedy IDs or `predict_action()` for decoded actions. Select the action normalization statistics with `unnorm_key`. For continuous dispatch, call `prepare_action_prompt()`, submit the resulting IDs and mask with the image in `processor_inputs` and `max_new_tokens=model.get_action_dim(unnorm_key)`, then call `decode_action_tokens()` on the output. [Action API](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/openvla.py)

Both use weight-only INT4 AWQ GEMM or GPTQ v2 conversion of the language projections. Their vision towers and projectors stay in floating point. [Converter](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/checkpoint.py)

#### Ovis2.5 and Ovis2.6 prepared images and video

Use `quantize_checkpoint()` for `ovis2_5`, `ovis2_6_moe`, and `ovis2_6_next` BF16 safetensors. The converter supports weight-only INT4 AWQ GEMM or GPTQ v2 and [sequential GPTQ](GPTQ#calibrate-a-local-checkpoint). It packs the language projections and keeps the vision tower, visual vocabulary, embeddings, and routers in floating point. [Checkpoint reader](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/checkpoint.py) · [Ovis decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/ovis_navit.py)

Pass flattened patches in spatial-merge order and one `[frames, height, width]` grid per image or video. The publisher layout takes `pixel_values` and `grid_thws`. Each grid needs `frames * height * width / hidden_stride**2` occurrences of token ID `-300` in the prompt, enclosed by `-301` and `-302` for an image or `-303` and `-304` for a video. The Ovis2.5 community layout uses its configured positive IDs and takes `pixel_values` with `image_grid_thw` for images and `pixel_values_videos` with `video_grid_thw` for video. Pass the same fields in `processor_inputs` for continuous decoding. [Media input validation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/ovis_navit.py) · [Ovis token IDs](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/visual_tokens.py)

The standalone loader accepts both `mlp.up`/`mlp.down` and `mlp.fc1`/`mlp.fc2` in Ovis2.5 and Ovis2.6 vision tower keys. It resolves both to the vision tower's `mlp.fc1` and `mlp.fc2` slots during loading and conversion. [Ovis checkpoint normalization](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/ovis_navit.py)

For `ovis2_6_moe` and `ovis2_6_next`, standalone conversion can preserve non-finite values in the unused 1152-element BF16 final vision norm. The exception accepts `post_layernorm` from the published archive and `final_layernorm` from the bundled model. Active vision weights still require finite values. [Checkpoint compatibility check](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/checkpoint.py) · [Ovis decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/ovis_navit.py)

#### Inkling and Inkling 2 prepared media

Original Inkling uses `inkling_text` for text checkpoints and `inkling_mm_model` for text with prepared images or audio. Convert dense safetensors to INT4 AWQ GEMM or GPTQ v2. For media prompts, pass floating-point `pixel_values` shaped `[tiles, time, height, width, channels]` and/or integer `audio_input_ids` shaped `[batch, frames, mel_bins]`. An optional `audio_input_ids_mask` shaped `[batch, frames]` selects the active frames. The prompt needs one image placeholder per folded patch and one audio placeholder per active frame. [Original Inkling media decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/inkling_media.py)

Inkling 2 Mini (`inkling2_loop`) and Small (`inkling2`) convert published NVFP4 and MXFP8 expert payloads or dense exports using the published tensor names. Use `inkling2_loop_text` and `inkling2_text` for dense text-only exports. Conversion uses weight-only INT4 AWQ GEMM or GPTQ v2. For image prompts, supply expanded token IDs, floating-point channels-last patch blocks as `pixel_values`, and integer `image_grid_thw` with one `[1, height_in_blocks, width_in_blocks]` row per image. [Inkling 2 conversion](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/inkling2_checkpoint.py) · [Inkling 2 media decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/inkling2_media.py)

For continuous decoding with either family, pass the prepared media in the request's `processor_inputs`. The dispatcher keeps media-conditioned KV private and can reuse complete prefix pages for text requests. [Original Inkling dispatch](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_standalone_inkling.py) · [Inkling 2 dispatch](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_standalone_inkling2.py)

Inkling 2 resolves published attention names such as `attn.wo_ud` and `attn.gate_attn` to `self_attn.out.linear` and `self_attn.out.gate`. For the Q, K, V, and MLP message gates, it also resolves both `down_weight` and `down_proj.weight` to `down.weight`. [Inkling 2 checkpoint aliases](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/inkling2_checkpoint_names.py)

#### Aria text and images

Use `model_type="aria_text"` for a text-only causal checkpoint or `model_type="aria"` for image-conditioned generation. Weight-only INT4 AWQ GEMM and GPTQ v2 pack the language projections while the vision tower and learned-query projector stay in floating point.

For `aria`, pass normalized `pixel_values` shaped `[images, channels, height, width]` and, if available, a boolean `pixel_mask` shaped `[images, height, width]`. Supply expanded image-token placeholders in prompt order. With the released projector, a 490 × 490 tile needs 128 placeholders and a 980 × 980 tile needs 256. Pass the same media tensors through the request's `processor_inputs` for continuous dispatch. [Image encoder and projector](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/aria.py) · [Image dispatch tests](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_standalone_aria.py)

#### LFM3-VL image and video

LFM3-VL-2B uses `model_type="lfm3_vl"`. Weight-only INT4 conversion packs the language projections and keeps the vision tower and multimodal projector in floating point. With the processor's expanded prompt IDs, pass flattened `pixel_values` and `image_grid_thw` for images, `pixel_values_videos` and `video_grid_thw` for video, or both pairs for mixed prompts. For continuous decoding, submit the prepared media tensors in each request's `processor_inputs`. The media tower runs during prefill, and subsequent decode steps use that request's KV pages and convolution state. [Standalone media decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/lfm3_vl.py) · [Media generation test](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_standalone_lfm3_vl.py)

#### LFM3-Omni text and speech

LFM3-Omni-2B uses `model_type="lfm3_omni"`. For standalone weight-only INT4 conversion with `quantize_checkpoint()`, use `checkpoint_format="gemm"` (AWQ GEMM, the default) or `"gptq_v2"`. Conversion packs the language projections and keeps the media encoders, projectors, speech depth decoder, and codebooks in floating point. It preserves the bundled `audio_tokenizer/config.json` and `audio_tokenizer/model.safetensors` when present. [Standalone decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/lfm3_omni.py) · [Conversion tests](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_standalone_lfm3_omni.py)

Submit expanded prompt IDs with the [LFM3-VL image and video fields](#lfm3-vl-image-and-video) in `processor_inputs`. For audio, call `Lfm3OmniWaveformProcessor.from_checkpoint(path)` and pass mono 16 kHz PCM with `sampling_rate=16000` to obtain `input_features` and `feature_attention_mask`. Each group of up to eight valid spectrogram frames needs one audio input placeholder. To include previous speech output in the prompt, pass `audio_out_codes` with one row per speech output placeholder and one column per codebook. [Waveform processor](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/lfm3_waveform.py) · [Media inputs](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/lfm3_omni.py)

Call `model.continuous_dispatch()` on the standalone model. Its `submit()` takes `generation_mode="text"` by default, with `"audio"`, `"interleaved"`, and `"auto"` available for speech. Auto mode uses the prompt's final marker to select the continuation mode. `step()` returns integer token IDs for text and `OmniAudioFrame` values for speech. Each speech frame carries `codes` in checkpoint order and an `is_eos` flag. Speech uses greedy scoring and a deterministic codebook reveal order by default. Set `audio_seed` for a request-local randomized reveal order or use a positive `audio_temperature` to sample codes. [Continuous speech dispatch](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/lfm3_omni_dispatch.py)

To synthesize PCM, load `LiquidCodec.from_checkpoint(path, device=device)` from a checkpoint with the bundled audio tokenizer. Collect the nonterminal frames into an integer tensor of shape `[batch, codebooks, frames]` and pass it to `codec.decode()`. The released codec returns float32 PCM at 24 kHz. For streaming output, create a separate `codec.new_stream()` for each request and pass it as `stream`, with `finalize=False` until the last chunk. [Liquid Codec](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/liquid_codec.py)

#### Fuyu, FastVLM, LFM2-VL, and Mistral Small 3.1

The bundled LFM2-VL processor accepts `do_resize=False` for images that are already sized. It keeps each image as a single tile. Height and width must both be positive multiples of `encoder_patch_size * downsample_factor` (32 with the default processor settings). [LFM2-VL image processor](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/lfm2_vl/image_processing_lfm2_vl.py) · [Token layout](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/lfm2_vl/processing_lfm2_vl.py)

For `fuyu`, pass flattened patches as `pixel_values` or `image_patches` with one placeholder token per patch. For `llava_qwen2` (`LlavaQwen2ForCausalLM`), pass the processor’s `images` and `image_sizes` with the token IDs. This route supports FastVLM and CLIP-based towers. Install the standalone wheel with the `fastvlm` extra (`gptqmodel-torch[fastvlm]`) for the FastViTHD tower, which requires `timm>=1.0.22`. [Fuyu decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/fuyu.py) · [LLaVA-Qwen2 decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/fastvlm/model.py) · [Wheel metadata](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/scripts/standalone-wheel.toml)

For `lfm2_vl`, pass the SigLIP2 processor’s `pixel_values`, `spatial_shapes`, and `pixel_attention_mask` with the prompt IDs. Pass the media fields per request for continuous decoding, including when a request contains multiple images. [LFM2-VL decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/lfm2_vl.py)

For `mistral3` (`Mistral3ForConditionalGeneration`), use the dense Mistral Small 3.1 layout with a Pixtral image tower and one selected vision feature layer. Pass the processor’s `pixel_values` and `image_sizes` with the expanded token IDs. Continuous dispatch accepts different images per request, including multiple rectangular images. [Mistral 3 decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/mistral3.py)

The `Emu3` and `emu3_text_model` routes generate from discrete token IDs. Prepare image token IDs and decode generated image IDs with the matching image codec. [Emu3 decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/llama_variants.py)

#### Prepare LLaVA prompts locally

If you already have expanded token IDs, `ClipImagePreprocessor.from_checkpoint(directory)` reads the CLIP settings from `processor_config.json` or `preprocessor_config.json`. It converts uint8 RGB PyTorch tensors in CHW or NCHW order to batched `pixel_values`. Install Pillow to supply a Pillow image.

To assemble the prompt and pixels together, use `LlavaPromptProcessor`. Pass one raw image per placeholder in the order they appear. Use your checkpoint's role markers and generation prefix. Here `rgb_image` is an RGB image tensor.

```python
import torch
from gptqmodel_torch import load_checkpoint
from gptqmodel_torch.llava_prompt import LlavaPromptProcessor

directory = "./llava-int4"
model = load_checkpoint(directory, device="cpu")
prepare = LlavaPromptProcessor.from_checkpoint(directory)
inputs = prepare("USER: <image>\nDescribe the image. ASSISTANT:", images=rgb_image)
with torch.inference_mode():
    logits = model(**inputs).logits
```

The prompt helper reads local `processor_config.json`, `tokenizer_config.json`, and `tokenizer.json`. It supports serialized `TokenizersBackend` and `PreTrainedTokenizerFast` assets and the byte-fallback `LlamaTokenizer` layout shipped with LLaVA 1.5. It accepts one rendered prompt string. Set `add_special_tokens=False` if the rendered prompt already includes those tokens. [CLIP preprocessing](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/clip_image.py) · [LLaVA prompt processor](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/llava_prompt.py)

## 🔬 Go deeper: loader contracts and runtime details

The sections below preserve the full dispatch, source-trust, placement, adapter, and compatibility reference. Start here only when adapting the practical path above.

## Concepts

| Concept | Meaning |
|---|---|
| Source model | A non-quantized model, or a supported native float-format model being used as the input to a new quantization run. Loaded through the model definition's `from_pretrained()`. |
| Saved quantized model | A checkpoint recognized from quantization metadata or a quantization configuration file. Loaded through `from_quantized()`. |
| Method | Quantization algorithm/family recorded in configuration, such as `gptq`, `awq`, or `vptq`. |
| Format | Saved tensor layout, such as `gptq`, `gptq_v2`, `gptq_p`, `gemm`, or `gguf`. It is not interchangeable with a backend name. |
| Backend | Native kernel selector or external execution engine; `BACKEND.AUTO` asks the selector to choose a compatible implementation. |
| Profile | A source-loading/GGUF loading policy, not a universal speed switch for every saved checkpoint. |
| Wrapper | A model-definition subclass of `BaseQModel`, containing the native model or external runtime, tokenizer, quantization configuration, and generation dispatch. |

## `GPTQModel.load`

The signature in `gptqmodel/models/auto.py` is:

```python
@classmethod
def load(
        cls,
        model_id_or_path: Optional[str],
        quantize_config: Optional[QuantizeConfig | Dict] = None,
        placement=None,
        device: Optional[Union[str, torch.device]] = None,
        backend: Backend = BACKEND.AUTO,
        profile: Union[str, int, PROFILE] = PROFILE.AUTO,
        trust_remote_code: bool = False,
        allow_remote_adapter: bool = False,
        adapter_revision: Optional[str] = None,
        adapter_sha256: Optional[str] = None,
        fuse: bool = False,
        p2p: Optional[Union[P2PConfig, Dict]] = None,
        kernel: Optional[Union[KernelConfig, Dict]] = None,
        module_tree: Optional[Union[str, List[Any], tuple]] = None,
        runtime: Optional[RuntimeConfig] = None,
        state_quant: Optional["LeapQuantConfig"] = None,
        tokenizer: Optional[PreTrainedTokenizerBase] = None,
        *,
        engram: Optional[EngramConfig] = None,
        kv: Optional[TurboQuantConfig | SealKVConfig] = None,
        **kwargs,
):
    ...
```

### Parameters

| Parameter | Default | Behavior |
|---|---|---|
| `model_id_or_path` | Required; annotated `Optional[str]` | Local model directory, Hub repository ID, or supported GGUF artifact path. Strings are stripped. The annotation does not make `None` a usable model identifier. |
| `quantize_config` | `None` | `QuantizeConfig` or a dictionary converted with `QuantizeConfig(**quantize_config)`. Used for source-model loading/re-quantization; raises `ValueError` on the normal already-quantized path. |
| `placement` | `None` | A `Placement`, module-path dictionary, or root target string. See [device placement](#device-placement). |
| `device` | `None` | Requested device, forwarded to either loading path. Lists/tuples of one or more concrete accelerator ordinals constrain source quantization and default quantized layer-wise placement; singleton/duplicate sequences stay constrained, and integer ordinals use the active accelerator namespace. On the quantized path, a bare integer such as `device=1` maps the whole model to that accelerator; an ordinal without an active accelerator raises. Concrete/abstract mixed sequences raise `ValueError`. Automatic quantization compute filtering requires `quantize_config.device` and `compute_device_filter` to be unset. See [specific GPU selection](Memory-Offload-and-Multi-GPU#selecting-specific-gpus-at-load-time). |
| `backend` | `BACKEND.AUTO` | String, `BACKEND` member, or concrete `BackendConfig` such as `MarlinConfig(fp32=False)`. Typed configurations select and tune a fixed backend. Explicit incompatible kernels/formats still fail validation. See [typed backend configurations](Inference-Backends#typed-backend-configurations). |
| `profile` | `PROFILE.AUTO` | Normalized through `normalize_profile()`, passed to source loading. It is not passed to the normal `from_quantized()` dispatch. |
| `trust_remote_code` | `False` | Request to execute checkpoint Python where allowed. Package-owned ports take precedence. See the [loader selection and permission rules](HuggingFace-Integration#model-ports-and-checkpoint-python). |
| `allow_remote_adapter` | `False` | Explicit opt-in for a caller-selected remote adapter on a quantized model. Requires an adapter path, pinned commit, and weights digest; it is not a global permission for checkpoint metadata to fetch adapters. |
| `adapter_revision` | `None` | Immutable 40-hex-character Hub commit for an explicitly selected remote adapter. Branches and tags are not accepted as pins. |
| `adapter_sha256` | `None` | 64-hex-character SHA-256 digest of the remote `adapter_model.safetensors`. |
| `fuse` | `False` | Explicit boolean opt-in for post-quantization projection fusion. A quantized wrapper applies it during initialization; a source wrapper records it for quantization finalization. Requires a qualified model definition; does not change backend selection. See [Projection Fusion](Projection-Fusion). |
| `p2p` | `None` | `P2PConfig` or equivalent dictionary for multi-GPU peer-copy policy. With a target config it overrides `quantize_config.p2p`; otherwise that field supplies the policy. Quantized loads install the policy before peer setup. Also accepted by `from_pretrained()` and `from_quantized()`. See [P2P configuration](Memory-Offload-and-Multi-GPU#gpu-peer-access-p2p). |
| `kernel` | `None` | Legacy `KernelConfig` or dictionary; accepted with enum/string selectors. Cannot combine with typed `backend=` or `runtime=`. Runtime-only. |
| `runtime` | `None` | `RuntimeConfig` instance for shared quantizer, worker and host controls; overrides the quantization config's runtime when resolving without a legacy policy. Not a dictionary and not checkpoint metadata. |
| `module_tree` | `None` | Explicit module-tree override; see [Module plans](Module-Plan-Guide). |
| `state_quant` | `None` | `LeapQuantConfig` enables runtime recurrent-state compression on [supported native ports](LeapQuant#supported-models-and-generation-limits). The policy is local to the loaded model and its new generation caches. |
| `engram` | `None` | An `EngramConfig` packs the [tagged per-layer n-gram embedding tables](Multimodal-and-MoE-Models#compress-qwen4-moe-engram-tables) when loading a supported released Qwen4 MoE checkpoint. |
| `kv` | `None` | A `TurboQuantConfig` or `SealKVConfig` enables KV-cache compression on supported decoders. Incompatible with `state_quant`. The legacy `kv_quant=` spelling emits a deprecation warning. [Torch generation](TurboQuant#attention-and-generation-support) · [MLX generation](TurboQuant#apple-silicon-mlx-generation) |
| `tokenizer` | `None` | Optional tokenizer object for the standard source or quantized loader. See [Tokenizer ownership](#tokenizer-ownership). |
| `**kwargs` | Empty | Passed to the selected loader after the public dispatcher's normalization. Examples include `dtype`, `adapter` on the quantized path, or engine initialization kwargs for an external backend. Not every kwarg is valid for every path. Use the explicit loader methods for a separate `tokenizer_trust_remote_code` override; `load()` already supplies that keyword internally. |

The initial config probe calls `load_model_config()` with the model identifier, resolved model trust, and config-selection options such as `subfolder`, `revision`, `cache_dir`, `local_files_only`, and `token`. The helper prefers the bundled config loader. Check the [config selection rules](HuggingFace-Integration#model-ports-and-checkpoint-python) if the checkpoint has no matching port. For a private or gated Hub repository, pass `token=...` to `GPTQModel.load()` so the config probe and weight download can both authenticate. See the [loader dispatch](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/auto.py) and [config-selection options](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/hf.py).

Native quantized loads reject unrecognized keyword arguments with `TypeError` and suggest a close match when available. They accept loader options such as `attn_implementation` and `offload_dir`, as well as options supported by the active snapshot downloader. On the Hugging Face Hub path, those include `token`, `max_workers`, `local_dir`, and `endpoint`. vLLM and SGLang pass engine-specific options to their runtime. See the [accepted-key logic](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/loader.py).

For bundled ports that use the shared attention registry, `attn_implementation` selects among `eager`, `sdpa`, `paged|eager`, `paged|sdpa`, `flex_attention`, and `flash_attention_2`, `flash_attention_3`, or `flash_attention_4`, subject to model and device support. The shared model constructor defaults to SDPA when supported and eager otherwise. It preserves explicit choices on nested models. On ports without SDPA support, requesting `"sdpa"` or `"paged|sdpa"` raises `ValueError` at construction or when switching backends with `set_attn_implementation()`. Use `attn_implementation="eager"` on these ports. Unknown names, repeated `paged|` prefixes and requests for Flash or Flex Attention on models that lack support raise `ValueError`. With `paged|eager` or `paged|sdpa`, the runtime builds masks using the underlying backend so padding is respected. [Backend validation and mask tests](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_runtime_model_base_attention.py) Registrations made only through Transformers' `AttentionInterface` are unavailable to these ports. [Attention dispatch](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/runtime/attention.py) · [Dispatch tests](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_attention_registry.py)

The shared `sdpa` implementation still computes the forward when `output_attentions=True`. It warns once and returns no attention weights. Use `attn_implementation="eager"` when you need the weights.

On a bundled port model, `set_attn_implementation("eager")` switches the loaded model and its nested port models to eager attention. With a GPT-QModel wrapper, call `model.model.set_attn_implementation("eager")`. `get_attn_implementation()` reports the top-level choice under `""` and the choices for registered sub-configs. [Port model API](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/runtime/model_base.py)

## Explicit loader entry points

### `GPTQModel.from_pretrained`

```python
@classmethod
def from_pretrained(
        cls,
        model_id_or_path: str,
        quantize_config: QuantizeConfig,
        backend: Backend = BACKEND.AUTO,
        profile: Union[str, int, PROFILE] = PROFILE.AUTO,
        trust_remote_code: bool = False,
        p2p: Optional[Union[P2PConfig, Dict]] = None,
        kernel: Optional[Union[KernelConfig, Dict]] = None,
        module_tree: Optional[Union[str, List[Any], tuple]] = None,
        runtime: Optional[RuntimeConfig] = None,
        **model_init_kwargs,
) -> BaseQModel:
    ...
```

This public method normalizes GGUF arguments and the dtype alias, calls `load_model_config()`, resolves the model definition through `check_and_get_model_definition()`, and delegates to its loader. It can redirect to `from_quantized()` when metadata already identifies supported quantization.

That redirect preserves the caller's backend, adapter, placement, dtype/fusion kwargs, supplied tokenizer, tokenizer trust, and P2P policy. A target `quantize_config` cannot apply to an already quantized source and is not forwarded. A non-AUTO `profile` raises `ValueError` on this redirect rather than being silently ignored. Prefer `load()` or an explicit `from_quantized()` call for saved quantized checkpoints.

The public signature requires the `quantize_config` argument; pass `None` explicitly for dense loading without quantization preparation. The model-definition implementation in `loader.py` additionally exposes `dtype="auto"`, `placement=None`, and `device=None` through its implementation signature. Its configuration/model-specific logic controls actual source-model construction. Dynamic per-module quantization produces a warning about HF Transformers support; vLLM/SGLang support discussed by that warning is still conditional on engine, model, format, and fused-module compatibility.

For a dense load, an explicit `placement` takes precedence. Otherwise a concrete `device` places the whole model, a device sequence splits the decoder across that pool, and an omitted `device` uses `accel:auto`.

### `GPTQModel.from_quantized`

```python
@classmethod
def from_quantized(
        cls,
        model_id_or_path: Optional[str],
        placement=None,
        device: Optional[Union[str, int]] = None,
        backend: Backend = BACKEND.AUTO,
        adapter: Optional[Adapter | Dict] = None,
        trust_remote_code: bool = False,
        allow_remote_adapter: bool = False,
        adapter_revision: Optional[str] = None,
        adapter_sha256: Optional[str] = None,
        p2p: Optional[Union[P2PConfig, Dict]] = None,
        kernel: Optional[Union[KernelConfig, Dict]] = None,
        module_tree: Optional[Union[str, List[Any], tuple]] = None,
        runtime: Optional[RuntimeConfig] = None,
        **kwargs,
) -> BaseQModel:
    ...
```

Notice the public `device` annotation differs from `load()` and there is no explicit `profile` argument. The model-definition implementation also has `dtype: [str | torch.dtype] = "auto"`. These are the source signatures, not an assertion that all annotation combinations are supported by every runtime.

The public method:

1. Normalizes GGUF paths and `torch_dtype`/`dtype` kwargs.
2. Separates tokenizer custom-code trust from model custom-code trust.
3. Normalizes an adapter object/dictionary.
4. Finds the appropriate registered model definition.
5. Normalizes the backend and calls the model definition's `from_quantized()`.

The implementation in `ModelLoader` then resolves a local checkpoint directory, loads the saved `QuantizeConfig`, resolves manifest or explicit adapters, validates backend/format compatibility, loads the tokenizer, and constructs the model/runtime. Native paths instantiate quantized modules, load their tensors, perform format-specific conversion/post-initialization, and put the model in evaluation mode. External runtime paths create a runtime wrapper and attach generation dispatch instead of pretending that the engine is a Transformers module.

When you load a quantized checkpoint by Hub ID or directory, `model.config.name_or_path` records that identifier, including for the vLLM and SGLang adapters. The native quantized model also sets its underlying model's `name_or_path`. Use the wrapper's `model_local_path` for the resolved checkpoint directory.

For definitions that require a processor, loading first attempts to construct it. A bare tokenizer returned by the processor loader counts as an `OSError`. If loading raises `OSError` or `ValueError` and the resolved quantized checkpoint directory has no processor metadata, GPT-QModel logs a warning and proceeds with `model.processor=None` for text inference. The metadata check uses the selected `subfolder` and recognizes `processor_config.json`, `preprocessor_config.json`, `video_preprocessor_config.json`, and `audio_preprocessor_config.json`. If any of these files is present, processor errors propagate. Source-model loading also propagates processor errors. [Processor loading](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/base.py)

The native quantized loader rejects unsafe PyTorch `.bin` checkpoint loading. Use the supported safetensors checkpoint layout or a supported native GGUF path; renaming a `.bin` file does not make it safetensors. External engines retain their own checkpoint-reader constraints.

For packed GPTQ safetensors, the loader searches the canonical `model` basename before the legacy AutoGPTQ `gptq_model-{bits}bit-{group_size}g` basename. For each basename, it checks the sharded index before the single file. A legacy-only export still loads, but an older legacy file cannot take precedence over a fresh canonical save. See [writer cleanup](Packing-Formats-and-Compatibility#writer-behavior-and-container-files).

Before reading native quantized tensors, GPT-QModel checks that the checkpoint contains the required tensors for each selected kernel. A missing tensor raises `ValueError` with its key instead of leaving an uninitialized layer. See [required checkpoint tensors](Packing-Formats-and-Compatibility#required-quantized-checkpoint-tensors).

During post-initialization, the loader checks each kernel's required payload for meta tensors. Resident layers initialize directly, including formats such as NF12, QQQ, VPTQ, and BitsAndBytes that have no GPTQ-style `qweight` buffer. For supported offloaded layers, the GPT-QModel offload hook materializes the payload for `post_init()` and releases it afterward. See [kernel payload detection and offload](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/kernel-dispatch-cpu.md#the-post-init-payload-probe).

### Device placement

Use `device=` for a whole-model target or a device pool. Use `placement=` to assign specific modules, request accelerator-memory balancing, or supply a weight budget.

| Input | What to expect |
|---|---|
| `device="accel:1"` | The second visible accelerator. You can also pass a concrete PyTorch device such as `"cuda:1"` or `"cpu"`. |
| `device=("accel:0", "accel:1")` | Layer-wise loading across those devices. |
| `placement={"": "accel:0", "model.layers.[16:]": "accel:1"}` | Place the root on accelerator 0 and decoder blocks from index 16 onward on accelerator 1. Use paths from your model definition. |
| `placement="accel:auto"` | Balance over visible accelerators using free memory. Insufficient accelerator capacity raises. With no accelerator, use CPU. |
| `placement=Placement.budget({"accel:0": "20GiB", "cpu": "64GiB"})` | Assign whole units against the listed weight budgets. The CPU tier offloads weights and executes those modules on the accelerator. Import `Placement` from `gptqmodel.weight_loader`. |
| `placement={"": "accel:0", "model.layers.[24:]": "disk>accel:0"}`, `offload_dir="/path/to/offload"` | Store the selected blocks on disk and materialize their weights on accelerator 0 for execution. Use `cpu>accel:0` to keep the backing weights in host memory. |
| `placement="cpu>accel:0"` | Apply CPU offload to the whole model and run on accelerator 0. For decoder models whose root owns no tensors directly, the offload chain returns the last unit's weights to CPU after each forward. |
| `placement={"": "disk>accel:0"}`, `offload_dir="/path/to/offload"` | Apply disk offload to the whole model and run on accelerator 0. |
| Neither argument | Dense loading uses `accel:auto`. Native quantized loading builds its backend-aware layer-wise assignment. |

`GPTQModel.load()`, `from_pretrained()`, and `from_quantized()` ignore `None` values for the old `device_map`, `max_memory`, `offload_folder`, `offload_state_dict`, and `offload_buffers` keywords. This lets integrations pass defaults such as `device_map=None`. Any non-`None` value raises `TypeError`. Use `placement=` for module and budget rules and `offload_dir=` for disk targets. See [placement and offload behavior](Memory-Offload-and-Multi-GPU#multi-gpu-inference-is-a-different-operation).

Each non-root rule checked by the weight loader must match a module, parameter, or buffer on the model. An unmatched rule raises `PlacementError` before the loader applies weights. Partial loads can still declare rules for just the modules being loaded. [Placement validation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/weight_loader/placement.py)

On an already loaded model with resident weights, `model.to(device)` moves the model to one device and retargets its execution hooks. Models with `cpu>` or `disk>` execution hooks raise `RuntimeError` before moving any weights. Reload with a placement that names the new execution device. [Device moves](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/base.py)

For quantized checkpoints, placement resolves declared weight ties before loading tensors. If rules split a tied input embedding and output head across two resident accelerators, the two modules follow the embedding's target. [Placement rules for tied weights](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/weight-loader.md#placement)

When the native quantized loader builds a layer-wise assignment, it resolves dotted module names declared by the model definition as well as module objects. A base module follows its nearest assigned decoder-layer ancestor when one exists. The loader looks for the output head at the path declared by the model definition, then tries `get_output_embeddings()` and common head names. A tied head follows the input embedding and shares its memory budget. An untied head uses the available device budgets or goes to the last GPU when no budget is set. [Layer-wise assignment](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/loader.py)

When lazy source loading checks a declared weight tie and the checkpoint stores both tensors, it compares their values on CPU in windows targeting 2 MiB per tensor, with a minimum of one row. The first mismatch ends the comparison and preserves separately stored weights such as a distinct language-model head. [Source loader](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/weight_loader/source.py) · [Tied-weight comparison](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/tied_weights.py)

When a checkpoint stores both the input embedding and `lm_head.weight`, `WeightLoader.load()` and `load_into_existing()` compare the two before restoring a declared tie. Equal copies share storage again. If the values differ, each keeps its own weights even with `tie_word_embeddings=True`. The loader compares materialized tensors in chunks and falls back to checkpoint slices for disk-offloaded or cross-device pairs. If the checkpoint stores only one member of the pair, both use that weight. [Weight loader](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/weight_loader/loader.py)

For direct CPU loads, GPT-QModel checks whether the materialized embedding and output head share storage. A separately stored head can remain untied even if the incoming config declares a tie. The loader and writer resolve the tie using the output head’s actual module path, including models whose definition names a head other than `lm_head`. Quantized saves write the resolved `tie_word_embeddings` when available and set it to `false` for a packed output head. [Tie resolution](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/tied_weights.py) · [Checkpoint writer](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/writer.py)

When loading into an existing model, `load_into_existing()` accepts a checkpoint that stores any one member of a tied parameter group. It restores the tie and excludes the aliases from `report.missing`, so `strict=True` accepts a single stored copy. If the entire group is absent, its unskipped names still count as missing. [Weight loader](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/weight_loader/loader.py)

Memory budgets reserve groups of tied parameters together and count each shared weight once. The native quantized loader also accounts for auxiliary parameters and buffers in the final budget. With mixed resident placement, non-persistent buffers such as rotary tables follow the root rule unless their subtree or tensor has its own placement or already stays resident on CPU. [Budget planner](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/weight_loader/planner.py) · [Quantized placement](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/loader.py) · [Mixed dispatch](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/model.py)

Explicit native backends must support the requested execution targets and offload mode. For host-offloaded weights, AUTO can skip kernels whose initialization needs accelerator-resident tensors. A one-device resident model can omit alignment hooks, so place input tensors on its execution device for direct forwards. See [CPU and offload dispatch](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/kernel-dispatch-cpu.md).

For source loading with a quantization configuration, `QuantizeConfig.device` selects the quantization compute device. Passing either loader `device` or `placement` alongside a configured `QuantizeConfig.device` raises `AttributeError`. Source weights are prepared on CPU or as a checkpoint-backed shell and moved for quantization.

### Backend and profile selection

The public backend enum is `gptqmodel.utils.backend.BACKEND`, re-exported by `gptqmodel`. Representative canonical values used by these loading paths are:

| Member | Value | Role |
|---|---|---|
| `AUTO` | `auto` | Compatible native backend selection. |
| `GPTQ_TORCH` | `gptq_torch` | Torch GPTQ implementation. |
| `GPTQ_TRITON` | `gptq_triton` | Triton GPTQ implementation. |
| `MARLIN` | `marlin` | Shared Marlin backend; method/format select GPTQ or AWQ. |
| `MACHETE` | `machete` | Shared Hopper backend; method/format select GPTQ or AWQ. |
| `SWORDFISH` | `swordfish` | Shared Blackwell backend; method/format select GPTQ or AWQ. |
| `ALLSPARK` | `allspark` | Explicit W8A16 GPTQ/AWQ backend for supported CUDA or RDNA4 devices. |
| `GPTQ_BITBLAS` | `gptq_bitblas` | BitBLAS GPTQ implementation. |
| `AWQ_TORCH` | `awq_torch` | Torch AWQ implementation. |
| `FP8_TORCH` | `fp8_torch` | Torch runtime for existing FP8 checkpoints (load-only); distinct from `MLX`. |
| `GGUF_TORCH` | `gguf_torch` | Torch GGUF implementation. |
| `GGUF_TRITON` | `gguf_triton` | Triton GGUF implementation. |
| `VPTQ_TORCH` | `vptq_torch` | Torch VPTQ implementation. |
| `EXL3_TORCH` | `exl3_torch` | Torch EXL3 implementation. |
| `VLLM` | `vllm` | External vLLM runtime. |
| `SGLANG` | `sglang` | External SGLang runtime. |
| `MLX` | `mlx` | Checkpoint conversion into an MLX runtime, not Torch MPS execution. |

This is not the complete kernel/alias matrix; use [Kernel Backends Reference](Kernel-Backends-Reference) for that reference. Hardware capability, bit width, group size, symmetry, activation ordering, dtype, and checkpoint layout affect compatibility. `AUTO` does not mean “Marlin on every machine.”

Model loading can impose narrower rules than a kernel class's declared formats. In particular, serialized Marlin/BitBLAS checkpoints select the matching method-specific backend on the local Torch path, with MLX handled separately. See [format-specific loader branches](Inference-Backends#format-specific-loader-branches) before substituting a backend solely from the class tables.

All `PROFILE` enum values are:

```python
class PROFILE(str, Enum):
    AUTO = "auto"
    FAST = "fast"
    LOW_MEMORY = "low_memory"
```

For native GGUF Q1_0 source loading, `_resolve_native_gguf_profile()` resolves `AUTO` to `FAST`; `_should_use_dense_native_gguf_path()` retains the dense HF import path for Q1_0 with `FAST`. Do not generalize that exception into a persistent dense-weight cache for quantized inference kernels. See [GGUF](GGUF).

## Post-quantization projection fusion

Fusion is disabled by default. Use `GPTQModel.load(..., fuse=True)` or call
`plan = model.fuse()` on a quantized wrapper. Inspect `plan.print()` or
`plan.to_dict()` for eligibility and skip reasons; `model.fuse(False)` restores
separate execution and returns `None`. The explicit public loaders also forward
`fuse` through their keyword arguments to model-definition loaders.

This requires a definition-owned `FusableConfig` and compatible effective
quantization settings, native packed layout, and parent forward. Support for
ordinary inference does not imply fusion support. AUTO's selected native
backend is preserved. See [Projection Fusion](Projection-Fusion) for qualified
models, overrides, runtime fallback, storage, and backend-specific limits.

## How quantized-checkpoint detection works

`GPTQModel.load()` performs these operations before dispatch:

1. When a quantization configuration is supplied, initiates best-effort quantization-related prewarming.
2. Normalizes a GGUF artifact into a model root and internal filename, and strips a string identifier.
3. Resolves model-code trust and normalizes configuration, backend, and profile inputs.
4. Reads the selected model config with `load_model_config()` for model directories and Hub IDs. A normalized absolute local path that is not a directory skips this initial probe.
5. Allows native float-format checkpoints to be treated as source models for re-quantization when that path is requested.
6. Checks supported `config.quantization_config` metadata, then searches for standalone quantization configuration files locally or in the remote repository.
7. Calls `from_quantized()` for a recognized checkpoint; otherwise calls `from_pretrained()`.

### `_is_supported_quantization_config`

This helper requires `config.quantization_config` to be a dictionary. It recognizes case-insensitive strings in `quant_format`, or in `method` with fallback to `quant_method`:

| Recognized method string | `METHOD` member |
|---|---|
| `gptq` | `METHOD.GPTQ` |
| `gguf` | `METHOD.GGUF` |
| `fp8` | `METHOD.FP8` |
| `bitsandbytes` | `METHOD.BITSANDBYTES` |
| `awq` | `METHOD.AWQ` |
| `paro` | `METHOD.PARO` |
| `qqq` | `METHOD.QQQ` |
| `vptq` | `METHOD.VPTQ` |
| `exl3` | `METHOD.EXL3` |
| `tt-blockfloat` | `METHOD.TT_BLOCKFLOAT` |

The helper first checks `_unsupported_quantization_metadata()`. Unsupported activation-quantization or `kv_cache_scheme` metadata raises `ValueError` naming the actual feature rather than being silently treated as a dense model; a KV-cache scheme is not reported as activation quantization. Empty schemes and explicitly declared `num_bits >= 16` are not precision reductions and do not trigger this guard. A nonempty scheme without a usable width is rejected conservatively. This guard is not a claim that every format from every producer with a recognized method label is loadable; ModelOpt runtime validation also checks for pre-quantized activation/K/V side scales. Use a compatible weight-only variant or a serving runtime that implements the declared cache scheme.

After a successful `GPTQModel.load(...)`, the loader logs model storage, available device memory, and KV-cache estimates where the config is recognized. Use `model.budget()` for a snapshot and a context/batch plan, or `model.kv_cache_estimate()` for the cache estimate alone. A `dtype` override applies to the estimate. See [KV-cache memory estimates](Memory-Offload-and-Multi-GPU#estimate-generation-kv-cache-memory).

### Standalone configuration discovery

Native block-float checkpoints use a dedicated `from_quantized()` route when local `config.json` declares `quantization_config.quant_method="tt-blockfloat"`. The loader rebuilds packed linears, embeddings, and the tied head from the safetensors index on CPU and uses the checkpoint's declared dtype unless explicitly overridden. Omit `device` and `placement`, or pass `device="cpu"`. Move `model.model` afterward to select eligible CUDA or ROCm emulation. See [Tenstorrent storage and loading](Tenstorrent#storage-and-portable-loading).

There are two related but different mechanisms:

| Stage | Files/metadata examined |
|---|---|
| Public `load()` detection | Supported `quantization_config` in the selected model config, or discovery of `quantize_config.json` / `quant_config.json` in the selected checkpoint. |
| Quantized loader's configuration reader | `QuantizeConfig.from_pretrained()` checks `quantize_config.json`, then `quant_config.json`, then `config.json`; for the last file it reads its `quantization_config` member. |

`quantize_config.json` is the canonical filename (`QUANT_CONFIG_FILENAME`). Do not confuse it with `quant_config.json`, which is supported for compatibility, or invent a `quantization_config.json` requirement. If none of the three files exists, `QuantizeConfig.from_pretrained()` raises `ValueError` naming the checkpoint directory. If a file exists but its metadata is missing or malformed, parsing or validation can still fail.

For sidecar-only legacy checkpoints, `GPTQModel.load()` looks inside the requested `subfolder`; a sidecar at the root does not mark a nested dense checkpoint as quantized. On the Hub the probe also honors `revision`. With `HF_HUB_OFFLINE=1`, it checks the selected files in the local Hub cache instead of listing the remote repository. See the [loader](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/auto.py).

## Nested checkpoints and source trust

`subfolder="nested/checkpoint"` selects one repo-relative checkpoint directory. Model-definition detection, configuration, quantization metadata, weights, tokenizer, and checkpoint-relative adapter manifests resolve against the same subfolder and requested `revision`. The wrapper also uses the nested directory as its `model_local_path`, so processor and auxiliary-file lookups use the selected checkpoint rather than the repository root. The vLLM and SGLang runtime paths receive that directory too. This applies to downloaded Hub snapshots and local directories. Absolute paths, drive prefixes, backslashes, traversal segments, and existing symlink escapes are rejected.

For a direct local `LocalModelLoader.from_pretrained(..., subfolder=...)` call, automatic legacy-to-native key mapping uses the selected checkpoint's tensor keys. A caller-supplied `key_mapping` takes precedence. [Local loader](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/local.py)

GPT-QModel reads the selected `config.json` directly from a standard local directory or Hugging Face Hub checkpoint when choosing the model definition and resolving checkpoint-code trust. For Hub IDs, this read honors `revision`, `subfolder`, `token`, `cache_dir`, and `local_files_only`. When `config.json` declares `configuration_files`, GPT-QModel selects the listed `config.<version>.json` using a fixed `5.26.0` cutoff regardless of the installed Transformers version, falling back to `config.json` when no listed version applies, and reads it from the same local directory or subfolder. For Hub IDs, the versioned file is downloaded from the same snapshot revision as `config.json`, and a missing file raises `OSError` instead of mixing revisions. [Metadata reader](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/checkpoint_metadata.py) · [Config selection](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/hf.py)

Package-owned ports construct their typed config from the selected metadata, including when the config loader receives a local JSON file directly. For a selected GGUF file, GPT-QModel translates the architecture metadata directly. If the metadata omits `model_type`, check that GPT-QModel can identify a supported port from the remaining metadata. Installing Transformers does not provide a config fallback. [Typed config loader](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/configuration.py) · [Loading a GGUF file](GGUF#load-a-gguf-file)

Typed model configs and the standalone loader normalize model dimensions to `layers_hidden`, `attention_heads`, `key_value_heads`, and `vocab` where the architecture uses those dimensions. Existing checkpoint fields such as `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, and `vocab_size` are still accepted. For example, GPT-2 still reads `n_layer` and `n_head`. If a config specifies both spellings of the same dimension, the values must agree. Saved configs use the model family's checkpoint field names. [Typed model fields](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/configuration.py) · [Standalone model dimensions](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/dimensions.py)

Native typed configuration loading applies published geometry overrides before constructing the decoder schedule. For example, Qwen3 Next accepts either `num_hidden_layers` or `layers_hidden` at `Qwen3NextConfig.from_pretrained()`. When a native task loader selects a composite model's text-only config, it copies that config and any inherited quantization settings so the selected model owns its configuration. [Typed config loading](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/configuration.py) · [Native task selection](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/auto/__init__.py)

Native token-classification task heads accept `num_items_in_batch` as a keyword argument and pass it to the loss function when `labels` are set. This lets gradient accumulation normalize the loss over the full batch item count. [Native token-classification head](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/runtime/layers.py)

With `huggingface_hub` 2.x, a filtered Hub snapshot can load by repo ID while offline or with `local_files_only=True`. If the Hub reports an incomplete snapshot, GPT-QModel accepts the cached directory when the selected checkpoint contains `config.json`. A filtered download can omit files such as the README and duplicate source weights. Cache the selected model's required weight, tokenizer, and processor files. If the cached checkpoint lacks its config, the Hub's incomplete-snapshot error is surfaced. See the [snapshot resolver](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/loader.py).

Package-owned ports take precedence over `auto_map` during model loading and reconstruction. Checkpoint Python requires explicit permission for supported fallback paths. Remote adapters use [separate controls](#loading-adapters-safely).

When `save()` rebuilds an export shell for a loaded quantized model, it rereads the config from the selected local checkpoint directory, including the nested directory if you passed `subfolder`. GGUF shell reads retain the selected filename. A missing or malformed selected config stops the save. Repair that config and retry. [Checkpoint config selection](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/checkpoint-config-selection.md)

When a package definition owns a text model's config, the writer omits the source `auto_map` and checkpoint `.py` files from new exports. Definition-owned models that declare multimodal or processor requirements can retain the source metadata and files for external consumers. [Export policy](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/writer.py)

Integrations using the writer mixin directly can supply the selected checkpoint as `model_local_path` when the wrapper's recorded checkpoint repository path is absent. See the [writer](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/writer.py).

Loader dtype aliases normalize `"bfloat16"` and `"torch.bfloat16"` to the same Torch dtype; invalid dtype names fail explicitly. Saved-model reconstruction and resaving use the checkpoint/model dtype, including quantized bias slots, rather than routing BF16/FP32 state through FP16 placeholders. This prevents range loss before weights or biases are copied. Explicit dtype conversion remains the caller's choice, subject to the selected kernel's supported dtypes.

Quantized loading preserves persistent floating quantization buffers when a model-dtype cast would lose values, including QQQ group/channel scales, EXL3 sign vectors, and Paro/MACaQ side state. Buffers declared activation-side by a module's `MODEL_DTYPE_BUFFERS` follow the requested model dtype; lossless widening may remain widened. Re-save shells restore stored buffer and dense floating `Parameter` dtypes exactly, including mixed-dtype norms, embeddings and unquantized heads/projections, while preserving tied parameter identity. Ordinary inference loads still cast dense parameters to the requested dtype. Repacking a CPU-transformed int4pack module uses its canonical checkpoint snapshot rather than its runtime layout; modified, non-exportable runtime state raises instead of producing an incompatible checkpoint. See [checkpoint buffer preservation](Packing-Formats-and-Compatibility#writer-behavior-and-container-files).

Packed integers and other non-floating checkpoint tensors must match the destination dtype. For example, an INT16 `qweight` cannot populate an INT32 packed slot. A mismatch raises `ValueError` naming the checkpoint tensor, shard, destination slot, and both dtypes. Floating-point tensors can still follow the model's dtype conversion policy. [Checkpoint dtype validation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/weight_loader/loader.py)

For AWQ `GEMV`, `GEMV_FAST`, and `LLM_AWQ`, AUTO resolves an inferred dtype to FP16 before source-model materialization/calibration or quantized loading. An explicit unsupported dtype such as BF16 raises early instead of being silently changed or failing during layer-0 finalization. Pass `dtype=torch.float16`, or use a GEMM-format checkpoint/config and a backend supporting BF16. Explicit backends are checked against their declared dtype support; this does not add hardware or format coverage. See [AWQ layout selection](AWQ#choose-a-saved-layout).

The in-memory `dequantize_model(model, dtype=None)` helpers in `qlinear/torch.py`, `torch_fused.py`, and `torch_aten_kernel.py` now resolve dense weight/bias dtype independently of packed scale storage. An explicit `dtype` wins; otherwise non-quantized parameters and persistent buffers supply the compute dtype, preferring FP16/BF16 over incidental FP32 state. Only a model with no such floating state falls back to the quantized layer's bias, then scales, then FP16. This keeps BF16 models BF16 even when GPTQ scales are stored in FP16. Each helper requires its matching quantized-linear class, replaces those layers with `nn.Linear` modules on each source layer's packed-weight device, and does not cast surrounding modules; an explicit override must still match the caller's execution plan. The helpers also accept an `nn.Module` without a `config`, such as an `nn.Sequential` containing compatible quantized layers. This is separate from checkpoint-based `gptqmodel.utils.model_dequant.dequantize_model()` conversion; the former `GPTQModel.export()` API has been removed. See the [dtype resolver](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/nn_modules/qlinear/__init__.py) and [Torch helper](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/nn_modules/qlinear/torch.py).

## Checkpoint artifact checks

GPT-QModel automatically checks artifacts from the selected local checkpoint directory or downloaded Hub snapshot. It stops loading when a check fails, including when an unused named chat template is rejected. These checks run with both values of `trust_remote_code` and remain active when `GPTQ_BYPASS_SAFETY_CHECKS` is set.

| Artifact | What GPT-QModel checks |
| --- | --- |
| Selected `.gguf` file | Tensor bounds, overlap, alignment padding and end of file, plus default and named chat templates in GGUF metadata. Inspection precedes config loading on both packed and dense import paths. See [loading a GGUF file](GGUF#load-a-gguf-file). |
| Chat templates | Tokenicer parses `chat_template.jinja`, named templates under `additional_chat_templates/`, and templates in checkpoint JSON metadata for static inspection. GPT-QModel also inspects templates attached to loaded tokenizers and processors. Static inspection supports Jinja block assignments such as `{% set preamble %}…{% endset %}` and checks the block contents without rendering the template. Invalid or unsupported syntax and templates that fail screening raise `UnsafeModelArtifactError`. |
| Safetensors weights | Checks root files and indexed shards, including nested shards, for safe paths, valid headers and data bounds before weight dispatch. Safetensors indexes must reference safetensors files. Resharding also checks each input shard before copying its data. |
| Legacy PyTorch weights | GPT-QModel rejects checkpoints whose only weight source is pickle. Convert the checkpoint to safetensors before loading it. |

For a rejected artifact, compare the reported file with the original publisher's trusted revision. See [troubleshooting a rejection](Troubleshooting-and-FAQ#trust_remote_code-and-hugging-face-loading) and the [artifact security reference](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/model-artifact-security.md).

## GGUF identifier normalization

`normalize_model_id_or_path_for_hf_gguf()` in `gptqmodel/utils/hf.py` is shared by the public entry points. It is distinct from quantization-method detection.

| Input situation | Result |
|---|---|
| Explicit existing local `.gguf` file | Resolves to its parent model root plus an internal artifact filename. |
| Directory/Hub repository with one unambiguous GGUF artifact | Can infer the artifact and carry the internal filename to HF configuration/model loading. |
| Multiple GGUF choices | Does not select an arbitrary quantization. Use an explicit local artifact path or a repository layout that identifies one artifact. |
| Repository also containing dense model weight artifacts | Single-GGUF inference is suppressed rather than silently replacing the dense checkpoint. |
| Public non-`None` `gguf_file=...` kwarg | Rejected with `TypeError`; provide the artifact/model identifier through the supported input path instead. |

GPT-QModel uses its bundled dense loader for the [supported GGUF architectures](GGUF#load-a-gguf-file). The config reader also recognizes `gemma4`, `t5`, `umt5` and `t5encoder`, but the dense quantizer raises `NotImplementedError` for these architectures. An unknown or missing `general.architecture` stops config discovery with `ValueError`. See [GGUF load controls](GGUF#runtime-controls-and-edge-cases) for native packed detection and internal conversion.

## RoPE configuration compatibility

HF configuration normalization preserves existing `rope_parameters` dictionaries keyed by layer/rope type rather than appending flat legacy `rope_type` or `rope_theta` scalars beside them. Type labels follow Transformers' resolution order: `_rope_type_labels` first, then `layer_types`. This covers hybrid layouts such as Dots3's sliding/full attention dictionaries and DeepSeek V4's `main`/`compress` dictionaries; a no-RoPE entry can remain `None`. Flat or missing legacy parameters still receive the applicable compatibility defaults. Do not flatten a valid per-type dictionary as a loading workaround. The implementation is `gptqmodel/utils/hf.py::_normalize_rope_parameters_config_compat()`.

The bundled Gemma 3 loader also accepts `null` entries for attention types that omit RoPE, as in Ergo and Dory. Its default RoPE initializer derives a missing `head_dim` from `hidden_size // num_attention_heads`. [Gemma 3 rotary embedding](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/gemma3/modeling_gemma3.py)

YaRN reads `truncate` from the selected layer type’s RoPE parameters. It defaults to `True`, rounding the lower correction bound down and the upper bound up. When merging source metadata on save, GPT-QModel skips legacy `rope_scaling` wherever the saved config already has a `rope_parameters` dictionary. [YaRN](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/rope_parameters.py) · [Config export](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/writer.py)

The Cohere 2 MoE port (`cohere2_moe`) accepts released configs with `rope_scaling` and converts those settings to `rope_parameters` during config parsing. [Cohere 2 MoE config](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/cohere2_moe/configuration_cohere2_moe.py)

In bundled ports using the shared dynamic RoPE updater, growing the context updates the frequency cache and attention scale for the active layer type. After a longer request, a sequence at or below the original context limit restores the original frequencies. [Dynamic RoPE implementation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/rope_parameters.py)

## Loading adapters safely

Runtime adapters are normalized by `normalize_adapter()` in `gptqmodel/adapter/adapter.py`. The registered serialized adapter name is `lora`; an existing `Adapter` instance is also accepted. Serialized A/B fields, if supplied, must be actual tensors, not arbitrary serialized executable objects.

File-backed adapter attachment honors PEFT `target_modules` and `exclude_modules` and checks that both A/B tensors exist. Partial adapters skip uncovered modules; eligible targeted dense linears also receive the correction. Unsupported embedding LoRA, DoRA, bias-training, `modules_to_save`, layer-replication, QALoRA/aLoRA, target-parameter, and CORDA features raise rather than silently changing the adapter's math. See [EoRA runtime loading](EoRA#runtime-loading) for exact matching and compatibility limits.

```python
from gptqmodel import GPTQModel

model = GPTQModel.from_quantized(
    "/path/to/quantized-checkpoint",
    adapter={"name": "lora", "rank": None, "path": "/path/to/local-adapter"},
    device="cuda:0",
)
```

`rank=None` is populated from the loaded LoRA configuration's `r`. Every other supplied rank, **including `0`**, must equal that `r`. Rank patterns can subsequently override the rank for individual modules. The loader reads `adapter_config.json` and `adapter_model.safetensors`, matches per-module LoRA A/B weights, and caches adapter config and tensors by source and pin while consuming their weights.

Dense attachments lock the adapter dtype to the module's weight dtype when loaded. Quantized linears lock it on the first eager forward. Choose `dtype` when loading. If you need a different dtype after the lock, reload the model with the adapter at the desired dtype. See [EoRA runtime loading](EoRA#runtime-loading).

### Source permissions

| Adapter source | Policy |
|---|---|
| Explicit local directory | Accepted without remote permissions. Do not pass remote pin options for a local adapter. |
| Adapter path in checkpoint configuration | Must resolve to an existing relative directory inside the checkpoint. Absolute paths, traversal, and directory symlinks are rejected; file symlinks have a narrow same-checkpoint HF cache-blob exception. |
| Explicit Hub adapter | Disabled by default; requires `allow_remote_adapter=True`, immutable revision, and safetensors SHA-256. |
| Explicit HTTPS URL | Only supported Hugging Face blob URLs are parsed; the URL revision must match the caller's immutable revision. Arbitrary HTTP/file URLs are not a supported adapter source. |
| Missing explicit remote path | Supplying remote permissions/pins without an explicit remote adapter is an error. |

An explicit remote adapter can be supplied through `load(..., adapter=...)` or directly through `from_quantized()`:

```python
model = GPTQModel.from_quantized(
    "/path/to/quantized-checkpoint",
    adapter={"name": "lora", "rank": None, "path": "owner/adapter-repo"},
    allow_remote_adapter=True,
    adapter_revision=immutable_commit,  # 40 hexadecimal characters
    adapter_sha256=weights_sha256,     # 64 hexadecimal characters
)
```

The variables must contain verified values for that adapter. Both pins are required; checksum mismatch fails loading. A checkpoint manifest cannot grant itself remote access. Remote-adapter options on a non-quantized `load()` branch raise `ValueError`. Model `trust_remote_code=True` does not replace any of these adapter checks.

See [EoRA](EoRA) for generating quantization-error recovery adapters and [Inference Backends](Inference-Backends) for kernel-specific adapter support.

## Concurrent loading and state validation

For native safetensors reloads, DataShoal validates and indexes shards and reads the required tensor ranges. GPT-QModel's `WeightLoader` resolves placement and dtype. CPU tensors at their stored dtype can share a mapped window. The reader uses separate, bounded file mappings for accelerator copies to avoid a driver slowdown observed when copying multiple tensors from a single mapping on NVIDIA GB10 with CUDA 13.4. [WeightLoader reference](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/weight-loader.md) · [Targeted checkpoint reader](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/weight_loader/reader.py)

Integrated and standalone indexed reads start with a **4 GiB materialization budget per tensor**, including for single-file checkpoints. With default limits, the index gives a larger tensor an individual allowance equal to its stored byte size and reads it separately from the shared shard batch. Explicit `limits=` take precedence. Direct calls to `gptqmodel.weight_loader.safe_open` use a fixed 4 GiB budget. [Indexed reader](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/datashoal_limits.py) · [Direct reader](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/weight_loader/reader.py) · [Checkpoint-backed source materialization](Memory-Offload-and-Multi-GPU#checkpoint-backed-source-materialization)

Standalone AWQ GEMM and GPTQ reloads batch tensor references across shards. A checkpoint such as packed Laguna XS 2.1 can exceed the reader's tensor-count budget in aggregate as long as each shard fits the budget. [Standalone reader](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/datashoal_limits.py)

Eligible legacy-layout safetensors load directly from their original shards. With a resolved `Placement` and no disk targets, the loader maps checkpoint keys to runtime names and places tensors without writing renamed copies of the shards. Disk targets use the temporary key-conversion path when remapping is required. Packed FP8 buffers are restored from the original checkpoint. [Checkpoint key conversion](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/model.py)

The loader stores temporary remapped copies outside the checkpoint by default. It uses a writable offload directory if available, then `gptqmodel-loader/` under Python's temporary directory, then the temporary directory itself if needed. Use a separate `offload_dir` to keep large copies on a scratch volume. An interrupted load can leave scratch files behind. Checkpoint validation still skips loose remap scratch files left by older versions unless the checkpoint index references them.

When no definition-specific converter takes precedence, GPT-QModel’s [bundled mapping for Transformers checkpoint keys](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/runtime/conversion_mapping.py) leaves keys that already match a runtime parameter or buffer unchanged. It can apply multiple declared renames to an old key to reach a runtime name. For example, a DeepSeek-V4 checkpoint's runtime `model.norm.weight` stays intact, while its legacy attention norm can map through both the attention and norm renames. See [checkpoint key layout](Packing-Formats-and-Compatibility).

The integrated and standalone loaders resolve legacy container names against the loaded model’s module tree. They can map `attention`, `attn`, `self_att`, and `self_attention` to `self_attn`, and `ff`, `ffn`, `feed_forward`, `feedforward`, and `mlp_block` to `mlp`. Decoder cross-attention has its own path. `encoder_attn` and `cross_attention` can map to `cross_attn`, and `encoder_attn_layer_norm` can map to `cross_attn_layer_norm`. A nested family-specific wrapper retains its name, as in GPT-Neo’s `attn.attention` becoming `self_attn.attention`. Use the paths shown by `model.module_plan()` when configuring per-module `dynamic` rules. [Container aliases](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/checkpoint_keys.py) · [Module plans](Model-Definitions-and-Module-Tree)

During standalone ZAYA1 conversion, a checkpoint key such as `self_attn.qkv_proj.q_proj.weight` maps to `self_attn.fused_qkv.q.weight`. The expert loader splits a fused `mlp.experts.down_proj` bank into per-expert `mlp.experts.{expert_index}.down.weight` tensors. [Attention key mapping](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/attention_keys.py) · [Expert bank mapping](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/mixtral.py)

For lazy source-model loading, the weight loader also materializes per-expert `gate`, `up`, and `down` projections from released `experts.gate_up_proj` and `experts.down_proj` banks. Checkpoint key resolution recognizes feed-forward aliases on shared-expert banks with direct parameters and in dense MLPs with a fused gate/up sibling. Nested attention output gates resolve between `self_attn.o_proj.gate_proj` in the checkpoint and `self_attn.out.gate` in the runtime. [Expert tensor translation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/weight_loader/translate.py) · [Feed-forward aliases](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/checkpoint_keys.py) · [Attention aliases](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/attention_keys.py)

For Granite MoE, Shared, SWA and Hybrid, lazy loading resolves the packed `mlp.experts.down` parameter from `block_sparse_moe.experts.down_proj`. When a checkpoint alias combines with a conversion rule, the loader tracks which rules it has already applied. For example, expanding `language_model` to `language_model.model` once avoids looking for a second `.model` segment. [Granite loading examples](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_native_granite_shared_experts.py) · [Lazy key translation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/weight_loader/translate.py)

For standalone checkpoints, key normalization also tries released projection names when the runtime uses them. It preserves keys that already use the runtime spelling and can resolve projections stored as direct parameters on a shared-expert bank. For example, a CLIP tower that still registers `fc1` and `fc2` can load weights named `up` and `down`. To translate keys in an in-memory state dict, use `runtime_checkpoint_key_map(model, names)` from `gptqmodel_torch.checkpoint`. It returns a mapping from input names to runtime names without reading tensor data. [Standalone key normalization](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/checkpoint.py)

Standalone conversion of released Qwen2-VL checkpoints resolves `model.embed_tokens.weight` to `model.language_model.token_embedding.weight`. The standalone key mapper also recognizes `gate_proj`, `up_proj`, and `down_proj` under a vision `merger` and resolves them to `gate`, `up`, and `down`. [Qwen2-VL checkpoint aliases](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/qwen2_vl.py) · [Projection key mapping](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/checkpoint_keys.py)

For models with the canonical MoE router path, the integrated and standalone loaders can resolve a published checkpoint key such as `model.layers.0.mlp.gate.weight` to `model.layers.0.mlp.router.weight` when that path exists in the runtime shell. They can also rename only the router container and keep the released projection name when it matches the runtime, for example `mlp.gate.router_mlp.fc1.weight` to `mlp.router.router_mlp.fc1.weight`. A dense `mlp.gate_proj.weight` can still resolve to `mlp.gate.weight` on a layer with a gate projection. [Integrated loader](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/loader.py) · [Standalone reader](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/checkpoint.py)

When inspecting standalone MoE layers, use `mlp.router` for Ergo, Zaya, LFM2-MoE and ERNIE 4.5 MoE, and `moe.router` for Raon1 Mini. ERNIE 4.5 stores its routing correction bias at `mlp.router.moe_statics.e_score_correction_bias` in the runtime tree. [Ergo](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/ergo.py) · [Zaya](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/zaya.py) · [ERNIE 4.5](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/ernie45.py) · [Raon1 Mini](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/raon1_mini_ops.py)

MiniCPM MoE also exposes `mlp.router`. When loading a released MiniCPM checkpoint, `GPTQModel.load()` maps `model.layers.0.mlp.gate.weight` to `model.layers.0.mlp.router.weight`. [MiniCPM layers](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/minicpm_layers.py) · [Checkpoint loading test](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_minicpm_local_port.py)

The bundled DeepSeek V4 loader accepts released keys with or without the `model.` prefix. For example, both `embed.weight` and `model.embed.weight` load into `model.token_embedding.weight`. Shared expert projections `w1`, `w2` and `w3` map to `gate`, `down` and `up`, respectively. Exact runtime names take precedence. [Conversion rules](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/runtime/conversion_mapping.py) · [DeepSeek V4 round trip](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_deepseek_v4_local_port.py)

The standalone DeepSeek V4 (`deepseek_v4`) loader maps the released `layers.{i}.ffn.gate.weight` key to `model.layers.{i}.mlp.router.weight`. For Tencent Hy3, `mlp.shared_mlp.router.gate.weight` resolves to the shared expert's `mlp.shared_experts.gate.weight`. If an AXK1 routed layer is missing its router correction bias, the loader supplies zeros for `mlp.router.e_score_correction_bias`. [DeepSeek V4 mapping](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/deepseek_v4.py) · [Hy3 mapping](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/hy_v3.py) · [AXK1 mapping](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/axk1.py)

The checkpoint translator checks both runtime names and released aliases when matching conversion rules. This preserves the transpose or slice required by the matching rule. [Checkpoint translation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/weight_loader/translate.py)

When a dense checkpoint is incomplete, bundled ports can initialize individual missing tensors while preserving loaded tensors in the same module. Nested pretrained models use their own initializers even inside ordinary module containers.

- LFM3-Omni uses `audio_encoder_config.text_config.initializer_range` to initialize a missing `model.audio_encoder.lfm.layers.0.conv.in_proj.weight` and preserves the projection bias supplied by the checkpoint. [Audio encoder loading test](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_lfm3_omni_local_port.py)

- Qwen3 MoE preserves the loaded expert projection (`gate_up_proj` or `down`) when initializing the other. [Expert loading tests](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_partial_moe_expert_loads.py)
- MiniMax derives missing attention decay buffers from the checkpoint's `slope_rate` when present. [MiniMax initialization](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/minimax/modeling_minimax.py)
- GPT-2 and GPTBigCode apply scaled initialization to missing residual projections. If `transformer.h.0.attn.c_proj.weight` is absent, the loader initializes `self_attn.out.weight` in the first block and keeps the supplied attention bias and MLP output projection (`mlp.down`). [GPT-2](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/gpt2/modeling_gpt2.py) · [GPTBigCode](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/gpt_bigcode/modeling_gpt_bigcode.py)
- Falcon Mamba preserves the mixer's `D` and `dt_proj.weight` when it reconstructs a missing `A_log`. If `D` itself is missing, the mixer initializes it to ones. [Falcon Mamba](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/falcon_mamba/modeling_falcon_mamba.py)

The generic initializer skips rotary frequency setup unless the rotary embedding exposes `rope_type`, `inv_freq`, and `original_inv_freq`. This lets ports with custom rotary embeddings load without accessing missing attributes. [Runtime initialization](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/runtime/model_base.py)

When loading split experts, the bundled loader resolves checkpoint prefixes before stacking each complete bank in numeric expert order. For example, Nemotron-H checkpoints can mix `backbone.layers.*` and `model.layers.*` keys without shifting the correspondence between an expert’s `up` and `down` rows. Incomplete banks appear in `missing_keys` with `output_loading_info=True`. [Expert loading](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/runtime/checkpoint_io.py) · [Nemotron-H examples](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_nemotron_h_local_port.py)

Standalone Nemotron-H and Nemotron Omni use `mixer.router` for the MoE router. The standalone checkpoint loader also resolves published feed-forward projection names such as `mixer.up_proj` and `mixer.down_proj` to the runtime `mixer.up` and `mixer.down` names. The bundled Nemotron-H experts expose their `up` parameter as `up_proj` to the Transformers grouped-expert interface. The standalone Dots3 Note vision tower registers its MoE router at `model.vision_tower.blocks.{index}.mlp.router` and keeps the router weight in FP32. [Standalone Nemotron-H](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/nemotron_h.py) · [Checkpoint aliases](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/checkpoint_keys.py) · [Bundled Nemotron-H](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/nemotron_h/modeling_nemotron_h.py) · [Standalone Dots3 Note](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/dots3_note.py)

The integrated loader resolves attention output gate keys such as `self_attn.gate_proj.weight` and `self_attn.g_proj.weight` to `self_attn.gate.weight` when that is the registered runtime key, as in the bundled AFMoE port. In models that mix dense and routed layers, it checks the full runtime key for each layer. If the router candidate does not exist, a checkpoint key such as `mlp.gate_proj.weight` can resolve to the dense layer's `mlp.gate.weight`. [Attention aliases](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/attention_keys.py) · [Runtime key resolution](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/loader.py)

When only the attention container changes, the integrated loader keeps the checkpoint's projection name if it matches a runtime parameter. For example, a SigLIP pooling head can load `head.attention.out_proj.weight` into `head.self_attn.out_proj.weight`. [Runtime key resolution](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/loader.py)

The direct dense load used by `LocalModelLoader.from_pretrained()` also resolves legacy keys for checkpoint directories. GPT-QModel reads the safetensors key names through its weight loader and checks the candidate renames against a copy of the model built on the `meta` device. For example, a legacy `mlp.gate_proj.weight` can resolve to `mlp.gate.weight` in a dense FFN or to `mlp.router.weight` when the MoE router is registered there. The loader passes the resolved names to Transformers as `key_mapping` when the caller has left it unset or set it to `None`. [Direct loader](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/local.py) · [Checkpoint key mapping](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/checkpoint_keys.py)

`GPTQModel.load()` calls through the model-definition `from_pretrained()` and `from_quantized()` entry points are serialized by a process-wide reentrant lock. Save-side quantized-shell reconstruction, model dequantization, and Tenstorrent block-float `from_config` construction use the same lock. It does not serialize subsequent `quantize()` calls on already-loaded models or entire loads made directly through Transformers.

Eager calls through the GPT-QModel wrapper and compiled calls that reuse a cached graph can run concurrently. A call that may trace a graph takes the exclusive side of a separate model-global-state lock, so it may wait for an in-flight `generate()` or forward in the same process. This protects eager calls through `model(...)`, `model.forward(...)`, and `model.generate(...)` from PyTorch's process-wide tracing changes. It also applies to CPU `BACKEND.GPTQ_TORCH` when the kernel compiles weight decoding without an explicit `model.optimize()` call. [Lazy compilation and concurrency](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/concurrency.md#a-lazy-compile-is-a-writer-6331)

If you construct models concurrently with Transformers, enable the [shared construction guards](HuggingFace-Integration#running-both-frameworks-in-one-process) with `hf_compat.enable(transformers)` before starting workers. The guard takes the same exclusive lock around Transformers' initialization contexts, including in direct Transformers calls. It serializes temporary default-dtype changes, class replacements, and class-wide suspension of `tie_weights()`. GPT-QModel takes the same lock to re-tie weights after checkpoint load, so that step waits for any concurrent suspension of `tie_weights()` to end. Compiled inference can overlap weight I/O, device placement, packing, and kernel `post_init()`. Loading a quantized model leaves other models' Dynamo caches intact. [Compile wrapper](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/torch.py)

The guard forwards the caller's mapping to Transformers' `apply_patches(mapping)`. Older GPT-QModel builds could raise `TypeError: 'dict' object is not callable` when a model such as Cohere Compass supplied a mapping during construction. [Construction guard](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/hf_compat.py) · [Mapping regression test](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_construction_global_state_5421.py)

When an outer `torch.compile()` traces a caller, the standard loader's `from_pretrained()`, `BaseQModel.quantize()` and `BaseQModel.requantize()` run eagerly under `torch.compiler.disable`. The DeepSeek V4.1 Flash projection quantizer also runs eagerly. Keep these calls outside a `fullgraph=True` region, which disallows graph breaks. [Loader](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/loader.py) · [Quantization](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/base.py) · [DeepSeek V4.1 Flash](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/definitions/deepseek_v41_flash.py)

**Concurrent compilation and quantization.** Lazy tracing uses the same process-wide lock even before the integrated model loader imports. The loader enables writer guards for temporary global-setting changes during startup. [Concurrency details](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/concurrency.md#a-lazy-compile-is-a-writer-6331)

The exclusive guard covers changes and restores for process-wide TF32 precision, CPU oneDNN BF16x3 precision, and the worker pool's temporary Torch intra-op thread count. The package's `gptqmodel.utils.torch.torch_compile()` wrapper coordinates with this guard. A raw `torch.compile` trace that starts before the TF32 guard can restore the caller's precision while quantization is inside the guard. Let the raw trace finish before `quantize()`, or use the package wrapper. See the [concurrency contract](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/concurrency.md#1-blas-tf32-and-cpu-bf16x3-guards-are-reference-counted).

Load-time checks compare the process default dtype before and after loading under the exclusive guard, so another construction's temporary dtype does not cause a false failure. They raise `RuntimeError` if the settled default dtype changed, or if a checked materialized model retains meta floating parameters or violates its requested/uniform dtype. Intentional disk-offloaded CheckpointSource shells skip materialization/dtype checks; MLX objects without Torch parameters only receive the default-dtype check. Native source loading also runs the model definition's pre-load hook before construction. See the [concurrent loading contract](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/concurrency.md) and [loader](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/loader.py).

**Intentional FP32 parameters.** `assert_loaded_model_state()` excludes FP32 parameters that match `_keep_in_fp32_modules` or `_keep_in_fp32_modules_strict` from its dtype check. It expands `*` to `.*` and searches the full parameter name with the resulting regex. The validator checks for meta parameters before applying the dtype exemption. See the [state validator](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/hf.py).

Native quantized reloads requested in FP16 or BF16 preserve checkpoint FP32 tensors whose runtime names match `_keep_in_fp32_modules_strict`. The policy covers parameters and buffers, including router correction biases that match `e_score_correction_bias`, Zamba's Mamba `A_log`, and Qwen2.5-Omni's `token2wav` module. The declarations also apply when loading source models in either half dtype. [Checkpoint loader](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/model.py) · [Qwen2.5-Omni port](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/qwen2_5_omni/modeling_qwen2_5_omni.py)

The native ports for DeepSeek-V3, ERNIE 4.5 MoE, `axk2`, `glm5_next`, `glm_moe_dsa` and `hy_v3` match `router.weight` to keep the registered `mlp.router.weight` in FP32 on FP16 and BF16 loads. Dense FFN gates and attention gates follow their own dtype policy. [DeepSeek-V3 port](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/deepseek_v3/modeling_deepseek_v3.py) · [ERNIE 4.5 MoE port](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/ernie4_5_moe/modeling_ernie4_5_moe.py) · [Router precision tests](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_native_port_fp32_declarations.py)

The native Hunyuan v1 MoE port registers `mlp.router.wg` while its strict FP32 declaration still matches the legacy `gate.wg` path. [Hunyuan v1 MoE port](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/hunyuan_v1_moe/modeling_hunyuan_v1_moe.py)

The lazy meta shell also marks matching floating-point parameters and buffers FP32 when built for FP16 or BF16. With source disk offload, CheckpointSource materializes them at the shell's FP32 dtype, preserving the original precision through quantization and re-save. See the [shell builder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/hf.py).

## Requirements and compatibility boundaries

Raw GPTQ state dicts carry their qzero convention in a persistent `qzeros_format` tensor, preserving v1/v2 round trips even after safetensors transport or plain-dict copying. The GPT-QModel checkpoint writer omits these marker tensors. Reload uses the saved `checkpoint_format` metadata. Partial loads without qzeros preserve the live layout. Transformed CPU GPTQ/AWQ int4pack layers emit their checkpoint snapshots. Kernel-private runtime payloads are marked `0` and cannot be loaded as checkpoints. See [checkpoint interoperability](Packing-Formats-and-Compatibility#hugging-face-optimum-and-autogptq-interoperability). Optimized `TorchLinear` pickling drops its compiled dequantizer and restores eager execution on unpickle. GPT-QModel exports use safetensors.

Compatible GPTQ and AWQ checkpoints loaded through plain Transformers can use Accelerate dispatch with `device_map`. Load native per-expert MoE, `dynamic`, and GPT-QModel-only checkpoints with `GPTQModel.load`, and pass `placement=...` for explicit inference placement or offload. Legacy quantized VL keys use the model's conversion map when the definition has no explicit converter. Packed GGUF safetensors intentionally identify their HF-facing method as `gptqmodel_gguf` and require a compatible loader. See [placement with Transformers and GPT-QModel](HuggingFace-Integration#placement-with-transformers-and-gpt-qmodel).

For MLX, `generate()` now accepts `prompt`/`prompts`/`input_ids`, `max_new_tokens`, sampling aliases, seed, explicit EOS IDs, and returned-text stop trimming. It returns one string or a list of strings, not Transformers token tensors, and does not interpret attention masks. See the [generation adapter](MLX-Apple-Silicon#generation-adapter) for exact precedence and defaults.

| Component | Declared requirement or boundary at this source revision |
|---|---|
| Python | `>=3.11` in `pyproject.toml`. Optional engines may impose stricter version constraints. |
| Tokenizer | The standalone wheel bundles the tokenizer and tracks its runtime dependencies in the [wheel manifest](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/scripts/standalone-wheel.toml). |
| Triton extra | `triton>=3.8.0` for Python `<3.15`. Installing it does not make a CUDA-only kernel run on every device. |
| CUDA/ROCm | Match the chosen kernel and PyTorch build. ROCm uses `cuda` devices in PyTorch, but has separate availability/capability checks. There is no single universal CUDA/ROCm minimum enforced by `GPTQModel.load()` itself. |
| MLX extra | `mlx>=0.32.4` and `mlx_lm>=0.32.2`. The MLX conversion and runtime path requires both packages. See [MLX Apple Silicon](MLX-Apple-Silicon). |
| vLLM/SGLang | Optional engines with their own dependency/hardware matrices and distinct accepted formats. Use a dedicated engine environment; see [Serving](Serving). |

## Environment variables and inference controls

Select and tune an execution backend with `GPTQModel.load(..., backend=MarlinConfig(fp32=False))`, and supply shared controls with `runtime=RuntimeConfig(max_packers=2)`. Import these classes from `gptqmodel.backend` or `gptqmodel`. All three public loaders accept both controls. When you later call `model.quantize()` with its default AUTO argument, it reuses the source-loading choice if the kernel supports packing. A retained inference backend such as Marlin triggers a warning and the method's default packer. An explicit backend at quantization time must support packing.

Legacy `kernel=KernelConfig(...)` or a dictionary remains supported with enum/string selectors. Combining legacy `kernel=` with typed `backend=` or `runtime=` raises `ValueError`. Quantized linears snapshot their own policy, so later loads do not retune existing modules; shared quantizer/host utilities still use a process fallback. Unset run policies reset to defaults. These settings are not checkpoint metadata. Retired kernel/thread environment switches have no effect; those in the migration registry warn once at import or a later load boundary with their API replacements. See [typed configurations](Inference-Backends#typed-backend-configurations) and [policy lifetime](QuantizeConfig-Reference#kernel-policy).

`utils/env.py` contains the shared boolean parser, not a registry of all settings:

```python
TRUTHFUL = {"1", "true", "yes", "on", "y"}

def env_flag(name: str, default: str | bool | None = "0") -> bool:
    ...
```

Values are stripped and lowercased; an unset variable uses the supplied default (`None` means false). A variable present with an empty or unrecognized value is false. These remaining environment readers are separate from typed kernel policy.

| Variable | Default/interpretation | Scope |
|---|---|---|
| `GPTQMODEL_USE_MODELSCOPE` | False via `env_flag` | Selects the ModelScope-enabled Hub path. If requested without the package, raises with `pip install modelscope`; it is not a silent fallback. |
| `GPTQMODEL_PRINT_MODULE_TREE` | False | Opt-in module-tree printing in the loader. |
| `DEBUG` | False via `env_flag` | Package/importer debugging. |
| `GPTQMODEL_LOG_TIMES` | False via `env_flag` | Logger timing display. |

For source quantization loads, [KernelConfig](QuantizeConfig-Reference#kernel-policy) enables three best-effort warmups by default. Set `pool_prewarm=False` to skip device pool prewarm, `linear_prewarm=False` to skip background linear-library initialization, or `quantize_prewarm=False` to skip quantization payload prewarm.

Quantized inference weights must remain quantized between uses. `KernelConfig.torch_cache_weights` and `torch_lookahead` are retired compatibility options: requesting them warns and leaves expanded-weight caching disabled. Dequantization temporaries are local to the current operation. Kernel-specific controls are documented in [Kernel Backends Reference](Kernel-Backends-Reference).

## Pitfalls and troubleshooting

- **Already quantized versus source loading:** inspect configuration metadata and filenames before assuming a caller-supplied `QuantizeConfig` will re-quantize a checkpoint.
- **Placement differences:** `load()` forwards `device` and `placement` to both branches. Quantization finalization can switch packed AWQ, QQQ, GGUF, and GPTQ layers to a kernel that supports their final device. GPTQ packed with `BACKEND.TRITON` can switch to `TorchLinear` for inference on the returned CPU model. See [in-session finalization](Quantization-Lifecycle#8-finalization-offload-and-garbage-collection).
- **Dtype aliases:** `normalize_torch_dtype_kwarg()` translates deprecated `torch_dtype` to `dtype`, warns, and rejects conflicting values. Prefer one `dtype` argument.
- **Unknown kwargs:** passthrough is path-specific. An engine option is not automatically a Transformers option, and generation options belong to `generate()`, not `load()`.
- **Profile:** the normal quantized `load()` branch does not forward it. Set performance/memory expectations using the actual backend and checkpoint format.
- **Tokenizer and prompt quality:** establish a non-quantized baseline with identical rendered prompts and input IDs before calling bad generation a quantization regression.
- **Adapters:** local paths, checkpoint-contained paths, and explicit remote adapters have intentionally different permissions.
- **Hardware:** a recognized method and a valid safetensors file are necessary but not sufficient for a specific kernel/device combination.
- **Serving:** the built-in HTTP shim has different limitations from native generation and external-engine servers; read [Serving](Serving) before exposing it.

## Source files

| Path | Key implementation |
|---|---|
| `gptqmodel/models/auto.py` | Public `load`, `from_pretrained`, `from_quantized`; metadata detection; model-definition selection; trust/adapter forwarding. |
| `gptqmodel/models/loader.py` | ModelLoader implementations, device placement, configuration/tensor loading, external runtime routing, GGUF profile handling. |
| `gptqmodel/models/base.py` | Wrapper/tokenizer initialization, `generate`, `forward`, serving entry points. |
| `gptqmodel/quantization/config.py` | `QuantizeConfig`, `METHOD`, `FORMAT`, canonical/compatibility filenames. |
| `gptqmodel/utils/hf.py` | GGUF normalization, dtype aliases, trust resolution, Tokenicer construction, generation-config compatibility. |
| `gptqmodel/utils/artifact_security.py` | Static chat-template inspection, checkpoint shard validation, and the weights-only requirement. |
| `gptqmodel/utils/backend.py` | `BACKEND`, `PROFILE`, normalizers. |
| `gptqmodel/utils/importer.py` | Device normalization and kernel selection. |
| `gptqmodel/adapter/adapter.py` | Adapter normalization, LoRA application, adapter cache. |
| `gptqmodel/adapter/remote.py` | Checkpoint containment, explicit remote permission, immutable revision and digest checks. |
| `gptqmodel/utils/env.py` | Shared truth-value parser. |
| `gptqmodel/utils/modelscope.py`, `gptqmodel/utils/hub.py` | Optional ModelScope selection and Hub routing. |
| `gptqmodel/utils/linalg_warmup.py`, `gptqmodel/__init__.py` | Prewarm and worker controls. |
| `gptqmodel/nn_modules/qlinear/torch.py` | Torch inference switches and disabled legacy dense-cache compatibility shims. |
| `pyproject.toml`, `requirements.txt` | Python and optional/core dependency declarations. |

## See also

- [Installation and Quickstart](Installation-and-Quickstart)
- [Inference Backends](Inference-Backends)
- [Kernel Backends Reference](Kernel-Backends-Reference)
- [Packing Formats and Compatibility](Packing-Formats-and-Compatibility)
- [Memory Offload and Multi-GPU](Memory-Offload-and-Multi-GPU)
- [Hugging Face Integration](HuggingFace-Integration)
- [GGUF](GGUF)
- [EoRA](EoRA)
- [MLX Apple Silicon](MLX-Apple-Silicon)
- [Serving](Serving)
- [Evaluation](Evaluation)
- [Troubleshooting and FAQ](Troubleshooting-and-FAQ)
