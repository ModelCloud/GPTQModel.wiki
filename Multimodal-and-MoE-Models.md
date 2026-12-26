# Multimodal and MoE models 🧩

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [🧭 Choose and understand](#-choose-and-understand)
- [🚀 Use it](#-use-it)
- [Workflow at a glance](#workflow-at-a-glance)
- [🔬 Go deeper](#-go-deeper)

</details>
<!-- navigation:end -->

<a id="multimodal-and-moe-models"></a>

Quantize supported models that process images or audio, route tokens through experts, or do both. This page is for practitioners building a representative calibration run and for developers checking exactly which components a model definition targets.

## 🧭 Choose and understand

Two questions drive the workflow: **does calibration exercise the real input path?** and **which weights will actually be quantized?** A model being loadable is only the beginning; dense towers, media adapters, decoder targets, and expert routing each have their own role.

| Situation | Choose this when | Consider another path when |
| --- | --- | --- |
| Multimodal decoder quantization | The model definition supports the architecture and calibration can replay representative image/audio inputs. | You need every vision/audio tower quantized; many supported definitions intentionally keep those components dense. |
| Native MoE routing | Representative prompts naturally exercise enough of the expert distribution. | Expert input coverage is inadequate; inspect the routing controls before changing the quantizer. |
| Routing override or bypass | You deliberately need broader expert calibration coverage and can assess its quality impact. | You only want to change inference-time routing; these controls describe calibration collection. |
| A model combining media and MoE | You can verify both processor correctness and expert coverage. | One half is untested; success on text-only inputs does not establish the multimodal path. |

**Before you begin:** check [architecture boundaries](#architecture-coverage-and-boundaries), obtain the processor and any required model code, and budget for dense media components as well as packed decoder weights. For multi-device runs, use visible device ordinals and read [Memory Offload and Multi-GPU](Memory-Offload-and-Multi-GPU).

| Reading level | Start here |
| --- | --- |
| Choose / understand | [Multimodal concepts](#multimodal-concepts), [MoE concepts](#moe-concepts-and-module-handling) |
| Use it | [Media calibration API demo](#multimodal-usage-example), [routing and device-pool examples](#moe-configuration-and-examples), [MoEQuant calibration](#calibrate-with-moequant), [Qwen4 MoE Engram compression](#compress-qwen4-moe-engram-tables) |
| Go deeper | [Per-architecture boundaries](#architecture-coverage-and-boundaries), [media utility contracts](#image-and-audio-utilities), [MoE lifecycle](#moe-lifecycle-internals) |

**A useful preflight:** confirm that an unquantized model handles the same processed inputs, inspect the definition’s quantized/excluded modules, run calibration through the real media path, then evaluate the saved artifact with its processor. See [QuantizeConfig](QuantizeConfig-Reference) for algorithm and dynamic layer controls.

Guide source: [qwen2_5_vl.py](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen2_5_vl.py), [config.py](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/quantization/config.py).

### Overview

GPT-QModel supports architectures whose language model is embedded inside a larger vision/audio model, architectures whose feed-forward blocks contain routed experts, and models combining both. These are separate dimensions: a vision-language model need not be MoE, and a MoE model need not be multimodal.

The model definition—not the presence of a vision encoder, audio tower, or `Linear` module—determines which weights are quantized. In the VL/Omni definitions below, the ordinary decoder quantization tree targets language/thinker layers. Towers, projectors, speech generators, routers, and normalization modules may still execute during calibration while remaining outside that plan.

This page is verified against revision `5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5`. HF layouts, expert defusing, and remote model implementations are version-sensitive. See [Model Definitions and Module Tree](Model-Definitions-and-Module-Tree) for the definition contract, parser flags, registry, and loading/saving internals.

## 🚀 Use it

### Multimodal usage example

This is an **API demo**, not an accuracy recipe: one image/text conversation only illustrates the input shape. Use representative media, prompts, sequence lengths, and enough samples for your task before evaluating quality. Preserve processor/chat-template assets alongside the quantized weights.

Use real media and an architecture with the corresponding conversation adapter. This Qwen2.5-VL example uses an image, not video:

```python
from gptqmodel import CalibrationConfig, GPTQModel, QuantizeConfig

calibration_dataset = [
    [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": "/data/calibration/example.jpg"},
                {"type": "text", "text": "Describe the objects and their positions."},
            ],
        }
    ],
]

model = GPTQModel.load(
    "/models/qwen2.5-vl-source",
    quantize_config=QuantizeConfig(bits=4, group_size=128),
)
model.quantize(CalibrationConfig(dataset=calibration_dataset, batch_size=1))
model.save("/models/qwen2.5-vl-quantized")
```

This is a structural example, not a recommended calibration corpus size. Use representative conversations/media for the deployment workload. For a supported audio adapter, content items use `{"type": "audio", "audio": "/data/example.wav"}` (or supported array/URL forms); the adapter must actually call `process_audio_info()`.

Saving retains the processor after the tokenizer so multimodal chat templates survive. Preserve architecture-specific speaker assets, remote Python files when required, and passthrough tensors declared by the model. A successful decoder-weight save alone is not proof of a complete multimodal model package.

### PaliGemma and PaliGemma 2

Load the complete checkpoint with `GPTQModel.load()`. Pass `model.processor(images=images, text=prompt)` to `model.generate()` as keyword arguments. Each prompt needs at least one image. For multiple prompts, supply one image group per prompt. [PaliGemma processor](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/paligemma/processing.py)

For GPTQ or AWQ calibration, use `suffix` to supply a representative answer per prompt. Keep `input_ids`, `pixel_values` and `token_type_ids` in each batch. The token types distinguish the image and prompt prefix from the answer. GPT-QModel quantizes the Gemma or Gemma 2 decoder projections and keeps the SigLIP tower and projector in floating point. [Calibration](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/paligemma.py)

### Phi-3 and Phi-3.5 Vision

For [`phi3_v`](Supported-Models#phi3vqmodel), pass one prompt per processor call and one PIL image per placeholder. For two images, use a prompt such as `<|image_1|><|image_2|>What changed?` and supply the images in that order. Numbering starts at one. The processor also accepts `<|image|>` and expands each placeholder to match the image tiles. Use a calibration batch size of one. [Processor](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/phi3_v/processing.py)

### Nemotron Parse calibration

For [NVIDIA Nemotron Parse 1.2 and 2.0](Supported-Models#nemotronparseqmodel), pair each PIL page image with one decoder prompt. The processor tokenizes the prompt without adding special tokens, so include the checkpoint's control tokens in `prompt`. Pass the resulting batches directly to calibration with `batch_size=1`. [Processor](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/nemotron_parse/processing.py) · [Model definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/nemotron_parse.py)

```python
from gptqmodel import CalibrationConfig

batches = [model.processor(images=page, text=prompt) for page in pages]
model.quantize(CalibrationConfig(dataset=batches, batch_size=1, min_length=1))
```

Each batch needs `pixel_values` and `decoder_input_ids`. Setting `min_length=1` keeps short control prompts in the calibration set.

### Cohere Transcribe 2 short clips

Use `CohereAsrV2Processor` to prepare audio features and decoder prompts for transcription. Load the tokenizer files and `processor_config.json` from the same local checkpoint directory. [Processor source](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/cohere_asr_v2/processing.py)

```python
from gptqmodel.models.ports.cohere_asr_v2.processing import CohereAsrV2Processor

processor = CohereAsrV2Processor.from_pretrained("/models/cohere-transcribe-2")
batch = processor.apply_transcription_request(audio, sampling_rate=16000)
```

Pass one mono waveform or a list of mono waveforms. The sampling rate defaults to 16,000 Hz and must match the checkpoint. Each clip needs at least `2 * hop_length` samples. Split recordings longer than `max_audio_clip_s` seconds before calling the processor. Both limits come from the checkpoint’s `feature_extractor` settings.

The batch contains `input_features`, `attention_mask` and `decoder_input_ids`. All clips share the same prompt. To inspect it separately, call `processor.prompt_ids(language=None, transcript_mode=None)`. Each omitted option uses its prompt slot’s `auto` value when present, otherwise its `default`. Explicit choices must appear in that slot’s `values` list.

For Cohere Transcribe 2 and Nano (`cohere_asr_v2`), pass the batch to `model.generate(**batch)`. Set `return_alignment_logits=True` to include CTC and word-boundary logits in `output["alignment_logits"]`. For CTC logits alone, use `return_word_timestamp_logits=True`. Both options default to `False`. [Generation](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/cohere_asr_v2/modeling.py)

For GPTQ or AWQ, set `batch_size=1` and pair each clip’s `input_features` with one `decoder_input_ids` sequence containing the prompt and transcript. Quantization covers decoder self-attention, cross-attention and MLP projections. The encoder, bridge and alignment head stay in floating point. [Calibration](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/cohere_asr_v2.py)

### Qwen3 ASR

Choose a Qwen3-ASR transcription checkpoint (`qwen3_asr`). The forced aligner uses a different output head. Pass a mono waveform or a batch of clips to `processor.apply_transcription_request(audio, sampling_rate=16000)`. Supply `language` to include it in the prompt. Pass the batch to `model.generate(**batch)` and decode only the tokens after `batch["input_ids"].shape[1]`. [Processor](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/qwen3_asr/processing.py)

`processor.decode()` defaults to `return_format="raw"`. Choose `"transcription_only"` to strip the language prefix or `"parsed"` for dictionaries with `language` and `transcription` fields.

For GPTQ or AWQ, keep `input_ids`, `input_features` and `input_features_mask` together in each processor batch. Quantization targets the language decoder projections and keeps the audio tower in floating point. [Calibration](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3_asr.py)

### YuE2 audio codec

Load the standard `m-a-p/YuE2-Vae` release from a local directory containing `config.json` and `model.safetensors`. The codec runs in floating point outside the GPTQ and AWQ registry. [YuE2VAE](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/yue2_vae/modeling.py)

```python
from gptqmodel.models.ports.yue2_vae.modeling import YuE2VAE

codec = YuE2VAE.from_pretrained("/models/YuE2-Vae")
# audio is a 48 kHz stereo tensor shaped [batch, 2, samples].
latents = codec.encode(audio)
reconstructed = codec.decode(latents)
```

By default, `encode` returns the mean with shape `[batch, frames, latent_dim]`. Pass `sample=True` to sample latents. Check the output length before aligning waveforms because strided convolutions can shorten the reconstruction.

### ZAC-1 speech encoder

Pass equal-length mono clips sampled at 44.1 kHz as a floating-point tensor `speech` of shape `[batch, samples]`. Each clip must last 0.5 to 600 seconds. The encoder returns aligned integer codes of shape `[batch, 10, frames]` at 15 frames per second. Trim the decoded waveform to the original sample count to remove padding from the final frame. [ZacEncoder](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/zac/encoding.py)

```python
import torch
from gptqmodel.models.ports.zac.encoding import ZacEncoder
from gptqmodel.models.ports.zac.modeling import ZacDecoder

encoder = ZacEncoder.from_pretrained("/models/ZAC-1")
decoder = ZacDecoder.from_pretrained("/models/ZAC-1")
with torch.no_grad():
    codes = encoder(speech)
    waveforms = decoder(codes)[..., :speech.size(-1)]
```

### ZAC-1 speech decoder

Load the standard Zyphra/ZAC-1 checkpoint from a local directory containing `config.json` and `model.safetensors`. Supply aligned integer `codes` with shape `[batch, 10, frames]` and at least one frame. Put the semantic codes first, followed by the nine residual acoustic codebooks. [ZacDecoder](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/zac/modeling.py)

```python
from gptqmodel.models.ports.zac.modeling import ZacDecoder

decoder = ZacDecoder.from_pretrained("/models/ZAC-1")
waveforms = decoder(codes)
```

This standalone floating-point decoder returns mono audio at 44.1 kHz with shape `[batch, frames * 2940]`. [Decoder tests](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/tests/test_zac_decoder.py)

### ZONOS3-Mini speech generation

Use one nonempty prompt at a time. Write numbers and abbreviations as spoken words. Load the model and tokenizer from the same local ZONOS3-Mini directory. Call `align_frames()` to undo the codebook delays before passing the codes to the separate ZAC-1 decoder. [Zonos3Mini](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/zonos3_mini/modeling.py)

```python
import torch
from gptqmodel.models.ports.zac.modeling import ZacDecoder
from gptqmodel.models.ports.zonos3_mini.modeling import Zonos3Mini

path = "/models/ZONOS3-Mini"
model = Zonos3Mini.from_pretrained(path)
prompt = model.prompt("Hello there.", model.load_tokenizer(path))
frames = model.generate_frames(prompt, temperature=0.75, repetition_penalty=2.4)
codes = model.align_frames(frames)
with torch.no_grad():
    waveform = ZacDecoder.from_pretrained("/models/ZAC-1")(codes)
```

`generate_frames()` uses cached greedy decoding by default (`temperature=0.0`, `repetition_penalty=1.0`, `max_new_tokens=256`). A positive temperature enables sampling. For speaker conditioning, set `with_speaker=True` in `prompt()` and pass a precomputed embedding as `speaker_embeddings` to `generate_frames()`. The loader skips the speaker encoder weights.

### ZONOS3-Small speech and text inference

Load the local checkpoint directory containing `model.safetensors.index.json` and its shards. The loader defaults to CPU and keeps the backbone in memory. Budget roughly 123 GB for the released weights plus space for the FP32 audio encoder, activations and cache. Full-checkpoint generation remains unverified. [Zonos3Small](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/zonos3_small/modeling.py) · [Checkpoint notes](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/supported-models.md#zonos3-small-speech-and-text-inference)

For transcription, supply one mono 44.1 kHz waveform shaped `[1, samples]`. The prompt reserves space for audio tokens, so pass the same waveform to `generate_text()`. Use `task="caption"` for audio captions.

```python
from gptqmodel.models.ports.zonos3_small.modeling import Zonos3Small

path = "/models/ZONOS3-Small"
model = Zonos3Small.from_pretrained(path)
tokenizer = model.load_tokenizer(path)
prompt = model.audio_prompt(waveform, tokenizer, task="asr")
tokens = model.generate_text(prompt, audio_values=waveform)
transcript = tokenizer.decode(tokens[0].tolist(), skip_special_tokens=True)
```

If you change `stride` in `audio_prompt()`, set `audio_latents_stride` in `generate_text()` to the same value. Both default to `4`. For text chat, pass `model.prompt(text, tokenizer, task="chat")` to `generate_text()` without a waveform. Text decoding is greedy and defaults to 128 new tokens.

For speech synthesis, pass one prompt to the audio head and align the generated frames for the [ZAC-1 decoder](#zac-1-speech-decoder). Generation defaults to greedy decoding with a limit of 256 new tokens.

```python
prompt = model.prompt("Hello there.", tokenizer, task="tts")
codes = model.align_frames(model.generate_frames(prompt))
```

### MusicGen composite checkpoints

Load `musicgen` or `musicgen_melody` directly with `GPTQModel.load()` to keep the text encoder and audio codec with the decoder. The processor accepts text and optional 32 kHz audio. MusicGen uses the waveform as a continuation prompt. MusicGen Melody extracts chroma features for conditioning. `model.generate()` returns waveforms by default. Pass `return_audio_codes=True` for codebooks. [Processor](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/musicgen/processing.py) · [Generation](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/musicgen/composite.py)

For GPTQ or AWQ, pair text `input_ids` and `attention_mask` with representative audio codes in `decoder_input_ids`. Melody rows can also include chroma in `input_features`. Only the audio decoder projections are quantized. [Module plans](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/musicgen.py)

### Standalone audio decoders

For continuous generation with vision or audio inputs, see [conditioned and model-specific requests](Serving#conditioned-and-model-specific-requests).

With `gptqmodel_torch`, use `quantize_musicgen_decoder_checkpoint()` or `quantize_moshi_temporal_checkpoint()` from `gptqmodel_torch.checkpoint` to pack the decoder directly from a local composite checkpoint. Use `quantize_checkpoint()` for an already extracted decoder. Both helpers default to `checkpoint_format="gemm"` (INT4 AWQ GEMM) and `group_size=128`. Pass `checkpoint_format="gptq_v2"` for GPTQ v2. [Converter entry points](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/checkpoint.py)

- **MusicGen and MusicGen Melody** accept codebook IDs or embeddings for scoring. For `model.generate()` or continuous dispatch, supply one `[num_codebooks, prompt_length]` ID tensor and, for conditioning, prepared `encoder_hidden_states` and optional `encoder_attention_mask`. In a dispatch request these fields go in `processor_inputs`. For classifier-free guidance, order the encoder states as conditional then unconditional. Generation returns `[1, num_codebooks, frames]` audio codes, which the matching codec can decode to waveform audio. [Decoder](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/musicgen.py) · [Codebook scheduler](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/musicgen_dispatch.py)
- **Moshi** packs the temporal text decoder. For a continuous dispatch request with fused conditioning, submit the token IDs and `processor_inputs={"inputs_embeds": embeddings}` with floating-point embeddings matching the prompt length and model hidden width. The temporal route also supports [sequential GPTQ](GPTQ#calibrate-a-local-checkpoint). Waveform processing and the separate depth decoder still use the composite model's audio pipeline. [Temporal decoder](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/moshi.py)

For MusicGen and MusicGen Melody, the standalone converters also accept [codebook IDs and prepared encoder states for sequential GPTQ](GPTQ#calibrate-a-local-checkpoint).

#### Integrated loading and calibration

Native Qwen2-Audio counts placeholders only at positions enabled by the attention mask when expanding prompts with one placeholder per clip. It expands text and valid audio frames in batches and fills labels at the expanded audio slots with `ignore_index` (default `-100`). [Qwen2-Audio placeholder expansion](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/transformers5-model-ports.md#qwen2-audio-placeholder-expansion)

CohereCompass computes multimodal rotary positions during prefill from modality IDs, grid sizes, and the padding mask on the CPU. It sends the resulting positions and offsets back to the input device, avoiding per-segment GPU synchronization. Cached text continuation reuses the prefix's rotary offsets. [CohereCompass position metadata](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/transformers5-model-ports.md#coherecompass-multimodal-position-metadata)

MiniCPM-V 4.6 supports projecting just the last logit row during generation prefill. Kimi K2.5 batches equal-length vision segments independently. [Native multimodal ports](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/transformers5-model-ports.md#minicpm-v-46-generation-logits)

Extract the MusicGen, MusicGen Melody, or Moshi decoder from a downloaded composite safetensors checkpoint. Run this from the GPT-QModel source checkout and give it a destination directory that does not exist. [Extractor](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/scripts/extract_audio_decoder.py)

```bash
python scripts/extract_audio_decoder.py ./musicgen-small ./musicgen-small-decoder
```

The extractor accepts either a single `model.safetensors` file or a checkpoint with `model.safetensors.index.json`. It uses the indexed reader to load decoder tensors by name from the required shards, normalizes the tensor keys before validating them against the standalone decoder, and writes a new safetensors checkpoint. In MusicGen, this maps the published `encoder_attn` and `encoder_attn_layer_norm` paths to `cross_attn` and `cross_attn_layer_norm`. Load the result with `GPTQModel.load(..., quantize_config=GPTQConfig(bits=4))`. Pass representative samples to `quantize()` through `CalibrationConfig`.

| Decoder | Inputs |
| --- | --- |
| MusicGen | Supply `input_ids` with shape `[batch * num_codebooks, sequence]` and text encoder states as `encoder_hidden_states`. The decoder uses cross-attention for the conditioning. |
| MusicGen Melody | Supply audio-code `input_ids` and the combined melody/text context as `encoder_hidden_states`. The decoder uses that context as a prefix. |
| Moshi | Calibrate the temporal decoder with text token IDs. For direct calls to the decoder, its forward also accepts fused `inputs_embeds` from the conditioning path. |

The MusicGen decoders produce audio codes. Load the matching audio codec separately to reconstruct the waveform. [Decoder implementation](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/musicgen/__init__.py) · [Moshi temporal decoder](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/moshi/__init__.py)

If the bundled Moshi temporal decoder raises `AttributeError` for `output_class` during a forward pass, update to a build that includes the decoder fix. The temporal decoder now returns `BaseModelOutputWithPast`, with the cache when `use_cache=True`. [Moshi decoder fix](https://github.com/ModelCloud/GPTQModel/pull/7405) · [Shared decoder forward](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/mistral/modeling_mistral.py)

### Compress Qwen4 MoE Engram tables

Pass `engram=EngramConfig()` to `GPTQModel.load()` to pack tagged n-gram embedding tables in the per-layer embeddings (PLE) of released [Qwen4 MoE multimodal](Supported-Models#qwen4moeqmodel) and [text-only](Supported-Models#qwen4moetextqmodel) checkpoints. The option operates on weights at load time. Inference decodes only the rows requested by each embedding lookup.

`EngramConfig` applies only to model-tagged hashed n-gram embedding tables. The Qwen4 MoE definitions tag `model.language_model.layers.*.ple.ple_embedding.ngram_embedding` for multimodal checkpoints and `model.layers.*.ple.ple_embedding.ngram_embedding` for text-only checkpoints.

```python
from gptqmodel import EngramConfig, GPTQModel

model = GPTQModel.load("./qwen4-moe", engram=EngramConfig(bits=3))
```

| Field | Default | Accepted values |
| --- | --- | --- |
| `bits` | `3` | `2`, `3`, or `4` bits per coordinate. |
| `chunk_rows` | `1024` | Positive integer. Controls how many rows are encoded at once. |

When a tagged table is still backed by the checkpoint, GPT-QModel reads its safetensors rows in `chunk_rows` batches through the validated DataShoal-backed weight loader. This also applies when the table is split across checkpoint shards. [Engram checkpoint packing](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/utils/engram.py#L103-L125) · [Weight reader](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/weight_loader/reader.py#L31-L39)

A packed 128-coordinate BF16 row takes 34, 50, or 66 bytes at 2, 3, or 4 bits, including its scale. A dense BF16 row of that width takes 256 bytes. The codebook and rotation data are shared across rows in each table. Eligible table widths are powers of two of at least eight. A model without tagged tables raises an error when this option is supplied. [Configuration and lookup](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/utils/engram.py) · [Qwen4 MoE table tags](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen4.py)

On the released Qwen4-35B-A3B BF16 checkpoint, the reported benchmark measured 104.2 GiB of model weights with dense tables and 71.2, 73.5, and 75.9 GiB with 2-, 3-, and 4-bit tables. Batch-one cached CPU decode measured 0.742 tokens/s with dense tables and 0.726–0.744 tokens/s with packed tables. The quality comparison covers 131 teacher-forced token predictions across five passages in English, French, and Chinese. The benchmark ran the encoder on an NVIDIA GB10 and inference on the host CPU. [Quality results and reproduction commands](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/qwen4.md#full-checkpoint-engram-benchmark)

### MoE configuration and examples

Start with native routing unless measurements show expert-coverage gaps. For sparse MoE calibration, use the routing controls below to deliberately collect the needed expert inputs, then compare downstream quality with the model’s normal inference routing. A model may be both multimodal and MoE, so media correctness and expert coverage are separate checks.

The [field reference below](#moe-configuration-and-examples) retains the declarations from `gptqmodel/quantization/config.py` in a collapsible block; start with the options and runnable configuration examples.

`MOE_ALL_EXPERTS` is the string `"all"`. `BaseMoERouting` is an empty marker dataclass, not an abstract interface that implements routing. `MoEConfig` requires a `BaseMoERouting` instance and exposes `routing_bypass()`, `routing_override(num_experts)`, and `to_dict()`.

| Option | Default | Accepted values / behavior |
|---|---|---|
| `QuantizeConfig.moe` | `None` | No routing override/bypass. Accepts `MoEConfig` or normalized dictionary. |
| `ExpertsRoutingOverride.num_experts_per_tok` | `"all"` | Positive integer, numeric string normalized to integer, or case-insensitive/trimmed `"all"`. Invalid/nonpositive values raise `ValueError`. |
| Resolved override | — | `"all"` resolves to available expert count; oversized integer is clamped to it with a log message. |
| `ExpertsRoutingBypass.batch_size` | `None` | Number of **modules**, not calibration examples, staged together in a qualifying MoE subset. `None` leaves it unchunked; otherwise a positive int is required and positive digit strings are coerced. |
| `moe_vram_strategy` | `VramStrategy.EXCLUSIVE` | `"exclusive"` or `"balanced"`; normalized from a case-insensitive string or enum. Unlike the top-k string parser, this parser does not trim whitespace. |
| `moe_vram_strategy_devices` | `None` | Optional nonempty list of device strings/`torch.device`; normalized and deduplicated. Empty/invalid lists raise `ValueError`. |
| `dense_vram_strategy` | `VramStrategy.EXCLUSIVE` | Separate pool strategy for the serial dense path, router, shared expert, and dense MLP. |
| `dense_vram_strategy_devices` | `None` | Explicit dense pool; same device normalization rules. |
| `auto_forward_data_parallel` | `True` | Enables forward replication; may increase VRAM pressure and time on MoE. Set `False` to serialize the ordinary forward path. |
| `offload_to_disk` | `True` | Release completed modules through offload machinery; source loading uses a CheckpointSource-backed shell where supported. |
| `wait_for_submodule_finalizers` | `False` | Force packing/offload finalizers to drain before advancing layers. `False` does not prevent the looper from waiting for method/device safety. |

#### Change calibration coverage

Packed token-level DSA in DeepSeek V3.2 and GLM MoE DSA applies document boundaries before selecting attention indices. BailingHybrid keeps its canonical router weight in FP32 while defused expert gates follow their configured dtype. [Packed DSA](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/transformers5-model-ports.md#packed-documents-in-token-level-dsa) · [BailingHybrid port](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/bailing_hybrid/modeling_bailing_hybrid.py)

```python
from gptqmodel import CalibrationConfig, GPTQModel, QuantizeConfig
from gptqmodel.quantization.config import (
    ExpertsRoutingBypass,
    ExpertsRoutingOverride,
    MoEConfig,
)

# Model IDs and paths here are placeholders for a supported local checkpoint.
config = QuantizeConfig(
    bits=4,
    group_size=128,
    moe=MoEConfig(routing=ExpertsRoutingBypass(batch_size=4)),
)
model = GPTQModel.load("/models/source-moe", quantize_config=config)
model.quantize(CalibrationConfig(dataset=calibration_dataset, batch_size=1))
model.save("/models/quantized-moe")

# Alternative policies when constructing a configuration:
normal_routing = None
top_two = MoEConfig(routing=ExpertsRoutingOverride(num_experts_per_tok=2))
all_via_router = MoEConfig(routing=ExpertsRoutingOverride(num_experts_per_tok="all"))
all_via_replay = MoEConfig(routing=ExpertsRoutingBypass())
```

`calibration_dataset` must already contain examples suitable for the selected architecture. Routing bypass is not identical to setting top-k to all: the lifecycle explicitly replays expert computations for collection and then uses the original routed forward for correct outputs when collection has not early-stopped; override instead adjusts supported routing attributes during the forward context. `ModuleLooper.MoERoutingOverrideContext` uses `set_moe_topk()`/`restore_moe_topk()` and restores original top-k state on exit, including when an exception propagates. Recognized routing fields are `top_k`, `moe_k`, and `num_experts_per_tok`; the utility clamps the resolved override again to each router's local expert count, which matters for models with more than one expert family.

AWQ scale-search reference and candidate replays also apply the capture-time `ExpertsRoutingOverride` when the model declares its expert index and scalar expert count. All-expert capture is therefore evaluated under the same routing rather than silently reverting to native top-k. Replay still must execute every target and declared non-quantized consumer in the scaling group; incomplete groups use configured plain quantization, or raise with `fallback=None`. Candidate search leaves router/shared-gate weights unchanged, and final folding compensates them with their source norm. See [AWQ scaling groups](AWQ#scaling-groups-follow-actual-data-flow).

PhiMoE's `PhimoeTopKRouter` needs more than assigning `top_k`: its native sparse mixer otherwise still selects two experts. When an override changes the configured value, GPT-QModel uses softmax/top-k routing with the requested, locally clamped count; restoring the native value returns to the original sparse-mixer forward. `PhiMoEGPTQForCausalLM` also declares `GateUpDownMoELifecycleHooks` for bypass after fused expert weights have been expanded into per-expert projections. See the [routing contract](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/moe-routing-override.md).

Dictionary normalization uses concrete routing class names:

```python
config = QuantizeConfig(
    moe={
        "routing": {
            "class": "ExpertsRoutingOverride",
            "num_experts_per_tok": "all",
        }
    }
)
```

The accepted class names are `ExpertsRoutingOverride` and `ExpertsRoutingBypass`; unknown classes or non-routing values raise `ValueError`. `MoEConfig.to_dict()` emits `{"routing": {"class": ..., ...dataclass_fields}}`, and quantization serialization stores MoE settings in metadata for reload.

#### Place expert and dense pools separately

```python
from gptqmodel import QuantizeConfig
from gptqmodel.quantization.config import VramStrategy

config = QuantizeConfig(
    bits=4,
    group_size=128,
    dense_vram_strategy=VramStrategy.EXCLUSIVE,
    dense_vram_strategy_devices=["cuda:0"],
    moe_vram_strategy=VramStrategy.BALANCED,
    moe_vram_strategy_devices=["cuda:0", "cuda:1"],
    auto_forward_data_parallel=False,
)
```

This example requires two visible compute devices. Device indices are relative to `CUDA_VISIBLE_DEVICES` (also use `cuda:N` under ROCm). Pool resolution rejects any requested device outside the available compute-device list. Default `None` pools use the available device set; they do not create virtual devices.

Explicit strategy placement in `stage_subset.py` groups routed expert families so gate/up/down stay together. Building those MoE groups requires at least 16 recognized MoE projection modules across the layer's candidate modules in this revision. Within that eligible plan, balanced placement assigns groups round-robin across the MoE pool; exclusive placement uses its first device. Dense balanced placement groups related calculations, keeping Q/K/V together; eligible shared-expert projections use the dense serial path rather than being split as routed families. Pool selection does not add excluded routers or other `:!` entries to the quantization plan. These are placement groups, not tensor-parallel splits within a projection.

The looper activates explicit pool planning when a pool's device list is supplied or its strategy differs from `EXCLUSIVE`. Merely passing `EXCLUSIVE` with no device list does not activate that branch: the looper retains separate legacy/automatic scheduling behavior. Forward parallelism, compute-device filtering, module overrides, and backend capabilities remain additional constraints.

<details>
<summary>📖 MoEConfig field signature</summary>

```python
class VramStrategy(str, Enum):
    """Placement strategies shared by dense and MoE device pools."""

    EXCLUSIVE = "exclusive"
    BALANCED = "balanced"


@dataclass
class ExpertsRoutingOverride(BaseMoERouting):
    num_experts_per_tok: Union[int, str] = MOE_ALL_EXPERTS


@dataclass
class ExpertsRoutingBypass(BaseMoERouting):
    # Number of modules to process in a single batch to reduce VRAM pressure during quantization
    # For example, with batch_size=10 and 20 expert modules (gate + up for 10 experts):
    # - First batch processes 10 modules (could be gate for experts 0-9, or a mix depending on sorting)
    # - Second batch processes remaining 10 modules
    batch_size: Optional[int] = field(
        default=None,
        metadata={"help": "Number of modules to process in a single batch during MoE quantization. "
                          "Numeric strings are coerced; zero and negatives are rejected."}
    )

    def __post_init__(self):
        self.batch_size = normalize_bypass_batch_size(self.batch_size)


@dataclass
class MoEConfig:
    routing: BaseMoERouting
```

</details>

<!-- workflow:start -->
### Calibrate with MoEQuant

MoEQuant adds two opt-in calibration techniques for supported MoE models. **Expert-Balanced Self-Sampling (EBSS)** generates token sequences from the materialized source model. Its beam search scores prefixes by likelihood and how evenly they use routed experts. **Affinity-Guided Quantization (AGQ)** weights each captured routed-expert row by its router affinity when accumulating the GPTQ Hessian, giving `H = X^T diag(c) X`. Dense projections and shared experts use ordinary GPTQ capture.

| Workflow | Run configuration | Calibration data |
| --- | --- | --- |
| GPTQ with AGQ | `GPTQConfig(moequant=True)` | Supply `CalibrationConfig(dataset=...)`. |
| GPTQ with EBSS and AGQ | `GPTQConfig(moequant=MoEQuantConfig(ebss=True))` | EBSS generates the token rows. |
| GPTQ or AWQ with EBSS | `MoEQuantConfig(agq=False, ebss=True)` as the method config's `moequant` value | EBSS generates the token rows. AWQ requires `agq=False`. |

```python
from gptqmodel import EBSSConfig, GPTQConfig, GPTQModel, MoEQuantConfig

config = GPTQConfig(
    bits=4,
    group_size=128,
    offload_to_disk=False,
    moequant=MoEQuantConfig(ebss=EBSSConfig()),
)
model = GPTQModel.load("Qwen/Qwen3-30B-A3B", quantize_config=config)
model.quantize()
model.save("qwen3-30b-a3b-moequant")
```

For EBSS, load with `offload_to_disk=False` so the source weights are materialized. The source model's forward must expose routed-expert usage and return a KV cache. Call `quantize()` or pass an unbound `CalibrationConfig` with `dataset=None` to customize preparation. A caller-provided dataset or a lazy checkpoint shell raises an error. EBSS runs during `quantize()` and is rejected by `requantize()`.

When candidates have equal beam scores, EBSS keeps the earlier candidate in the flattened beam order. [Tie handling](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/utils/ebss.py)

EBSS advances all retained beams with one single-token forward per step when every cache layer supports `batch_select_indices` or every layer supports `reorder_cache`. The second API covers hybrid attention and recurrent-state caches. Legacy tuple caches and other caches without a supported batch-axis reorder use a separate cache and forward for each retained beam. The search uses the resolved quantization device when memory permits. GPT-QModel can stage the model a decoder layer at a time and restores the original placement after temporary staging. See [device selection and EBSS placement](Memory-Offload-and-Multi-GPU#filter-devices-explicitly) and the [beam search implementation](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/utils/ebss.py).

AGQ requires routed expert inputs with observable top-k indices and weights. It rejects `ExpertsRoutingBypass` and raises if it cannot validate which tokens produced each captured row. The output uses the selected GPTQ or AWQ packing layout, with the calibration settings recorded in `meta.moequant`.

The [config reference](QuantizeConfig-Reference#moequantconfig-and-ebssconfig) lists defaults and option compatibility. See the [implementation guide](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/moequant.md) and the [MoEQuant paper](https://proceedings.mlr.press/v267/chen25aa.html) for the search and affinity objectives.

## Workflow at a glance

![Architecture-specific calibration. Model definitions control media preparation, decoder targets, and expert coverage.](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/multimodal-and-moe-models.svg)

**Reading the diagram:** The lanes are independent calibration concerns, not a required combination. Media support varies by definition; temporary routing changes do not set inference policy.

<details>
<summary>Text version of the workflow</summary>

- **Multimodal input capture:** Select supported inputs → Prepare model inputs → Capture language inputs → Apply decoder plan.
- **Optional MoE coverage:** Choose routing policy → Collect expert inputs → Restore normal routing.

</details>

[Open full-size SVG](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/multimodal-and-moe-models.svg)
<!-- workflow:end -->

## 🔬 Go deeper

The architecture inventory explains targeting and exceptions; it is not an accuracy leaderboard. Keep media preparation, hidden-state replay, and expert scheduling distinct when diagnosing a failure.

### Multimodal concepts

#### Quantized decoder versus dense prerequisites

There are three distinct roles:

| Role | Examples | What happens |
|---|---|---|
| Quantization targets | Decoder Q/K/V/output projections; dense MLP or individual expert projections. | Enumerated by the definition tree, filtered by dynamic exclusions and architecture hooks, then replaced with quantized modules. |
| Decoder passthrough/capture entries | Norms marked `:!`, router gates marked `:!`, parent MoE blocks marked `:?`. | Participate in execution/capture/scaling but are excluded from ordinary quantized weight replacement. |
| Outside the decoder tree | Vision/audio towers, multimodal projector, visual token table, talker, waveform decoder. | Used/materialized when needed; not quantized by the listed language-layer plan. Some adapters explicitly add them to base-module discovery. |

Quantizing `lm_head` and embeddings has separate configuration/implementation paths. Do not infer they are quantized merely because they belong to the language model. Likewise, `modality` is metadata: its enum in `utils/model.py` contains `TEXT="text"`, `IMAGE_TO_TEXT="image_to_text"`, and `VIDEO_TO_TEXT="video_to_text"`, but no audio enum in this revision. An audio-capable definition may inherit the text modality default.

For layer inspection, the two feed-forward projections commonly stored as
`fc1` and `fc2` use runtime leaves `up` and `down` in the Qwen2-VL vision
and Qwen Omni audio towers, InternVL Chat vision tower, CLIP, and RADIO.
Standalone Inkling 2 Mini and Llama 4 vision blocks and the shared log-mel
encoder follow the same naming. For tensor-parallel rules, the ERNIE 4.5 VL
MoE vision config uses `blocks.*.mlp.up` and `blocks.*.mlp.down`, and Muse
Glimmer uses `vision_adapter.up` and `vision_adapter.down`.
[Qwen vision tower](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/_qwen2_vision.py) ·
[RADIO vision tower](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/radio/modeling_radio.py) ·
[ERNIE vision config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/ernie4_5_vl_moe/configuration_ernie4_5_vl_moe.py) ·
[Muse Glimmer config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/muse_glimmer/configuration_muse_glimmer.py)

The bundled Muse Glimmer port applies learned RMSNorm gain to the FP32 normalized activations before rounding back to the input dtype. [Muse Glimmer RMSNorm](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/muse_glimmer/modeling_muse_glimmer.py)

#### Calibration must preserve the modality path

Multimodal calibration converts conversations into both tokens and media tensors, runs towers/projectors to obtain media features, merges them into the language input, and captures inputs at the first decoder layer. Subsequent quantization can replay decoder layers directly using captured hidden states and kwargs. The tower need not be quantized to affect decoder calibration.

During calibration, Muse Glimmer replays each text decoder layer with `attention_mask` and `position_embeddings`. GPT-QModel builds a sliding-window causal mask for local attention and a full causal mask for global attention. It supplies rotary embeddings only for layers that enable RoPE through `layer_rope_theta`. [Muse Glimmer replay](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/muse_glimmer.py) · [Text decoder](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/muse_glimmer/modeling_muse_glimmer.py)

Definitions that set `conversation_calibration = True`, including LLaVA, Gemma 3, and LFM3-VL/Omni, use `BaseQModel.prepare_dataset()` to enter the shared VLM path. For chat batches, `batched_conversations()` wraps raw text as a user message, extracts the conversation from a `messages` row, and then calls the definition's `preprocess_dataset()` hook when supplied. The base batch hook calls Tokenicer's `render_chat()`, which delegates to `processor.apply_chat_template()` with the definition's `chat_template_kwargs` merged into the base options. Models such as Qwen2-VL and Ovis2 render the template as text and pass the media separately to their processors. [Model definition hooks](Model-Definitions-and-Module-Tree#add-a-definition) · [VLM calibration flow](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/vlm-calibration-input-normalization.md)

The shared VLM preparation adapters retain the base text preparation path for pre-tokenized rows: tensors, NumPy arrays, nonempty integer sequences (including NumPy/zero-dimensional tensor IDs), or mappings containing `input_ids` with recognized text-only columns and optional plain row metadata. Extra tokenizer columns such as `token_type_ids` and `labels` do not redirect these mappings into chat rendering; the base path consumes `input_ids`/`attention_mask` and ignores the permitted extras. These rows keep the base batching, concatenation, sort, and minimum-length handling. Non-`None` `input_ids` take precedence over both `text` and `messages`, preserving the caller's existing tokenization rather than applying a chat template again. Source messages/text are processed only when explicit IDs are absent or `None`.

Aria, Fuyu, GIT, and MOSS Transcribe Diarize also accept lists or tuples of processor-prepared batches with `input_ids` and the model's media tensors. You can mix those with pre-batched text rows whose values are all tensors and whose `input_ids` is rank 2. [Prepared row validation](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/_vlm_calibration.py)

`prepare_vlm_calibration_dataset()` owns the input split and option handling. Custom preparers such as InternS1 and OpenVLA also call this helper and supply their own batch hook or row callback. Dedicated adapters such as Qwen3-VL retain the preparation checks described below.

The bundled DeepSeek-VL2 processor raises a `ValueError` for an unknown conversation role. InternS1's tokenizer caches offsets per instance, so repeated model loads can release tokenizers when their owners release them. [DeepSeek-VL2 processor](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/deepseek_vl_v2/processing_deepseek_vl_v2.py) · [InternS1 tokenizer](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/interns1/tokenization_interns1.py)

An `input_ids` mapping may also carry plain metadata: `None`, booleans, numbers, strings, NumPy scalars, or flat lists/tuples of strings. These extras are ignored by text preparation. Names containing media-related components such as `image`, `pixel`, `video`, `audio`, `vision`, `thw`, or `features` are rejected even when their values are strings/scalars. Unknown tensor/array values, numeric sequences, bytes, mappings, and other objects also raise `ValueError` rather than being silently discarded. Checks cover columnar processor output and later rows in a pre-tokenized dataset.

The recognized text columns are `input_ids`, `attention_mask`, `text`, `messages`, `token_type_ids`, `labels`, `special_tokens_mask`, `position_ids`, `offset_mapping`, `overflow_to_sample_mapping`, and `num_truncated_tokens`. For actual multimodal calibration, pass source conversations/media through the model-specific preparation path so its processor builds aligned inputs; precomputed media tensors are not accepted by this shared text splitter.

Single-row and columnar mappings are unpacked before inspecting the first sample, including batched tokenizer `BatchEncoding` and `text`/`messages` columns; mapping key names are not calibration text. Recognized column lengths must agree. Select a dataset split such as `dataset["train"]` instead of passing a `DatasetDict`. Do not mix pre-tokenized rows and conversations in one calibration input; use conversation/media samples for genuine multimodal calibration.

The shared splitter also converts DataFrame-like tables to column mappings. Ragged NumPy object-array token columns and pandas Series columns split into individual rows by position; a non-default Series index does not change sample order. Per-row object-array IDs/masks pass through the same integer-token and mask validation as list inputs. **Qwen3-VL's dedicated adapter rejects a top-level DataFrame or mapping** rather than interpreting its column labels as calibration text; supply an iterable of individual samples for that adapter. These table forms do not bypass the media-field checks above. See [tabular input normalization](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/vlm-calibration-input-normalization.md#container-resolution).

Conversation preparation applies `CalibrationConfig.sort` (`"asc"`, `"desc"`, or `"shuffle"`). During `quantize()`, it drops prepared batches whose `input_ids` width is at most `CalibrationConfig.min_length`, which defaults to `10`. A direct call to the base `prepare_dataset()` with no minimum length leaves conversation batches unfiltered by length. Conversation preparation rejects a non-`None` `CalibrationConfig.concat_size` because concatenating processor-produced tokens would break media alignment. Use pre-tokenized text rows for concatenation. [Shared preparation helpers](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/_vlm_calibration.py)

Intern-S1 asks the processor to pad conversation batches, so prompts of different lengths can use `CalibrationConfig.batch_size` greater than one. Capture uses the processor's `BatchFeature` attention mask to rebuild the masks for each decoder layer type. See the [Intern-S1 processor call](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/interns1.py) and [layer-type replay](Quantization-Lifecycle#stageinputscapture).

### MoE concepts and module handling

A routed MoE layer selects experts using a router; a shared expert may run for every token. Calibration following only normal sparse routing can leave some experts with little or no data. GPT-QModel separates three controls:

| Control | Purpose | Does not mean |
|---|---|---|
| Expert tree/count metadata | Discover and schedule expert projection weights. | Automatically calibrate every expert on every token. |
| `MoEConfig.routing` | Preserve routing, temporarily change top-k, or bypass sparse routing for calibration. | Change the saved model's permanent inference routing policy. |
| `moe_vram_strategy*` | Place whole expert families on a selected device pool. | Set the number of experts per token or a global dataset batch size. |

When the expert implementation is unset, GPT-QModel ports default to `grouped_mm` for model classes that support dynamic expert dispatch and `eager` otherwise. This matches Transformers 5.26. In `glm5_next` and `hy_v4_vl`, both paths apply the configured `swiglu_limit` when combining the gate and up projections. [Dispatch default](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/runtime/model_base.py) · [Expert parity tests](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/tests/test_moe_experts_implementation_parity.py)

When loading `glm_moe_dsa` or `glm5_next`, GPT-QModel initializes each grouped router from the checkpoint's text config. `num_experts_per_tok` sets the number of experts per token, `n_group` sets the number of router groups, and `topk_group` sets how many groups to consider. EXL3 recovery uses that same group policy when selecting router candidates. [GLM MoE DSA router](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/glm_moe_dsa/modeling_glm_moe_dsa.py) · [GLM-5 Next router](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/glm5_next/modeling_glm5_next.py) · [Checkpoint load test](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/tests/test_awq_shared_indexer_replay.py)

In both GLM ports, the checkpoint's `indexer_types` also controls deep sparse attention (DSA). A `"full"` layer selects token positions for each sample. A `"shared"` layer reuses positions from the most recent full indexer in the same decoder pass. [GLM MoE DSA attention](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/glm_moe_dsa/modeling_glm_moe_dsa.py) · [GLM-5 Next attention](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/glm5_next/modeling_glm5_next.py) · [AWQ replay](AWQ#replay-positional-inputs-and-memory)

The bundled GLM5-Next port aligns compressed index groups to sample boundaries when several calibration samples share a row. Each sample's indexed attention selects only keys from that sample. [Packed indexed attention](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/transformers5-model-ports.md#glm5-next-indexed-attention-with-packed-samples)

#### Definition-side expert metadata

MoE definitions declare a config count field (`dynamic_expert_index`), optional per-family count fields (`dynamic_expert_indices`), a `:moe` root, and nested expert `"#"` placeholders. The exported constant is `EXPERT_INDEX_PLACEHOLDER="{expert_index}"`. Expansion produces paths such as `mlp.experts.0.gate`.

Counts are resolved from `text_config`, `thinker_config.text_config`, a matching `ffn_config` count field (converted DBRX), or the root config, in that order. Per-prefix counts permit distinct expert families; the longest matching prefix wins. A present non-scalar count leaves unresolved placeholders as warning/coverage misses and disables model-wide routing override rather than guessing a cardinality. Dense layers and sparse layers can coexist with `layer_modules_strict=False` and optional branches.

For example, Qwen2-MoE declares the routing module as `mlp.router:!` and lists the shared expert gate, shared expert projections, and numbered routed experts separately. Mixtral declares `router:!` under its `mlp|block_sparse_moe` branch and uses `gate|w1`, `up|w3`, and `down|w2` for expert projections. The runtime tree follows the defused shell, and CheckpointSource resolves original checkpoint names. Qwen3-VL MoE and Flint similarly rely on Defuser to expose fused or stacked experts as individual linears. [Qwen2-MoE definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen2_moe.py) · [Mixtral definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mixtral.py)

Do not quantize router gates accidentally: the cited definitions mark those small routing/control projections `:!`. Do not share Hessian capture across routed experts: identical `:in=x` tags are scoped to each expanded expert's own parent, not all experts in a layer.

When bundled expert defusing splits a fused projection bank into numbered experts, it registers the individual projections as `gate`, `up`, and `down`. This also applies to banks with legacy `gate_proj`, `up_proj`, or `down_proj` names. The converted routed forward calls these canonical linears. Expert splitting also supports a partially materialized bank whose first projection is still on `meta`. It uses CPU as the fallback device for materialized projections in that case. Use the runtime paths when matching experts in module plans and quantization overrides. [Expert defusing](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/defusing/modeling/moe_experts_interface.py) · [Converted routed forward](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/loader.py)

LFM2-MoE publishes its fused down-projection bank as `experts.down`. Lazy checkpoint loading reads the corresponding row of that bank for each numbered expert's canonical `down.weight`. [Fused expert checkpoint paths](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/weight_loader/translate.py)

Before defusing, the bundled DeepSeek V3 port registers its fused routed-expert tensors under `mlp.experts.gate_up_proj` and `mlp.experts.down_proj`. Those are the names used in the fused state dict. [DeepSeek V3 expert storage](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/deepseek_v3/modeling_deepseek_v3.py)

Check the definition's runtime targets when `layer_modules_strict=False`, since a stale path can leave routed experts in the source dtype.

| Model type | Runtime targets after Defuser expansion |
|---|---|
| `minimax_m2` | `mlp.experts.{expert_index}.{gate,up,down}`. |
| `minimax` | The `MiniMaxQModel` plan covers full-attention `q`, `k`, `v`, and `out`, Lightning Attention `fused_qkv`, `output_gate`, and `out`, and the `mlp.experts` gate/up/down projections. Expert expansion is limited to `mlp.experts`, preserving the Lightning Attention decay buffers. |
| `granitemoe`, `granitemoehybrid` | `mlp.experts.{expert_index}.{gate,up,down}`. The hybrid definition also retains its separate `shared_experts` targets. |
| `bailing_hybrid` | The Bailing port declares its attention branches, including Ling-2.6-flash's MLA, under `self_attn`. The plan also covers dense `mlp` projections on linear-attention layers and routed expert projections on MoE layers. See [Bailing coverage](Model-Definitions-and-Module-Tree#decoder-leaf-coverage-and-layout-repairs). |
| `afmoe` | `mlp.shared_experts` (plural), routed `mlp.experts`, dense `mlp` projections, and `self_attn.gate`. The router at `mlp.router.gate` remains excluded. |
| `ernie4_5_moe_vl`, `ernie4_5_vl_moe` | Both `mlp.text_moe.experts.{expert_index}` and `mlp.vision_moe.experts.{expert_index}` gate/up/down projections expand from `moe_num_experts`. The plan excludes `mlp.text_moe.router`, `mlp.vision_moe.router`, and the `router.moe_statics` score-correction bias owner under each modality branch. |
| `dbrx_converted` | `ffn.experts.mlp.{expert_index}.{w1,v1,w2}` expands from `ffn_config.moe_num_experts`; attention norms and `ffn.router.layer` remain excluded. |
| `jamba` | `mlp.experts.{expert_index}.{gate,up,down}` expands from `num_experts`. Dense layers use direct `mlp.{gate,up,down}` projections. `mlp.router` remains unquantized. Projection fusion admits attention QKV only. |

When loading released ERNIE 4.5 VL MoE weights, the checkpoint boundary recognizes the text and vision router aliases. The text-router transpose is scoped to layers that own `mlp.text_moe.router.weight`, leaving dense FFN gate weights in their published orientation. [Router conversion](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/ernie4_5_vl_moe/checkpoint.py) · [Checkpoint aliases](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/checkpoint_keys.py)

For native MoE auxiliary load-balancing loss, a 2D attention mask accompanying a cached forward is trimmed to the current query tokens. An all-masked batch produces zero auxiliary loss. [Routing loss](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/router_loss.py)

The native and converted DBRX ports apply the same rule. They use the cache length before the forward to select the current query positions, including with a static cache. [DBRX router mask](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/dbrx_ops.py)

For Qwen2 MoE, AWQ follows the instantiated feed-forward layout in each decoder layer. Configurations with `mlp_only_layers` quantize the dense gate/up/down projections in those layers and the routed and shared expert projections in sparse layers. [Model plan](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen2_moe.py) · [AWQ coverage](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/tests/test_awq_qwen2_moe_quantize.py)

When targeting shared experts in a module plan, use the paths below relative to `model.layers.{layer_index}`. These definitions translate the released `shared_mlp` name to `shared_experts` on load and back to `shared_mlp` on save.

| Model | Shared projections |
| --- | --- |
| [GigaChat 3.5](Supported-Models#gigachat35qmodel) (`gigachat3_5`) | `mlp.shared_experts.{gate,up,down}`. The shared expert sigmoid stays at source precision. |
| Hunyuan V1 MoE (`hunyuan_v1_moe`) | `mlp.shared_experts.{gate,up,down}` |
| MiniMax-Text-01 (`minimax`) | `shared_experts.{gate,up,down}` |
| Granite MoE SWA and Hybrid (`granitemoe_swa`, `granitemoehybrid`) | `shared_experts.{input_linear,output_linear}` when present |

Granite MoE Hybrid explicitly retains its Mamba container parameters (`dt_bias`, `A_log`, `D`), `conv1d`, gated output `norm`, and MoE router in the checkpoint dtype. Its AWQ policy blocks `in_proj` as a source across the convolution/SSM path and disables the post-attention norm fold because the MoE replay boundary omits `shared_experts`; supported projections still quantize. The gated Mamba output norm can safely supply `out_proj`. See [Granite AWQ ownership and folds](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/awq-scaling-groups.md#granitemoehybrid-state-space-path-and-cross-block-consumer).

`granitemoe_swa` exposes packed routed experts as `mlp.experts.{expert_index}.{gate,up,down}` after defusing. `num_local_experts` supplies the expert count. Both `shared_experts.input_linear` and `shared_experts.output_linear` are quantizable. The router, norms, and direct learnable attention sinks remain unquantized. The dense `granite_swa` sibling reuses the Llama projection tree. Both retain per-layer full/sliding-window attention and disable projection fusion (`fusable=None`). See the [definition contracts](Model-Definitions-and-Module-Tree#granite-swa-definitions).

Non-placeholder shared/dense entries in a mixed MoE block are emitted once, not once per routed expert. At run exit, `Quantization coverage` warnings identify quantization specs that matched no layer; partial matches in heterogeneous layers are an informational summary. Resolve zero-match warnings against the installed Transformers/Defuser layout before trusting expert coverage. See [module-resolution diagnostics](Model-Definitions-and-Module-Tree#expert-expansion); matching a module does not prove it received calibration tokens.

#### Hybrid Mamba compatibility

Native Jamba and Zamba use a windowed parallel scan on NVIDIA CUDA for queries of at least 64 tokens with gradients disabled and `use_associative_scan=True` (the default). Short queries, training, and other devices use the sequential recurrence. [Shared Mamba scan](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/mamba_scan.py)

Hybrid models depend on the installed Transformers mixer's callable layout as well as optional Mamba kernels:

| Model | Compatibility behavior |
|---|---|
| `granitemoehybrid` | Quantized Mamba projections use the installed class's `torch_forward` when available, otherwise its original `forward`. Only supported cache/mask arguments are passed to that eager callable, so releases that removed `torch_forward` or `cache_position` do not fail solely on those missing APIs. Repeated patching is guarded. The quantized path still rejects non-`None` `seq_idx` with `NotImplementedError`. |
| `zamba2` | Missing optional selective-state, scan, or causal-convolution symbols disable the legacy fast path with a warning rather than raising `AttributeError` during loading. Legacy mixers use their Torch path when kernels or dense projections are unavailable. Newer mixers lacking `cuda_kernels_forward`/`torch_forward` retain the upstream `forward`, which selects kernels internally. |

The bundled Granite MoE Hybrid port exposes `layer.mamba = None` on full-attention layers. Consumers that inspect mixed attention and Mamba schedules can use the same attribute on every layer. The port applies rotary positional embeddings when the checkpoint config sets `position_embedding_type="rope"`. [Granite MoE Hybrid port](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/granitemoehybrid/modeling_granitemoehybrid.py)

These fallbacks do not qualify every external Transformers/kernel combination. Verify generation and quantization on the installed versions. Source: [Granite hybrid definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/granitemoehybrid.py) and [Zamba2 definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/zamba2.py).

#### MoE definition reference

This table includes definitions that directly declare expert-count metadata or lifecycle hooks. Inherited classes can add further model-type aliases; see the complete `MODEL_MAP` table on the model-definition page.

| Definition | Count field / per-family fields | Lifecycle declaration | Implementation |
|---|---|---|---|
| `AXK2QModel` | `'n_routed_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/axk2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/axk2.py) |
| `AfMoeQModel` | `'num_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/afmoe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/afmoe.py) |
| `BailingMoeQModel` | `'num_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/bailing_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/bailing_moe.py) |
| `CloverMoeQModel` | `'num_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/clover_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/clover_moe.py) |
| `Cohere2MoeQModel` | `'num_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/cohere2_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/cohere2_moe.py) |
| `DbrxConvertedQModel` | `'moe_num_experts'` in `ffn_config` | Inherited / not declared here | [`gptqmodel/models/definitions/dbrx_converted.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/dbrx_converted.py) |
| `DeepSeekOCR2QModel` | `'n_routed_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/deepseek_ocr2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/deepseek_ocr2.py) |
| `DeepSeekV2QModel` | `'n_routed_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/deepseek_v2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/deepseek_v2.py) |
| `DeepSeekV32QModel` | `'n_routed_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/deepseek_v32.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/deepseek_v32.py) |
| `DeepSeekV3QModel` | `'n_routed_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/deepseek_v3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/deepseek_v3.py) |
| `DeepSeekV4QModel` | `'n_routed_experts'` | Inherited / not declared here | [`gptqmodel/models/definitions/deepseek_v4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/deepseek_v4.py) |
| `DeepSeekVLV2QModel` | `'n_routed_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/deepseek_vl_v2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/deepseek_vl_v2.py) |
| `DiffusionGemmaQModel` | `'num_experts'` | Inherited / not declared here | [`gptqmodel/models/definitions/diffusion_gemma.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/diffusion_gemma.py) |
| `Dots1QModel` | `'n_routed_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/dots1.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/dots1.py) |
| `Ernie4_5_MoeQModel` | `'moe_num_experts'` | Inherited / not declared here | [`gptqmodel/models/definitions/ernie4_5_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ernie4_5_moe.py) |
| `Ernie4_5_VLMoeQModel` | `'moe_num_experts'` for text and vision families | Inherited / not declared here | [`gptqmodel/models/definitions/ernie4_5_vl_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ernie4_5_vl_moe.py) |
| `Ernie5_5QModel` | `'experts'` | Inherited / not declared here | [`gptqmodel/models/definitions/ernie5_5.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ernie5_5.py) |
| `FlintQModel` | `'num_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/flint.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/flint.py) |
| `GLM4MoEGPTQ` | `'n_routed_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/glm4_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/glm4_moe.py) |
| `GPTOSSGPTQ` | `'num_local_experts'` | Inherited / not declared here | [`gptqmodel/models/definitions/gpt_oss.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gpt_oss.py) |
| `GigaChat35QModel` | `'n_routed_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/gigachat35.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gigachat35.py) |
| `GigaChat4QModel` | `'n_routed_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/gigachat4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gigachat4.py) |
| `Glm4MoeLiteQModel` | `'n_routed_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/glm4_moe_lite.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/glm4_moe_lite.py) |
| `Glm4vMoeQModel` | `'n_routed_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/glm4v_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/glm4v_moe.py) |
| `Glm5NextQModel` | `'n_routed_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/glm5_next.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/glm5_next.py) |
| `GlmMoeDsaQModel` | `'n_routed_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/glm_moe_dsa.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/glm_moe_dsa.py) |
| `GraniteMoeHybridQModel` | `'num_local_experts'` | Inherited / not declared here | [`gptqmodel/models/definitions/granitemoehybrid.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/granitemoehybrid.py) |
| `GraniteMoeQModel` | `'num_local_experts'` | Inherited / not declared here | [`gptqmodel/models/definitions/granitemoe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/granitemoe.py) |
| `GraniteMoeSWAQModel` | `'num_local_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/granitemoe_swa.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/granitemoe_swa.py) |
| `GrinMoeQModel` | `'num_local_experts'` | `W1W3W2MoELifecycleHooks()` | [`gptqmodel/models/definitions/grinmoe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/grinmoe.py) |
| `HYV3QModel` | `'num_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/hy_v3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/hy_v3.py) |
| `HunYuanMoEV1QModel` | `'num_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/hunyuan_v1_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/hunyuan_v1_moe.py) |
| `HymbaQModel` | Inherited / not declared here | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/hymba.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/hymba.py) |
| `Inkling2LoopQModel` | `'n_routed_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/inkling2_loop.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/inkling2_loop.py) |
| `InklingMMQModel` | `'n_routed_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/inkling.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/inkling.py) |
| `InternS2PreviewQModel` | `'num_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/intern_s2_preview.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/intern_s2_preview.py) |
| `JambaQModel` | `'num_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/jamba.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/jamba.py) |
| `K2HorizonQModel` | `'num_experts'`<br>`{'mlp.experts': 'num_experts', 'self_attn.v_experts': 'mova_num_experts'}` | `K2HorizonMoELifecycleHooks()` | [`gptqmodel/models/definitions/k2_horizon.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/k2_horizon.py) |
| `KimiK25QModel` | `'n_routed_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/kimi_k25.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/kimi_k25.py) |
| `KimiVLQModel` | `'n_routed_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/kimi_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/kimi_vl.py) |
| `KlearQModel` | `'num_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/klear.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/klear.py) |
| `LFM2MoeQModel` | `'num_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/lfm2_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/lfm2_moe.py) |
| `LLaDA2MoeQModel` | `'num_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/llada2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/llada2.py) |
| `LagunaQModel` | `'num_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/laguna.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/laguna.py) |
| `Llama4QModel` | `'num_local_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/llama4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/llama4.py) |
| `LongCatFlashQModel` | `'n_routed_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/longcat_flash.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/longcat_flash.py) |
| `MimoV2QModel` | `'n_routed_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/mimo_v2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mimo_v2.py) |
| `MiniMaxM2GPTQ` | `'num_local_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/minimax_m2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/minimax_m2.py) |
| `MiniMaxQModel` | `'num_local_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/minimax_m2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/minimax_m2.py) |
| `MiniMaxM3VLGPTQ` | `'num_local_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/minimax_m3_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/minimax_m3_vl.py) |
| `MistralLarge4QModel` | `'n_routed_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/mistral_large4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mistral_large4.py) |
| `MixtralQModel` | `'num_local_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/mixtral.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mixtral.py) |
| `NemotronHPuzzleQModel` | `'n_routed_experts'` | Inherited / not declared here | [`gptqmodel/models/definitions/nemotron_h_puzzle.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/nemotron_h_puzzle.py) |
| `OlmoeQModel` | `'num_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/olmoe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/olmoe.py) |
| `Ovis2_6_MoeQModel` | `'num_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/ovis2_6_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ovis2_6_moe.py) |
| `PhiMoEGPTQForCausalLM` | `'num_local_experts'` | `GateUpDownMoELifecycleHooks` | [`gptqmodel/models/definitions/phi3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/phi3.py) |
| `Qwen2MoeQModel` | `'num_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/qwen2_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen2_moe.py) |
| `Qwen3MoeQModel` | `'num_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/qwen3_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3_moe.py) |
| `Qwen3NextGPTQ` | `'num_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/qwen3_next.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3_next.py) |
| `Qwen3OmniMoeGPTQ` | `'num_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/qwen3_omni_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3_omni_moe.py) |
| `Qwen3_5_MoeQModel` | `'num_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/qwen3_5_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3_5_moe.py) |
| `Qwen3_VL_MoeQModel` | `'num_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/qwen3_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3_vl.py) |
| Qwen4-Exp and released Qwen4 MoE definitions | `'num_experts'` | `GateUpDownMoELifecycleHooks()` | [`qwen4_exp.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen4_exp.py) and [`qwen4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen4.py) |
| `Raon1MiniQModel` | `'num_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/raon1_mini.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/raon1_mini.py) |
| `SolarOpen2QModel` | `'n_routed_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/solar_open2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/solar_open2.py) |
| `SolarOpenQModel` | `'n_routed_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/solar_open.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/solar_open.py) |
| `Step3p5QModel` | `'experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/step3p5.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/step3p5.py) |
| `Step3p7QModel` | `'experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/step3p7.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/step3p7.py) |
| `Step5TextQModel` | `'experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/step5.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/step5.py) |
| `Step5VLQModel` | `'experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/step5.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/step5.py) |
| `UnlimitedOCRQModel` | `'n_routed_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/unlimited_ocr.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/unlimited_ocr.py) |
| `Xing4_0QModel` | `'n_routed_experts'` | `GateUpDownMoELifecycleHooks()` | [`gptqmodel/models/definitions/xing4_0.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/xing4_0.py) |

### Architecture coverage and boundaries

The paths below are runtime layer-container paths. Reversed HF conversion rules or explicit path resolvers may accept other checkpoint key prefixes. The MiniCPM-o streaming audio path returns embeddings for every supplied group of audio feature lengths in input order and passes the encoder's key/value cache through Whisper attention across chunks. [MiniCPM-o audio streaming](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/minicpm_o/modeling_minicpmo.py)

| Definition / registered family | Language-layer container | Capture prerequisites and exclusions |
|---|---|---|
| `Apertus1p5QModel` (`apertus1p5`) | `model.language_model.layers` | Loads the published vision encoder's `encoder.down.*` weights into the port's `encoder.stages.*` modules for image calibration. The bundled audio tokenizer rebuilds its derived convolution padding buffers during load. [Definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/apertus.py) · [Audio tokenizer](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/apertus/modeling_wavtokenizer.py) |
| `Qwen2VLQModel`, `Qwen2_5_VLQModel` | `model.language_model.layers` or `language_model.layers` via `BaseQwen2VLGPTQ.extract_layers_node()` | Dense visual tower, embeddings, and rotary modules are materialized for multimodal input capture; no visual-layer quantization tree. |
| `Qwen3_VLQModel`, `Qwen3_VL_MoeQModel` | `model.language_model.layers` or `language_model.layers` via `BaseQwen3VLGPTQ.extract_layers_node()` | Base discovery includes the visual tower. Dense tree skips Q/K norms; MoE tree additionally skips router and expands defused experts. |
| `GlmOCRGPTQ` (`glm_ocr`) | `model.language_model.layers` or `language_model.layers` via `BaseQwen3VLGPTQ` | Inherits Qwen3-VL media preparation and capture. Multimodal processor output must include `mm_token_type_ids` for RoPE. The decoder plan quantizes the fused `mlp.gate_up_proj` and the separate `mlp.down`. The vision tower remains dense. [GLM-OCR definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/glm_ocr.py) |
| [Phi-3 and Phi-3.5 Vision](#phi-3-and-phi-35-vision) | `model.layers` | Quantize the decoder with the CLIP tower and projector kept dense. AWQ skips scale folding. |
| `Phi4MultimodalQModel` (`phi4_multimodal`) | `model.layers` | The decoder plan quantizes the fused `mlp.gate_up_proj` and the separate `mlp.down`. [Phi-4 multimodal definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/native_media_decoders.py) |
| `MiniMaxM3VLGPTQ` (`minimax_m3_vl`) | `model.language_model.layers` | Native MiniMax processor builds image-conditioned batches; batch quantization disabled. Dense and routed MoE decoder projections are quantized, not the vision tower. |
| `Qwen3_5QModel`, `Qwen3_5_MoeQModel` | `model.language_model.layers`; MoE also inherits the Qwen3-VL layout resolver | Hybrid self-attention/linear-attention decoder trees; dense and MoE classes have different preprocessing inheritance. MoE requires processor-produced `mm_token_type_ids` for multimodal batches. Both preserve auxiliary `mtp` tensor prefixes. |
| [Released Qwen4 dense](Supported-Models#qwen4qmodel) and [MoE](Supported-Models#qwen4moeqmodel) | `model.language_model.layers` (multimodal), `model.layers` (text-only) | The published Qwen4-35B-A3B checkpoint uses `qwen4_moe` and loads with its vision tower. The projection quantization plan targets decoder attention and dense or expert feed-forward projections. It preserves the vision tower, sparse attention indexer, hyper-connections, MoE routers, per-layer embeddings, and auxiliary `mtp.*` tensors. AWQ uses plain quantization with no scale folding. [Engram compression](#compress-qwen4-moe-engram-tables) is a separate load option for tagged MoE n-gram tables. |
| [Experimental Qwen4](Supported-Models#qwen4expqmodel) | `model.language_model.layers` (multimodal), `model.layers` ([text-only](Supported-Models#qwen4exptextqmodel)) | The experimental 35B-A3B structural signature selects the text decoder even with an outer `qwen4_exp` type. The plan targets Qwen Sparse Attention, Gated DeltaNet, and shared and routed expert projections, with dense PLE, hyper-connections, router gates, and indexer. |
| [Molmo3](Supported-Models#molmo3qmodel) | `model.language_model.layers` | The local processor accepts text, images, and video. Quantization targets attention and MLP projections in the language decoder. The vision encoder, multimodal adapter, grounding modules, and decoder norms stay dense. AWQ uses plain quantization with no scale folding. |
| `SenseNovaLoopQModel` | `model.language_model.layers` | Bundled Qwen3.5-derived decoder. Repeated visits reuse the same quantized layer. mHC routers remain FP32, `mtp.*` tensors are preserved, and projection fusion is withheld. |
| [`Inkling2LoopQModel` (`inkling2_loop`)](#inkling-2-mini) | `model.language_model.layers` | The processor handles text and images. The vision tower stays dense, and calibration replays every visit to the looped decoder layers. |
| `OvisQModel` (`ovis`) | `llm.model.layers` | Original Ovis uses `visual_tokenizer`, `vte`, a generation-based capture path, and model-specific conversation preprocessing. |
| `Ovis2QModel` (`ovis2`) | `model.language_model.layers` | Bundled image-to-text model. `model.vision_tower` and `model.visual_embeddings_table` remain dense. |
| `Ovis2_5QModel` (`ovis2_5`) | `llm.model.layers` | Bundled `Ovis2_5` model with `preprocess_inputs()`. `visual_tokenizer` and `vte` remain dense. |
| `Ovis2_6_MoeQModel`, `Ovis2_6_NextQModel` | `llm.model.layers` | Inherit Ovis2.5 preprocessing; quantize MoE decoder experts, not vision tokenizer. Next adds optional hybrid linear-attention/shared-expert paths. |
| `InternVLQModel` (`internvl`) | `model.language_model.layers` | Bundled image-text model and processor. `model.vision_tower` and `model.multi_modal_projector` remain dense. Batch quantization is disabled. |
| `InternVLChatQModel` (`internvl_chat`) | `language_model.model.layers` or `language_model.layers` | Bundled `InternVLChatModel` with explicit image patch/token insertion. `vision_model` and `mlp1` remain dense. Batch quantization is disabled. |
| `MLlamaQModel` (`mllama`) | `model.language_model.layers` or `language_model.model.layers` | **Entire `MllamaCrossAttentionDecoderLayer` layers remain dense**. The vision model and projector are outside the decoder plan. |
| `MLlamaTextQModel` (`mllama_text_model`) | `model.layers` | CausalLM text layout; retains architecture skip hooks. |
| `Ernie4_5_VLMoeQModel` (`ernie4_5_moe_vl`, `ernie4_5_vl_moe`) | `model.language_model.layers` | Text and vision routed-expert families expand from `moe_num_experts`. Dense and sparse layers share a non-strict module tree. Dense layers include `mlp.gate`, `mlp.up`, and `mlp.down`. Vision tower, resampler, embeddings, and rotary state are released after input capture, including failed capture. AWQ replay accepts two-dimensional text position IDs and expands them across the three multimodal RoPE axes. [ERNIE 4.5 VL MoE port](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/ernie4_5_vl_moe/modeling_ernie4_5_vl_moe.py) |
| [dots.ocr](Supported-Models#dotsocrqmodel) | `model.layers` | Supply `image_grid_thw` with `pixel_values`. The vision tower stays dense. Batch quantization and conversation calibration are disabled. |
| [Intern-S2-Mobius](Supported-Models#interns2mobiusqmodel) | `model.language_model.layers` or `model.layers` | The processor prepares image and video inputs before decoder capture. Replay selects the expert bank for each routed layer and rebuilds the linear-attention mask for padded inputs. |
| [PaddleOCR-VL](Supported-Models#paddleocrvlqmodel) | `model.layers` | For image calibration, pass conversations or processor rows with `input_ids`, `attention_mask`, `pixel_values` and `image_grid_thw`. The bundled processor handles one conversation at a time. |
| [Kimi-VL A3B-Instruct](Supported-Models#kimivlqmodel) | `language_model.model.layers` | Use one conversation per calibration batch or supply processor rows with `pixel_values` and `image_grid_hws`. The vision tower and modality projector stay dense. |
| [Mistral Large 4](Supported-Models#mistrallarge4qmodel) | `model.language_model.layers` | GPTQ replay carries shared key/value tensors in `kv_state` and the latest indexer selection in `index_state` between layers. The vision tower, indexer and KV projections stay outside the GPTQ plan. |
| [Step-3.7-Flash](Supported-Models#step3p7qmodel) | `model.language_model.layers` | Match each image to one `<im_patch>` placeholder by default. The processor expands local crops before the global image and returns `num_local_patches` to associate crops with images. |
| [Step3-VL-10B](Supported-Models#steproboticsqmodel) | `model.language_model.layers` | For multiple images, keep the processor’s `pixel_values` and optional `patch_pixel_values` and `patch_newline_mask` together in prompt order. |
| [Step-5 Preview VL](Supported-Models#step5vlqmodel) | `model.layers` | Supply `pixel_values` with optional crops or pass precomputed `image_embeds`. The language plan excludes the vision model, modality projector and sparse indexer. |
| `Qwen2AudioGPTQ` (`qwen2_audio`) | `model.language_model.layers` | `model.audio_tower`, `model.multi_modal_projector`, embeddings, and rotary modules remain dense. |
| `Qwen2_5_OmniGPTQ` (`qwen2_5_omni`) | `thinker.model.layers` or `thinker.model.language_model.layers` | Quantization and capture target the thinker. Visual/audio towers, optional talker/token2wav, and speaker data are outside the quantization plan. |
| `Qwen3OmniMoeGPTQ` (`qwen3_omni_moe`) | `thinker.model.layers` or `thinker.model.language_model.layers` | Text-to-waveform loader with image+text conversation calibration; decoder MoE experts quantized, router/QK norms skipped; visual/audio towers and optional speech generators materialized outside that plan. |
| `Gemma3ForConditionalGenerationGPTQ` | `model.language_model.layers` | Vision-language decoder tree, processor-based calibration; batch quantization disabled. `gemma3_text` instead maps to a Llama-derived text definition. |
| `Gemma3nForConditionalGenerationGPTQ` | `model.language_model.layers` | Custom capture/replay handles additional per-layer inputs; non-strict module matching and batch size one. `gemma3n_text` uses `model.layers`. |
| `NemotronOmniQModel` (`nemotronh_nano_omni_reasoning_v3`) | `language_model.model.layers` | Shares Nemotron-H's decoder declaration, including quantizable shared/routed experts and retained router/SSM convolution. Input capture runs the bundled multimodal model's forward. Batch quantization is disabled. |
| `MimoV2QModel` (`mimo_v2`) | `model.layers` | Supports mixed FP8/MXFP4 checkpoint decoding, defused experts, inherited model-forward capture and model-specific replay kwargs; preserves `model.mtp` tensors outside the decoder plan. Its source-decoding utilities are not generic audio preprocessing. |

Both Qwen Omni definitions load their bundled Transformers 5.26 ports. They declare decoder layouts under `thinker.model` and `thinker.model.language_model`. `thinker_text_model()`, `thinker_multimodal_model()` and `thinker_text_prefix()` resolve those parents for the materialize/offload hooks and the pre-head norm.

The bundled Qwen2.5-Omni and Qwen3-Omni conditional-generation models expose the thinker's token embeddings and output head through `get_input_embeddings()`, `set_input_embeddings()`, `get_output_embeddings()`, and `set_output_embeddings()`. [Omni embedding accessors](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/_qwen_omni_generation.py)

Qwen3-Omni's pre-head norm resolves under `thinker.model.language_model.norm` on the nested Transformers layout, with `thinker.model.norm` as the legacy candidate. This lets norm-dependent workflows find the correct layer on either layout. See the [model definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3_omni_moe.py).

For the complete model-type/class mapping, see the registry table in [Model Definitions and Module Tree](Model-Definitions-and-Module-Tree). An architecture registration alone does not establish support for every multimodal calibration path or inference backend.

#### Molmo3 visual grounding

For visual inputs, Molmo3 generation requires cached decoding with one sequence per prompt and no assistant model. Pass `return_dict_in_generate=True` to read the returned `grounding` records, then use the processor's `post_process_grounding()` to decode points and masks. [Generation](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/molmo3/modeling_molmo3.py) · [Processor](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/molmo3/processing_molmo3.py)

#### GLM-OCR, MiniMax-M3 VL, Qwen3-Omni, and Nemotron Omni calibration

Released Qwen3-Omni thinker checkpoints can also load split expert `down_proj` weights into the bundled thinker's fused `mlp.experts.down` parameter. [Qwen3-Omni checkpoint conversion](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/qwen3_omni_moe/base.py)

These four wrappers declare `TEXT` and `IMAGE_TO_TEXT`. Use representative image+text conversations, not text-only calibration as a substitute for image-conditioned decoder activations. `GlmOCRGPTQ` inherits `BaseQwen3VLGPTQ`; image batches require `pixel_values`, `image_grid_thw`, and `mm_token_type_ids`. Keep the processor-produced token-type field for multimodal RoPE.

The MiniMax-M3 VL, Qwen3-Omni, and Nemotron Omni adapters format conversations and call their processors with text and loaded images. Each requires `input_ids`. Image batches require `pixel_values` and either `image_grid_thw` for MiniMax and Qwen3-Omni or `image_grid_hw` for Nemotron Omni. Missing fields and processor failures report the batch index. Their conversation media helpers accept images. Qwen3-Omni passes `videos=None` to its processor.

MiniMax builds `MiniMaxM3VLProcessor` from bundled image/video components and the local tokenizer. Nemotron uses the bundled `NemotronOmniProcessor`. Use `batch_size=1` for both models.

Nemotron runs the bundled model's `forward` for both text-only and image-conditioned input capture. See the [model definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/nemotron_omni.py).

When loading released Nemotron Omni checkpoints, the RADIO vision model restores `vision_model.summary_idxs` from the vision config. The loader omits unused `audio_tower.feature_extractor.*` and `vision_model.input_conditioner.*` entries from the unexpected-key report because the bundled processor handles audio feature extraction and image normalization. [Nemotron Omni port](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/nemotron_h_omni/modeling_nemotron_h_omni.py) · [RADIO initialization](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/radio/modeling_radio.py)

Nemotron Omni now uses the same `NEMOTRON_H_LAYER_MODULES` inventory as Nemotron-H, preventing its routed/shared expert projections from silently remaining in BF16 because they were absent from the plan. The router and SSM convolution are retained with `:!`. For AWQ, dense and expert `up` entries use `:nosrc` because squared ReLU separates them from `down`. The block input norm remains the expert group's scale source. See [decoder coverage](Model-Definitions-and-Module-Tree#decoder-leaf-coverage-and-layout-repairs).

#### Qwen-VL

`Qwen2VLQModel` and `Qwen2_5_VLQModel` inherit `BaseQwen2VLGPTQ` and use bundled models and processors. For the composite models, capture locates the multimodal core, embeds text, computes visual features, replaces image/video placeholder embeddings, prepares multimodal positions and rotary inputs, and calls the first language layer. Standalone `qwen2_vl_text` and `qwen2_5_vl_text` checkpoints use `Qwen2VLTextQModel` and `Qwen2_5_VLTextQModel` with root-level `layers` and plain-text calibration without a multimodal processor. For generation, load the corresponding conditional-generation checkpoint with its trained LM head. [Supported models](Supported-Models#qwen2vltextqmodel)

Saved Qwen2-VL and Qwen2.5-VL GPTQ checkpoints use released checkpoint keys under `model.layers.*`, `visual.*`, and `lm_head.*`, including decoder projection names such as `self_attn.q_proj`. Vision blocks use `attn.qkv` and their variant's MLP names (`fc1`/`fc2` for Qwen2-VL and `gate_proj`/`up_proj`/`down_proj` for Qwen2.5-VL). The save records a `dynamic` exclusion for the dense vision tower so compatible vLLM and SGLang loaders can keep it dense. GPT-QModel also accepts earlier saves with native paths or native leaf names. [Checkpoint mappings and exclusion](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/base_qwen2_vl.py) · [Qwen2-VL overrides](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen2_vl.py)

The native Qwen2-VL, Qwen2.5-VL, and dense Qwen3-VL models use a shared multimodal implementation. Their model forwards accept processed video tensors via `pixel_values_videos` and `video_grid_thw`. When the model computes multimodal positions from `input_ids` and media grids, keep the processor's `mm_token_type_ids`. For Qwen2-VL and Qwen2.5-VL conversation calibration, `process_vision_info()` accepts only `image` and `image_url` items. [Native multimodal forward](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/_qwen2_multimodal.py) · [Qwen2-VL calibration adapter](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/base_qwen2_vl.py)

`BaseQwen3VLGPTQ` adds explicit conversation/processor validation, contextual batch/sample/media errors, and lazy video loading through `qwen_vl_utils.vision_process.fetch_video`. The helper's optional arguments default to `return_video_kwargs=False`, `return_video_metadata=False`, and `image_patch_size=14`.

| Helper call | Actual return contract |
|---|---|
| Default flags, no videos | Image list or `None`. |
| Videos present, or `return_video_metadata=True` | `(images, videos)`; either component can be `None`. |
| `return_video_kwargs=True` | `(images, videos, video_kwargs)`; this branch takes precedence. The kwargs contain `do_sample_frames=False` and, unless metadata is requested, `fps` with the sampled FPS list. |

For conversation calibration, `prepare_dataset()` uses the first positive integer `patch_size` it finds on the processor's `image_processor` or `video_processor`. If neither declares one, the helper uses its default of `14`. When the processor sets `videos_kwargs["return_metadata"]`, the adapter requests metadata and video kwargs, then passes the frame tensors, `video_metadata`, and `do_sample_frames=False` to the processor. This preserves the sampled timestamps and prevents a second sampling pass. Processors such as Mage-VL that use raw video tensors keep the default metadata flags. [Qwen3-VL calibration adapter](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/base_qwen3_vl.py)

Its `prepare_dataset(..., batch_size=1, **kwargs)` accepts an iterable, rejects a single string/mapping and sized empty datasets, and retains the base text path only when every sample is recognized as pretokenized text: tensors, integer token sequences, or dictionaries containing `input_ids` with no keys beyond `input_ids`/`attention_mask`. Other samples take the conversation/processor path. This is not a promise that arbitrary precomputed processor outputs with vision keys are accepted as ready-to-replay examples.

For Qwen3-VL MoE, Defuser exposes fused expert storage as `mlp.experts.{expert_index}.{gate,up,down}` before module-plan traversal. The plan expands experts from `num_experts` and excludes `mlp.router` with `:!`. [Qwen3-VL MoE definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3_vl.py)

In the native Qwen3-VL MoE and Qwen3.5 MoE ports, `text_config.norm_topk_prob` defaults to `true`. The router then renormalizes the selected expert weights to sum to one. A checkpoint that explicitly sets it to `false` keeps the selected probabilities from the full-router softmax. [Qwen3-VL MoE config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/qwen3_vl_moe/configuration_qwen3_vl_moe.py) · [Qwen3.5 MoE config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/qwen3_5_moe/configuration_qwen3_5_moe.py)

#### Qwen3.5: hybrid trees and different preprocessing inheritance

SenseNova-Loop 9B (`model_type="sensenova_loop"`) uses a bundled Qwen3.5-derived model and processor. [Full-forward calibration](Quantization-Lifecycle#stageinputscapture) observes every visit, while quantization writes only one copy per physical decoder layer. The `mhc_attn`/`mhc_ffn` residual routers stay dense FP32 and auxiliary `mtp.*` tensors survive saving. Its `fusable=None` explicitly withholds projection fusion. Like dense Qwen3.5, processor loading is not proof of a Qwen3-VL conversation-calibration path or all-method runtime qualification. See [model support](Supported-Models#sensenovaloopqmodel).

Cached generation uses `DynamicCache`. Each decoder visit has its own cache slot, including when several visits execute the same physical layer. The shared linear-attention layers see the slot for the current visit when they look up recurrent state. See the [SenseNova-Loop cache implementation](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/sensenova_loop/modeling_sensenova_loop.py).

The registry includes `qwen3_5`, `qwen3_5_text`, `qwen3_5_moe`, `qwen3_5_moe_text`, and `zdtaichu5_0` on the [supported Transformers 5.26 ABI](Installation-and-Quickstart).

`Qwen3_5QModel` loads the bundled image-to-text model and processor and inherits `LlamaQModel` dataset preparation. `Qwen3_5_MoeQModel` inherits `BaseQwen3VLGPTQ` conversation and video preparation and sets `require_mm_token_type_ids=True`. Its processor validation requires `pixel_values`/`image_grid_thw` for image batches, `pixel_values_videos`/`video_grid_thw` for video batches, and `mm_token_type_ids` whenever either modality is present.

Both trees include optional `self_attn` and `linear_attn` paths with non-strict matching. Linear-attention `norm`, `conv1d`, `in_proj_b`, and `in_proj_a` stay dense; `in_proj_qkv`, `in_proj_z`, and `out_proj` are candidates for quantization. The MoE tree also skips the router/shared-expert gate and orders shared-expert projections before routed-expert projections. Both classes preserve auxiliary checkpoint tensors under `mtp` using `out_of_model_tensors`.

Placement keeps individual decoder layers and vision blocks intact in the dense and MoE ports. Replay can read the configured layer type from each full- or linear-attention module. The shared gated RMSNorm rounds normalized states to the input dtype before applying the learned scale and SiLU gate. [Dense port](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/qwen3_5/modeling_qwen3_5.py) · [MoE port](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/qwen3_5_moe/modeling_qwen3_5_moe.py) · [Gated RMSNorm](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/qwen_delta.py)

#### Ovis versions are not interchangeable

| Adapter | Distinct implementation behavior |
|---|---|
| Original `ovis.py` | Non-strict layer matching, model-specific text/image preprocessing and labels, and `generate()` to reach the first decoder layer. The loaded instance uses the wrapper's tokenizer and processor. The wrapper preserves the loaded model dtype during generation. |
| `ovis2.py` | Formats conversations with a processor chat template, loads images using `utils/image.py`, and calls the processor with `images=...`, `videos=None`. |
| `ovis2_5.py` | Uses the shared `load_image_from_url()` helper for image URLs. Checkpoints with the `text_config`/`vision_config` layout use the processor's tokenized chat template for calibration. The `llm_config`/`vit_config` layout uses `self.model.preprocess_inputs(messages=..., add_generation_prompt=True)`, casts pixels to the visual tokenizer dtype, and retains `grid_thws`. |
| `ovis2_6_moe.py` | Declares `defuser_module_paths=("llm",)`, expert counts and lifecycle hooks; restores checkpoint-omitted SigLIP2 post-layernorm weight/bias to their default ones/zeros before parent materialization. |
| Ovis2.6 Next | Optional self-attention/linear-attention paths; skips the linear-attention norm, convolution, and `in_proj_ba`; includes routed and shared experts with non-strict matching and a method-specific AWQ tree override. |

The bundled Ovis2 port moves `pixel_values` to the patch convolution's device and dtype before embedding. Lazy loading can rebuild the non-persistent vision `position_ids` buffer from the vision config. [Ovis2 vision embeddings](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/ovis2/modeling_ovis2.py#L43-L60).

For original Ovis (`model_type="ovis"`), pass `multimodal_max_length` to `GPTQModel.load()` to override the checkpoint's limit on the merged image and text sequence. The override works for both dense and quantized checkpoints. When omitted on quantized load, the checkpoint configuration supplies the limit. [Ovis load options](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ovis.py)

Before capturing the first calibration layer, Ovis2.5 rebuilds the visual tokenizer's `VisionRotaryEmbedding` with width `vit_config.hidden_size // vit_config.attention_heads // 2`. The typed config normalizes the checkpoint's `num_attention_heads` field to `attention_heads`. [Ovis2.5 calibration hook](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ovis2_5.py)

#### LLaVA checkpoint layout

For `model_type="llava"`, use a Hugging Face `LlavaForConditionalGeneration` checkpoint such as [llava-hf/llava-1.5-7b-hf](https://huggingface.co/llava-hf/llava-1.5-7b-hf). Original non-HF LLaVA configurations with a causal-LM architecture or legacy `mm_vision_tower` now raise a clear `ValueError` during definition selection instead of failing while building the HF shell. Sharing the `llava` model-type string does not make the layouts interchangeable.

<a id="internvl-native-versus-chat-remote-code"></a>

#### Vision-language ports

Native and standalone SigLIP2 towers resize positional embeddings in chunks of output patch positions. This bounds the temporary interpolation matrix for large image batches or patch grids. The native LFM2-VL port also skips the vision pooling head when extracting the patch features used by its multimodal projector. [SigLIP2 position interpolation](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/siglip2.py) · [Native LFM2-VL vision path](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/lfm2_vl/modeling_lfm2_vl.py)

Native Idefics2 checks that each prompt row has the right number of image placeholders for that row's projected image features. When supplied, `pixel_attention_mask` determines which image slots contain pixels. This lets the processor batch rows with different numbers of real images. [Idefics2 image feature handling](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/idefics2/modeling_idefics2.py)

The native vision configs expose these groups when inspecting or constructing a model config. Checkpoint exports use the original field names.

| Vision tower | Config group and checkpoint fields |
| --- | --- |
| Gemma 4 | `vision_config.patches` groups patch geometry. The standalone vision tower reads the checkpoint's flat `patch_size`, `pooling_kernel_size`, and `position_embedding_size` fields when constructing that group. [Gemma 4 patch fields](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/gemma4_patch_config.py) · [Standalone vision tower](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/gemma4_composite.py) |
| Gemma 4 Unified | `vision_config.patch_embedding` groups `mm_embed_dim` and `mm_posemb_size`. [Unified patch embedding fields](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/gemma4_unified_patch_config.py) |
| Hunyuan | `vision_config.patch_grid` groups `patch_size`, `spatial_merge_size`, `temporal_patch_size`, and `max_image_size`. The learned position grid uses `max_image_size // patch_size` positions per edge. [Hunyuan patch grid](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/hunyuan_patch_grid.py) |
| Qwen2.5-VL, Qwen2.5 Omni, and EXAONE 4.5 | `vision_config.attention_window` groups the pixel `window_size` and `fullatt_block_indexes`. [Windowed vision attention fields](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/qwen_vision_window.py) |

Dense GLM-4V and GLM-4V MoE support [standalone image and video generation](Loading-and-Inference#glm-4v-and-voxtral-prepared-media) with processor-prepared patches and modality IDs. Weight-only conversion keeps the vision tower dense.

Hunyuan-VL's native vision patch merger uses the checkpoint's `vision_config.hidden_act`. Its vision config defaults to `"gelu"` when the field is omitted. [Vision config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/hunyuan_vl/configuration_hunyuan_vl.py) · [Patch merger](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/hunyuan_vl/modeling_hunyuan_vl.py)

In the Transformers-backed port for the original MiniCPM-V and MiniCPM-V 2, the language decoder accepts `input_ids` directly. It looks up IDs in the registered `token_embedding` table and applies the configured `scale_emb`. This fixes the `AttributeError` when callers supplied token IDs without `inputs_embeds`. [MiniCPM-V legacy decoder](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/minicpmv/legacy_decoder.py)

For other standalone routes, see [GOT-OCR2 and DeepSeek-OCR2](Loading-and-Inference#got-ocr2-and-deepseek-ocr2-prepared-images) for document images, [MiniCPM-V 4.6](Loading-and-Inference#minicpm-v-46-prepared-images-and-video) for images and video, and [Qwen2.5-Omni Thinker](Loading-and-Inference#qwen25-omni-thinker-from-prepared-media) for text generation with prepared audio or vision inputs.

[HunyuanOCR and Unlimited-OCR](Loading-and-Inference#hunyuanocr-and-unlimited-ocr-prepared-images) support standalone decoding from prepared image patches or views. When loading a local Unlimited-OCR checkpoint through `GPTQModel.load()`, the bundled processor can read the released legacy `processor_config.json` when `preprocessor_config.json` is absent. [Unlimited-OCR processor loader](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/unlimited_ocr/__init__.py)

Unlimited-OCR loads legacy token embeddings from `model.embed_tokens.weight`, `model.token_embedding.weight`, or `model.language_model.embed_tokens.weight` into `model.language_model.token_embedding.weight`. Export preserves the unused patch embedding under either the legacy `model.vision_model.embeddings.patch_embedding.weight` or canonical `model.vision_tower.vision_encoder.embeddings.patch_embedding.weight` key. [Checkpoint mapping](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/unlimited_ocr/checkpoint.py)

The bundled Unlimited-OCR text config exposes grouped MoE routing through `text_config.expert_selection`. Checkpoint JSON keeps `n_group`, `topk_group`, `num_experts_per_tok`, and `routed_scaling_factor` as flat fields inside `text_config`. [Unlimited-OCR text config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/unlimited_ocr/configuration_unlimited_ocr.py) · [Expert selection fields](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/expert_selection.py)

[DeepSeek-VL2](Loading-and-Inference#deepseek-vl2-prepared-image-tiles) supports standalone text generation from prepared global and local image tiles. Sequential GPTQ accepts unpadded text token IDs or [prepared image rows](GPTQ#calibrate-a-local-checkpoint).

In the bundled DeepSeek-VL2 port, `get_input_embeddings()` on the language decoder returns its registered `token_embedding` module. The multimodal wrapper uses that embedding for text tokens when preparing inputs with or without images. [Language decoder](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/deepseek_vl_v2/modeling_deepseek.py#L469-L481) · [Multimodal wrapper](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/deepseek_vl_v2/modeling_deepseek_vl_v2.py#L171-L224)

See [additional prepared image and video routes](Loading-and-Inference#more-prepared-image-and-video-routes), [legacy Ovis crops](Loading-and-Inference#ovis-1x-and-ovis2-prepared-crops), and [Qwen3-Omni Thinker](Loading-and-Inference#qwen3-omni-thinker-from-prepared-media) for standalone conversion and generation. [LocateAnything and OpenVLA](Loading-and-Inference#locateanything-and-openvla-7b-with-prepared-images) use their own grounding and action outputs.

In the native axial vision configs, rotary width per axis uses the encoder's `embed_dim` when supplied, otherwise `hidden_size`, divided by the attention head count and by two. For Qwen-style video positions, `vision_config.tokens_per_second` defaults to `None` when unspecified. Set it to enable video timing, which scales `second_per_grid_ts` (one second per grid by default). In native Qwen2.5-Omni and Qwen3-Omni, the Thinker takes `spatial_merge_size` from its vision config. The Talker uses its own value and defaults to `2`. [Axial geometry](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/configuration_vision_geometry.py) · [Video positions](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/_qwen2_multimodal.py) · [Omni spatial settings](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/configuration_omni_geometry.py)

| Model type | Calibration and quantization |
| --- | --- |
| `granite_docling` | Use the checkpoint processor for document-image conversations. The text decoder replays the DeepStack visual residuals and uses plain AWQ without scale folding. For the standalone runtime, see [Granite Docling V2 page tiles](Loading-and-Inference#granite-docling-v2-page-tiles). |
| `llava_onevision1_5` | The processor handles image/video conversations and restores saved video-processor settings on reload. Plain AWQ targets the text decoder projections. The [standalone route](Loading-and-Inference#llava-onevision-15-prepared-images-and-video) accepts prepared image and video patches for generation and sequential GPTQ calibration. |
| `hy_v4_vl` | The local processor handles image/video inputs. The sparse decoder plan includes attention, indexer and expert projections. Replay passes the previous layer's top-k indices to the next layer. |

The HY-V4-VL port derives the released vision position grid from `max_image_size // patch_size` and interpolates it to each frame's patch grid. [HY-V4-VL configuration](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/hy_v4_vl/configuration.py) · [Frame embedding](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/hy_v4_vl/modeling.py)

[Granite Docling definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/granite_docling.py) · [LLaVA-OneVision-1.5 port](https://github.com/ModelCloud/GPTQModel/tree/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/llava_onevision1_5) · [HY-V4-VL definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/hy_v4_vl.py)

#### InternVL and InternVL Chat

For [standalone InternVL generation](Loading-and-Inference#internvl-prepared-image-and-video-inputs), convert the language projections with weight-only AWQ GEMM or GPTQ v2 and prepare the tiles and placeholder IDs before submitting each request. Use `internvl` for the Hugging Face layout and `internvl_chat` for the original OpenGVLab layout.

Native `InternVLQModel` uses `processor.apply_chat_template(..., add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")`; its reversed HF mapping translates runtime `model.language_model.*`, vision tower, projector, and head names to released checkpoint names.

For native InternVL, CheckpointSource starts with the wrapper's `tie_word_embeddings` flag and declared tied-weight mapping. The nested decoder's `tie_word_embeddings=False` does not veto a tie to the wrapper's `lm_head`. With a declared tie enabled, an omitted head uses the embedding tensor; a missing source or a separately stored head with different values rules out the tie. The resolved mapping is reused during materialization and offload restoration. Saving retains an independent head and omits only resolved tied duplicates. See [tie resolution](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/utils/tied_weights.py) and [lazy materialization](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/utils/structure.py).

Legacy multimodal checkpoint names also map to runtime names when filling the re-save shell and matching quantized modules in `GPTQModel.load`. For example, Gemma-3 VL and native InternVL can store `language_model.model.layers.*` while the runtime exposes `model.language_model.layers.*`; Qwen2-VL can store `model.layers.*` for that decoder. Gemma-3's bidirectional mapping preserves the complete parameter suffix. The export-shell payload check uses the same conversion before deciding that a destination is missing. See [checkpoint export mapping](Packing-Formats-and-Compatibility#writer-behavior-and-container-files).

`InternVLChatQModel` uses the bundled InternVL model and does its own image tiling/normalization, conversation-history formatting, and `<img>`, `</img>`, `<IMG_CONTEXT>` expansion. Its `_dynamic_preprocess()` defaults are `min_num=1`, `max_num=12`, `image_size=448`, `use_thumbnail=False`; callers select actual sizes/options from the model. `run_input_capture()` sets `img_context_token_id`, builds a generation configuration with `max_new_tokens=1` and `do_sample=False`, and calls the bundled wrapper's `generate(pixel_values=..., input_ids=..., attention_mask=..., generation_config=...)` to reach the decoder. It does not implement a direct local feature-merge/`inputs_embeds` forward. Both InternVL definitions set `support_batch_quantize=False`; increasing the public batch argument does not enable batching there.

If a calibration conversation ends with an assistant response, InternVL-chat retains that final answer in the rendered prompt; a user-final conversation keeps an empty assistant slot. Earlier turns stay in history. This repairs omitted answer tokens without changing the one-conversation-at-a-time capture contract.

For text-only generation with the bundled InternVL Chat model, call `batch_chat(..., pixel_values=None, questions=...)` and omit `num_patches_list`. Each question defaults to zero image patches. With images, supply one patch count per question for a multi-question batch. A single question defaults to the number of rows in `pixel_values`. The call temporarily uses left padding and restores the caller's `tokenizer.padding_side` on return or error. [InternVL Chat port](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/internvl_chat/modeling_internvl_chat.py)

#### Mllama: a deliberate cross-attention exclusion

The Mllama definition states that cross-attention decoder quantization is unsupported. `should_quantize_layer()` detects `MllamaCrossAttentionDecoderLayer` by class name and returns `False`. `should_quantize_module()` resolves a candidate module's owning decoder layer and applies the same decision. Thus cross-attention weights remain dense during quantization **and** quantized checkpoint reconstruction/re-saving; the rest of such a layer is not selectively quantized by the ordinary self-attention tree.

First-layer capture materializes language embeddings/rotary state, constructs language hidden states/positions, and directly calls layer zero, avoiding the multimodal wrapper's mask-building path over meta tensors. This capture implementation is a text-language path; do not infer full vision-conditioned cross-attention calibration support from the model loader's ability to construct the multimodal architecture.

#### Inkling 2 Mini

For packed MXFP8 experts, the Triton CUDA kernel preserves the smallest E8M0 scale, `2^-127`. With FP16 activations, tiles whose scales can push reconstructed weights outside the FP16 range use a wide product and bias reduction from the packed weights before casting the result to FP16. [Packed MXFP8 scale range](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/nvfp4.md#mxfp8-scale-range-in-packed-experts)

`inkling2_loop` uses GPT-QModel's bundled `Inkling2LoopForConditionalGeneration` and processor. Load the checkpoint with `GPTQModel.load()`, which runs the bundled expert conversion. [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)

You can load the original Inkling 2 Mini checkpoint layout directly. The bundled loader maps the text decoder’s released tensor names once at the model root, so you can keep the original keys on disk. [Inkling 2 loop loader](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/inkling2_loop/modeling.py)

The bundled class also supports direct `Inkling2LoopForConditionalGeneration.from_pretrained(path)` with config discovery. When Transformers requests `return_unused_kwargs=True`, `Inkling2LoopConfig.from_pretrained()` preserves the `(config, unused_kwargs)` return and still fills missing expert formats from a local `hf_quant_config.json` in the checkpoint directory or the selected `subfolder`. See the [config loader](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/inkling2_loop/configuration.py).

Calibration sends pre-tokenized text rows and columnar token mappings through the base text path. Text and image-to-text conversations use the checkpoint processor's chat template and pad unequal-length examples in a batch. Conversation calibration honors `CalibrationConfig.sort` and `min_length` and rejects a configured `concat_size`. See the [Inkling 2 Mini definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/inkling2_loop.py).

The plan targets `model.language_model.layers`, including wrapped Q/K/V linears, the gated attention output projections, and routed expert gate/up/down linears. The vision tower, attention and MLP convolutions, message gates, and router are outside the quantized plan. The preserved FP32 router appears as `mlp.router` in each decoder layer's runtime module tree. [Inkling 2 Mini definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/inkling2_loop.py) · [Router precision](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/inkling2_loop/modeling.py#L138-L148)

Calibration runs a full model forward per prepared batch with the KV cache disabled. Replay uses each captured visit to a loop-core layer, including that visit's attention residual bank (`block_states`) and any loop messages. Layers after the loop use the inputs captured after the final pass. Each physical layer is still quantized once. See [looped calibration capture](Quantization-Lifecycle#stageinputscapture).

For a custom Inkling 2 Mini checkpoint, `text_config.loop` groups `loop_layer_index_start`, `loop_layer_index_end`, and `loop_num_passes`. The interval includes its start and excludes its end. The decoder config checks both bounds against the physical depth and residual-block size after resolving the group. Set `loop_num_passes` to a positive integer. Inkling and both Inkling 2 variants also group `swa_num_attention_heads`, `swa_num_key_value_heads`, and `swa_head_dim` under `sliding_attention`. Checkpoint JSON uses the flat fields within the text config. [Inkling 2 loop settings](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/inkling2_loop_config.py) · [Decoder config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/inkling2_loop/configuration.py) · [Sliding projection fields](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/inkling_sliding.py)

When quantizing `lm_head`, calibration uses each batch's final decoder residual bank through the model's `final_input` and final normalization. Replay tracks banks by the original calibration batch index, so interleaved replay still supplies the matching bank for each batch. This custom head path also means G2PTQ uses block-output MSE for the final decoder block. See the [Inkling 2 Mini definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/inkling2_loop.py) and [G2PTQ's final-block objective](GPTQ#enable-g2ptq).

During prompt prefill, the static short convolution discards the right-padded tail before selecting the current chunk. Each token's convolution output depends only on its current and earlier inputs, whether prefill runs in a single pass or in cached chunks. See the [short convolution implementation](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/inkling2_layers.py#L239-L249).

During eager attention, the score matmul releases its repeated keys before FP32 softmax, and value heads expand just before the final matmul. Score intermediates are released as each stage finishes, including the path with an attention sink. See [Inkling eager attention scratch](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/kernel-scratch-lifecycle.md#inkling-eager-attention).

Vision attention keeps token and head axes distinct through rotary positions, per-image attention and output projection. Learned position embeddings follow the same merge-block order as the incoming patches, including on rectangular grids. See the [vision implementation](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/inkling2_loop/vision.py).

Dense expert defusion preserves routing order. Each token's routing weight enters its expert activation before the down projection, and routed contributions accumulate in FP32 before returning to the input dtype. See the [expert implementation](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/inkling2_loop/experts.py).

With `ExpertsRoutingBypass` enabled, the defused experts from the packed NVFP4 and MXFP8 layers each see the full calibration batch. If a selected routed-expert container cannot be enumerated or is empty, calibration warns and falls back to native routing. [MoE lifecycle implementation](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/moe_lifecycle.py)

The released checkpoint stores NVFP4 experts in layers 0–19 and MXFP8 experts in layers 20–23. Quantization splits them into packed per-projection views and materializes a dense BF16 source when the quantizer reads that projection's weight. Fully re-quantized expert layers save per projection and clear the corresponding `text_config.experts_formats` entry. Layers skipped by the plan keep their original packed format. Select whole expert layers when excluding projections through `dynamic`: a mix of re-quantized and original packed experts in the same layer raises `RefusionContractError` instead of writing inconsistent checkpoint metadata. See [packed expert formats and execution](FP8-and-NVFP4#inkling-2-mini-packed-experts) and the [model definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/inkling2_loop.py).

Inkling 2 Small uses the separate `inkling2` definition. Its decoder visits each layer once and retains the block residual path. It shares the Inkling processor and uses generic expert defusion. The Mini loader also reads released dense expert layouts and both published message-query tensor layouts. [Inkling 2 Small definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/inkling2.py) · [Inkling 2 Mini conversion](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/inkling2_loop/conversion.py)

#### Outer-loop state and padded calibration

Native Qwen3-VL uses the same DeepStack residual helper during full forward and calibration replay. For replay, the visual-position mask is moved to the decoder output's device before adding the image residual. [DeepStack replay](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/base_qwen3_vl.py)

During Cohere Compass calibration replay, a layer type with `null` in `rope_parameters` receives `position_embeddings=None`, as in the full-attention layers of its text decoder. [Layer-type replay](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/base.py)

Qwen3-VL (dense/MoE) and Qwen3-Omni capture DeepStack visual masks and embeddings from the text model's outer loop and apply each early-layer visual residual after replay. The definition's `replay_outer_kwargs` declaration keeps these values in the private first-layer replay cache, including `None` on text-only batches. LFM3, LFM3-VL, and LFM3-Omni use the same capture for `attention_mask` and `position_ids`. Cohere Compass retains both plus the DeepStack values and stores 3-D position IDs batch-first. [Outer decoder-stack capture](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/multimodal-calibration.md#outer-decoder-stack-kwargs)

For hybrid Qwen3.5 MoE, calibration replay skips the DeepStack residual hook on `linear_attn` layers, which do not have a `self_attn` layer index. This fixes the `self_attn` attribute error in older builds during layer replay. [DeepStack replay hook](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/base_qwen3_vl.py)

The native Cohere Compass text stack applies the DeepStack residual at visual token positions after each applicable decoder layer, using the same helper in the full forward and during calibration replay. Use a build containing this fix if image calibration raises an attribute error for `_deepstack_process`. Native Cohere attention also forwards the attention kwargs to the KV cache update. [Cohere Compass port](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/cohere_compass/modeling_cohere_compass.py) · [Cohere attention](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/cohere/modeling_cohere.py)

For LocateAnything, first-layer input capture stages the decoder's final norm and rotary embedding alongside the token embeddings, vision tower, and projector. This materializes the needed modules for calibration when the source was loaded lazily or offloaded to disk. [LocateAnything definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/locateanything.py)

For Qwen3-VL conversation calibration, the vision helper uses the processor's configured patch size. When the processor requests video metadata, GPT-QModel forwards the sampled frames, their metadata and the helper's video kwargs so the processor can build timestamps from the original frame selection. [Qwen3-VL calibration](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/base_qwen3_vl.py)

Initial capture leaves `position_ids` unset for models that compute their own multimodal RoPE positions, unless the example supplies them. This lets the model compute temporal, height, and width coordinates from its image/video grid instead of replacing them with a 2-D text sequence. Replay preserves that choice per batch, including when text-only and media rows share a calibration set. [Initial capture positioning](Quantization-Lifecycle#2-calibration-data-ingestion) · [Replay metadata](Quantization-Lifecycle#inputcache-schema)

Gemma-3 retains the full/sliding attention-mask dictionary produced with `token_type_ids`, preserving bidirectional attention inside each image block rather than rebuilding a text-only mask. Qwen-VL and Mllama first-layer capture converts a padded 2-D mask to the model's 4-D form; an all-one mask may remain None. LLaVA, LFM2-VL and SmolVLM processor calls now request padding for unequal-length conversation batches. This does not enable batch quantization on definitions that explicitly disable it.

Qwen2.5-Omni and Qwen3-Omni declare lazy aliases for nested thinker language/visual/audio paths, so Transformers 5.26 port runtime names resolve to checkpoint keys instead of leaving towers or embeddings on META. Text-only `mllama_text_model` is explicitly registered with `MllamaForCausalLM` and uses `model.layers`; that does not remove the multimodal cross-attention exclusion above. See [source replay contract](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/multimodal-calibration.md).

Both families use a [shared checkpoint key map](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/_omni_thinker_layout.py) to map the nested Transformers runtime names back to the source Hugging Face checkpoint layout: `thinker.model.audio_tower.*` / `thinker.model.visual.*` save as `thinker.audio_tower.*` / `thinker.visual.*`, and `thinker.model.language_model.*` saves as `thinker.model.*`. Reload applies the inverse mapping, preserving towers and embeddings across quantize → save → reload. The safetensors loading wrapper raises when non-quantized parameters have no matching checkpoint tensor, allowing loaded tied aliases and declared missing-key exemptions; it no longer silently leaves those parameters in uninitialized storage. See the [Omni key mapping](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/base_qwen2_5_omni.py) and [checkpoint validation](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/utils/model.py).

#### Audio and Omni

The shared log-Mel frontend moves input features to the first convolution's device and dtype. It accepts FP32 processor features when the convolution weights are loaded in BF16 or FP16. [Shared log-Mel frontend](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/log_mel_encoder.py#L35-L44).

On the integrated MiniCPM-o 2.6 model, `set_input_embeddings(value)` replaces the Qwen2 decoder's `llm.model.token_embedding` table. `get_input_embeddings()` returns the replacement, and subsequent text-token lookups use it. [MiniCPM-o embedding accessors](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/minicpm_o/modeling_minicpmo.py#L276-L280) · [MiniCPM-o 2.6 decoder](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/minicpm_o/modeling_minicpmo_26.py#L49-L54)

The bundled Whisper encoder preserves checkpoint-provided positional embeddings, including in MiniCPM-o. It initializes missing encoder positions with sinusoidal embeddings. [Whisper encoder](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/whisper/modeling_whisper.py)

Voxtral Mini 3B and Small 24B support [standalone text generation from prepared audio](Loading-and-Inference#glm-4v-and-voxtral-prepared-media). Weight-only conversion packs text projections and keeps the audio tower and projector in floating point.

GLM-ASR-Nano-2512 supports [standalone transcription from prepared log-Mel segments](Loading-and-Inference#glm-asr-prepared-audio). The feature mask determines how many projected audio frames replace prompt placeholders.

In the bundled GLM-ASR generation path, pass `input_features_mask` with `input_features`. The wrapper forwards the mask on audio prefill, then continues cached text generation without applying the audio mask to text-only decode steps. [Audio generation forward](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/voxtral/modeling_voxtral.py)

The bundled LFM3-Omni audio tokenizer reloads from its saved directory with `LiquidCodecModel.from_pretrained(path)`. It reads `LiquidCodecConfig` automatically when you omit `config`. [Liquid codec](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/lfm3_omni/modeling_liquid_codec.py)

LFM3-Omni-2B supports [standalone text and speech generation](Loading-and-Inference#lfm3-omni-text-and-speech) from prompts conditioned on images, video, or 16 kHz audio. The standalone decoder can emit text tokens and speech codebook frames in the same request.

Apertus 1.5 accepts processor-prepared mono 24 kHz waveforms. Pass `input_values` with `padding_mask`, or `input_features` with `feature_attention_mask`. Both masks use 1 for valid samples and 0 for right padding. Audio rows follow the order of expanded audio placeholders. [Apertus 1.5 audio inputs](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/apertus/modeling_apertus1p5.py)

OmniASR's `omniasr` definition uses its local speech-generation processor for calibration conversations. Its quantization plan targets the language decoder and preserves the audio tower and multimodal projector. For the generative checkpoint, see [standalone OmniASR LLM waveform decoding](Loading-and-Inference#omniasr-llm-waveform-decoding). Encoder and CTC checkpoints use the [local speech task classes](HuggingFace-Integration#local-task-entry-points). [OmniASR definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/omniasr.py)

MOSS Transcribe Diarize supports [standalone decoding from prepared audio](Loading-and-Inference#moss-transcription-and-diarization). The Qwen3 text decoder takes projected Whisper features in recording order.

The Qwen2-Audio and Qwen2.5 Omni `prepare_inputs_for_conversations()` hooks both call `process_audio_info(..., use_audio_in_video=False)`. Pass audio explicitly to include it in calibration. Both hooks render the text prompt and pass decoded waveforms as `audio`. Qwen2.5 Omni also passes images and sets `videos=None`. The bundled Qwen2-Audio forward casts `input_features` to the audio encoder's convolution weight dtype, so processor output in FP32 works with a BF16 or FP16 encoder. [Qwen2-Audio forward](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/qwen2_audio/modeling_qwen2_audio.py)

Qwen2.5 Omni exposes textual `forward()` through `thinker`, uses integer attention masks, and conditionally materializes `talker` and `token2wav`. Pass `generation_mode="text"` to `generate()` for text-only generation, which bypasses the speaker lookup. Speech generation requires an enabled talker and returns text token IDs and a waveform. The quantized checkpoint writer copies `spk_dict.pt` from the source directory when present, and the quantized loader restores the speaker map from that file. For speech generation from older exports missing the file, restore it from the matching source checkpoint before loading. [Qwen2.5 Omni port](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/qwen2_5_omni/modeling_qwen2_5_omni.py)

Qwen3 Omni MoE sets `INPUT_EMBEDDING_EXTRA_ARGS={"return_audio": False}`, uses integer masks, and declares its language MoE tree under `thinker.model.language_model.layers` in the bundled port. Calibration capture calls the full wrapper's `generate(..., return_audio=False)`. The capture-start hook handles optional `talker`/`code2wav` modules and ignores any `spk_dict.pt` in the checkpoint. Its `after_model_load()` retains an `AutoProcessor` for unquantized models so save includes processor/chat-template files. [Qwen3 Omni definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3_omni_moe.py)

For Qwen3 Omni MoE inference, call `generate(..., return_audio=True)` with a speech-enabled checkpoint and one conversation per call. It returns text token IDs and a waveform decoded by `code2wav`. Speaker names come from the checkpoint's `talker_config.speaker_id` mapping. In a multi-turn prompt, speech is generated for the current assistant turn. [Qwen3 Omni generation](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/qwen3_omni_moe/modeling_qwen3_omni_moe.py)

In the bundled Qwen2.5 Omni speech path, omitting `talker_eos_token_id` or passing `None` uses the checkpoint's `talker_config.tts_codec_pad_token_id` and `talker_config.tts_codec_end_token_id` as stop markers. Pass an explicit `talker_eos_token_id` to override them. [Qwen2.5 Omni speech generation](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/qwen2_5_omni/modeling_qwen2_5_omni.py)

Qwen2.5 Omni and Qwen3 Omni MoE group `n_window` and `max_source_positions` under the audio encoder's `audio_window`. A chunk contains up to `2 * n_window` log-Mel frames. The default `n_window` is 100 for Qwen2.5 Omni and 50 for Qwen3 Omni MoE. [Omni audio geometry](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/qwen_omni_audio_window.py)

For Qwen3-Omni, `n_window_infer` sets the spatial audio attention window in log-Mel frames and defaults to 800. With the default `n_window=50`, an attention block covers up to eight 100-frame convolution chunks from one recording. The bundled port and the standalone Thinker use the same block boundaries, including a shorter final block when needed. [Audio encoder config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/qwen3_omni_moe/configuration_qwen3_omni_moe.py) · [Shared attention window calculation](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/log_mel_encoder.py)

Gemma 3n has specialized first-layer positional and per-layer input capture and replay. Its multimodal definition sets `require_load_processor = True` and inherits the base default `conversation_calibration = False`. Install the [`media` extra](Installation-and-Quickstart#optional-extras-exact-names-and-requirements) to load its vision tower. When quantization starts from a lazy checkpoint shell, the loader rebuilds the audio tower and text MLP's non-persistent buffers from their constructor inputs. [Audio tower](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/gemma3n_media.py) · [Text MLP](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/gemma3n_layers.py)

Gemma 3n groups audio attention geometry and logit capping under `audio_config.conformer_attention` and subsampling convolution parameters under `audio_config.subsampling_conv`. Checkpoints use the corresponding flat `conf_*` and `sscp_conv_*` fields. Gemma 4 groups `attention_chunk_size`, `attention_context_left`, and `attention_context_right` under `audio_config.attention_window`. [Gemma 3n audio fields](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/gemma3n_conformer_config.py) · [Gemma 4 audio fields](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/gemma4_window_config.py)

MiniCPM-o 4.5 groups the bundled TTS streaming history, frame rate, and initial text length under `streaming_audio_window`. The defaults are 300 frames, 50 frames per second, and 10 text tokens. The checkpoint uses the flat `streaming_sliding_window_audio_*` fields. The `sliding_recompute` mode still uses the separate `window_size` field, measured in chunks. [MiniCPM-o TTS config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/minicpm_o/configuration_minicpmo.py) · [TTS window selection](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/minicpm_o/modeling_minicpmo.py)

#### Processor files in multimodal exports

GLM-4V (dense and MoE), multimodal Mistral 3, Mllama, Llama 4, Voxtral, and MiniMax M3 VL load their bundled processor through the model definition. Saving a quantized checkpoint writes that processor's files alongside the tokenizer and weights, including the processor configuration needed to reload the export for multimodal inputs. [Checkpoint writer](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/writer.py)

Gemma 4 and Gemma 4 Unified conditional-generation exports copy `processor_config.json` and `preprocessor_config.json` from the source checkpoint when present. For Gemma 4 checkpoints with an audio tower, loading also rebuilds the tower's non-persistent relative-position buffer if it was left on `meta` or altered during model conversion. [Gemma 4 definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gemma4.py) · [Gemma 4 Unified definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gemma4_unified.py)

With `use_bidirectional_attention="vision"`, Gemma 4 allows bidirectional attention within a single image. Calibration replay keeps rebuilt layer masks causal when image boundaries are unavailable, so text tokens cannot attend to future tokens. [Replay masks](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/base.py)

The native Gemma 4 MoE router computes softmax probabilities in FP32 before selecting the top experts. This preserves small differences between routing scores that could round to a tie in lower precision. [Gemma 4 text router](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/gemma4/modeling_gemma4.py)

Gemma 4 calibration disables full-length K/V storage when the model has no K/V-sharing tail. Variants with K/V-sharing layers keep the producer state their replay needs. [Gemma 4 calibration](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gemma4.py)

Older quantized exports and text-only fine-tunes may ship only tokenizer files. If processor loading fails and the checkpoint declares no processor metadata, GPT-QModel can load the quantized checkpoint for text inference. Use an export with its processor files for multimodal inference. [Processor metadata checks](Loading-and-Inference#gptqmodelfrom_quantized)

#### Gemma 3 checkpoint save/load compatibility

`Gemma3ForConditionalGenerationGPTQ` ships dedicated checkpoint hooks that keep saved artifacts round-trippable between GPT-QModel, Hugging Face, and vLLM:

* `checkpoint_key_for_save()`/`checkpoint_key_for_load()` translate between released HF checkpoint names and GPT-QModel's runtime tree through the reversed HF conversion map. Load additionally restores the missing `vision_tower.vision_model.*` hop: HF tensors live under `vision_tower.vision_model.*` while the shell exposes `model.vision_tower.*`.
* `prepare_quantize_config_for_save()` injects `dynamic` exclusions `r"-:vision_tower\..*"` and `r"-:multi_modal_projector\..*"` so a reload without the definition's module tree (for example under vLLM) does not try to interpret dense vision weights as quantized.
* Gemma 3 declares `preprocessor_config.json`, `processor_config.json`, and `tokenizer_config.json` in `checkpoint_auxiliary_files`. The writer copies the files present in the source checkpoint so the saved directory can load standalone.

Its definition sets `conversation_calibration = True`. The shared VLM path accepts conversations and routes pre-tokenized text datasets through the base text preparation described above.

Load-time key remapping handles both single-file and sharded safetensors checkpoints. For a sharded checkpoint it rewrites the index and each affected shard header in a temporary directory while copying tensor payload bytes unchanged, then cleans the temporary files after loading. Legacy language-model keys therefore reach the runtime tree without the malformed regex backreference previously introduced by an overlapping conversion rule; vision remapping and tied-weight restoration still apply.

### Image and audio utilities

#### Images: `gptqmodel/utils/image.py`

```python
def extract_vision_info(conversations: list[dict] | list[list[dict]]) -> list[dict]:
```

Source: [`gptqmodel/utils/image.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/utils/image.py).

```python
def fetch_image(
    ele: dict[str, str | Image.Image],
    image_patch_size: int | None = None,
    *, allow_private_addresses: bool = False,
) -> Image.Image:
```

Source: [`gptqmodel/utils/image.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/utils/image.py).

`extract_vision_info()` accepts one conversation or a list of conversations. It scans list-valued message content and selects dictionaries with image/image_url/video keys or matching type names. It does not decode video, load files, or validate a complete conversation schema. These low-level helpers expect nonempty, structurally valid input; the Qwen3 adapter adds higher-level validation.

| `fetch_image()` input | Behavior |
|---|---|
| PIL `Image.Image` | Return the supplied image object. |
| HTTP(S) string | Download through `load_image_from_url()` (bounded fetch, see below), then decode with PIL. |
| `file://...` | Strip the seven-character prefix and open locally. |
| `data:image...base64,...` | Base64-decode and open a `BytesIO`. |
| Other string | Open as a local path. |
| Unrecognized/unusable input | Raise an error; the explicit unsupported-input path raises `ValueError`. |

`image_patch_size=None` is accepted for call compatibility and discarded. This function does not resize, normalize, tile, or convert to RGB; the processor/adapter owns those operations. A bare `image_url` value is the image source; this helper does not unpack an OpenAI-style `{"url": ...}` value.

Remote image downloads are bounded and diagnosed by `load_image_from_url()` in `utils/image.py`, which `fetch_image()` and the InternS1/Ovis2.5 adapters all route through:

| Bound / behavior | Contract |
|---|---|
| Connect / read timeout | `(5.0, 30.0)` seconds by default; pass a number or `(connect, read)` pair as `timeout`. |
| Wall-clock budget | One `120.0`-second `total_timeout` deadline covers worker startup, DNS, connection/TLS, headers, redirects, body transfer, retries, and backoff. Each network attempt runs in a fresh Python subprocess; an unfinished worker is killed and reaped before an error returns. |
| Download cap | 32 MiB (`max_bytes`), enforced against `Content-Length` and while streaming. |
| Decode cap | 64 Mpx (`max_pixels`), checked from declared dimensions before `Image.load()` allocates, so decompression bombs fail instead of spiking RSS. |
| Retries | At most 3 attempts (`attempts`) with exponential backoff starting at 0.5 s (`backoff_seconds`) within the same deadline. Retryable failures include HTTP 408/425/429/500/502/503/504 and transient connection/body errors. Explicit request timeouts and an exhausted total deadline are terminal; URL/schema errors, other HTTP statuses, oversized bodies, and undecodable bytes are not retried. |
| Failure | `ImageFetchError(RuntimeError)` carrying `.url` (shortened to 200 characters in the message) and `.reason`, so a failed calibration download is diagnosable instead of hanging or surfacing as an opaque PIL error. |

Set `image_fetch_max_bytes` and `image_fetch_max_pixels` in [KernelConfig](QuantizeConfig-Reference#kernel-policy) to override the built-in limits. Both accept positive integers. Explicit `max_bytes` and `max_pixels` arguments take precedence.

Image decoding remains in the caller. The deadline is checked before and after decode, but it does not forcibly interrupt a running Pillow decoder; process teardown can also add a small scheduling/reaping interval beyond the network deadline. Timed-out requests and caller interruptions leave no live fetch child or its sockets. See [remote image fetch bounds](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/remote-image-fetch-bounds.md).

#### Audio: `gptqmodel/utils/audio.py`

```python
def process_audio_info(conversations: list[dict] | list[list[dict]],
                       use_audio_in_video: bool,
                       sample_rate: int=16000,
                       allow_private_addresses: bool=False
                      ):
```

Source: [`gptqmodel/utils/audio.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/utils/audio.py).

| Parameter/content field | Default | Behavior |
|---|---|---|
| `conversations` | Required | Single conversation or batch of conversations. Only list-valued content is inspected. |
| `use_audio_in_video` | Required | Whether video entries are considered as audio sources. |
| `sample_rate` | `16000` | Target rate for file decoding and index rate used for NumPy-array slicing. |
| `audio` / `audio_url` | Required for `type="audio"` | NumPy array, local path, file URL, HTTP(S), or base64 audio data URI. |
| `audio_start`, `audio_end` | `0.0`, `None` | Time offset/end; arrays are sliced using `int(sample_rate * time)`. |
| `video` / `video_url` | Required for video audio extraction | Path/URL with an audio track, checked using PyAV. |
| `video_start`, `video_end` | `0.0`, `None` | Bounds for video audio decoding. |

The result is a list of waveforms or `None` when no audio is found. NumPy inputs with more than one dimension raise `ValueError("Support only mono audio")`; the array path does not resample or infer its original rate, so the caller must supply mono data at the requested rate. Other sources use `librosa.load(sr=sample_rate, offset=..., duration=...)[0]`. Remote sources are first fetched as bounded bytes and materialized in a temporary local file, then decoded with `audioread.ffdec.FFmpegAudioFile`; enabling video audio asserts that an audio stream exists. This helper decodes waveforms, not model-specific mel/features.

Remote image/audio/video fetches accept only HTTP(S), validate the initial URL and every redirect, and block private/loopback destinations unless `allow_private_addresses=True` is explicitly passed. Link-local, multicast, unspecified, and reserved destinations remain rejected even with that opt-in. Images retain the 32 MiB/64 Mi-pixel defaults; media byte loads use a 128 MiB cap. Downloads have bounded connect/read/total timeouts and at most five redirects. PyAV/FFmpeg operate on local materialized input with a restricted protocol whitelist rather than following arbitrary network protocols. Local/data images also receive pixel-limit checks before allocation. These are input-safety bounds, not permission to trust fetched content.

#### Dependencies and hardware constraints

| Component | Verified requirement / constraint |
|---|---|
| Core source revision | `requirements.txt` declares `torch>=2.15.0` and `tokenizers>=0.23.1,<0.24`. Depending on the port and input, install the `media`, `video`, `audio` or `minicpm-o` extras. The bundled expert conversion supports Inkling 2 Mini. [Optional extras](Installation-and-Quickstart#optional-extras-exact-names-and-requirements) |
| Images | The `media` extra supplies `pillow>=13.0.0`. Image handling imports Pillow on demand and raises `ImportError` with an install hint if it is missing. [Image utility](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/utils/image.py) |
| Legacy MiniCPM-V, OpenVLA, and ZDTaichu5 | Vision tower construction requires `timm>=1.0.22`. See [media dependency and compatibility notes](Installation-and-Quickstart#optional-extras-exact-names-and-requirements). |
| HTTP(S) media downloads | GPT-QModel's download worker imports `requests>=2.34.2` from the `media` extra when fetching remote images, audio, or video bytes. If requests is missing, the fetch raises `ImageFetchError` with an install hint. Audio and video decoding may require additional packages. [Shared downloader](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/utils/image.py) |
| Audio files/resampling | `librosa>=0.11.0` is the utility's install hint; a missing library raises `ValueError` when decoding is required. |
| Remote audio | `audioread>=3.1.0` install hint plus the selected audioread FFmpeg backend. |
| Video audio-stream check | `av>=16.0.1` install hint. Qwen2.5 Omni declares all three audio package versions in `require_pkgs`. |
| Qwen3-VL video | Lazy import of `qwen_vl_utils.vision_process.fetch_video`; source suggests `pip install qwen-vl-utils` and does not pin its version here. Image-only preparation does not require this import. |
| Model and processor ports | InternVL Chat and MiMo v2 use package-owned model classes. See [loader selection](HuggingFace-Integration#model-ports-and-checkpoint-python). |
| Accelerator placement | PyTorch CUDA/ROCm paths use `cuda:N` device names. Placement pools must be subsets of visible compute devices; they do not override backend/kernel compatibility. |
| Apple Silicon | These Torch adapter/looper details are not an MLX execution contract. `GPTQModel.quantize_mlx()` is a separate path with a lazy `mlx_lm` import; see [MLX Apple Silicon](MLX-Apple-Silicon). |

### MiMo mixed checkpoint sources

`gptqmodel/utils/mimo.py` is a **weight source decoder**, not an audio/video preprocessing library. It recognizes MiMo v2 configurations combining FP8 and packed MXFP4 storage and reconstructs floating weights for the shell's current operation.

```python
def is_mimo_mixed_source(config: Any) -> bool:
```

Source: [`gptqmodel/utils/mimo.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/utils/mimo.py).

```python
def decode_mxfp4(
    weight: torch.Tensor, scale: torch.Tensor, *, target_dtype: torch.dtype
) -> torch.Tensor:
```

Source: [`gptqmodel/utils/mimo.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/utils/mimo.py).

```python
def decode_mimo_weight(
    config: Any,
    name: str,
    weight: torch.Tensor,
    lookup: Callable[[str], torch.Tensor | None],
    *,
    target_dtype: torch.dtype,
) -> torch.Tensor | None:
```

Source: [`gptqmodel/utils/mimo.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/utils/mimo.py).

| Check / operation | Source contract |
|---|---|
| `is_mimo_mixed_source(config)` | Requires `model_type == "mimo_v2"`, quantization `quant_method == "fp8"`, and `store_dtype == "mxfp4"`. |
| `is_mimo_encoded_weight(config, full_name, tensor)` | Recognizes FP8 E4M3 weights and uint8 expert MXFP4 weights; ignores non-weight names and `model.mtp.*`; validates supported dense dtypes. |
| MXFP4 source | Weight and scale tensors must be uint8 matrices. A packed weight of shape `[out, packed_in]` decodes to `[out, 2 * packed_in]`; logical columns must be divisible by 32 and scales must have shape `[out, logical_in / 32]`. Scale byte 255 is rejected. The dispatcher requires `mxfp4_block_size=32` and loads `<weight_name>_scale`. |
| FP8 source | Companion `<weight_name>_scale_inv` must be an FP32 matrix with finite positive values. `weight_block_size` must contain two positive integers; the scale grid must match the block geometry. |
| Target dtype | `decode_mimo_weight()` accepts only FP16, BF16, or FP32 for recognized encoded weights. This dispatcher owns that validation; the lower-level `decode_mxfp4()` does not independently restrict target dtype to the same list. |
| Fused QKV | Decoder validates configuration-derived Q/K/V geometry and applies scale layout rules rather than treating every fused tensor as an arbitrary dense matrix. |
| Materialization | CheckpointSource invokes the MiMo decoder when copying encoded source tensors into a float shell. The loader requires a checkpoint-backed shell for this source type and rejects ordinary direct CPU fallback. Calibration replay also decodes encoded tensors addressed by canonical names such as `self_attn.fused_qkv` and expert `gate`, `up`, and `down`. |

The `MimoV2QModel` tree supports fused and unfused attention names and dense or MoE MLP alternatives with non-strict matching. It handles vision and audio tensors omitted from the checkpoint. The inherited capture method runs the full model, and `capture_first_layer_input_kwargs()` reads the raw attention mask from the base capture example. Capture also retains full and sliding-window rotary inputs, and replay rebuilds the selected layer's mask and positional kwargs. Dataset preparation follows the inherited path. [MiMo V2 definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mimo_v2.py)

MiMo V2 and V2 Flash accept a `sliding_attention` group for query and KV head counts and independent Q/K and V widths. The flat checkpoint fields are `swa_num_attention_heads`, `swa_num_key_value_heads`, `swa_head_dim`, and `swa_v_head_dim`. The query head count must be divisible by the KV head count, and the Q/K width must be even. [MiMo projection fields](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/mimo_projection.py) · [Native config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/mimo_v2/configuration_mimo_v2.py)

### Bounded native-source calibration and MTP replay

Model definitions and the V4.1 source/replay helpers carry family-specific calibration state. Preserve full causal state and calibration provenance when using these entry points.

| Family / source API | Contract and boundary |
| --- | --- |
| Dots3 Note, `model_type="dots3_note"` | The definition opts into the loader's Defuser pass, which splits stacked routed experts into individual gate/up/down linears with native per-expert names and preserves weighted top-k dispatch. The first decoder layer may be dense. Audio/vision and declared MTP tensors pass through in their native representation. See [Dots3 Note prepared media](Loading-and-Inference#dots3-note-prepared-media) for the standalone route. |
| Kimi K3 / legacy Kimi Linear | The integrated `kimi_k3` and AttnRes/K3 `kimi_linear` definitions raise `NotImplementedError` on `quantize()` because calibration requires `prefix_sum` and `block_residual` continuation at every layer. The [standalone Kimi K3 route](Loading-and-Inference#kimi-k3-text-and-prepared-media) carries this state in its own replay and supports calibrated GPTQ. Native Kimi-Linear without AttnRes uses the [ordinary native definition](Supported-Models#kimilinearnativeqmodel). |
| GLM-5.3 checkpoint MTP envelope | `Glm5NextQModel` explicitly owns `enorm`, `hnorm`, `eh_proj`, and `shared_head.norm` as `:!` leaves on its checkpoint-only MTP layer. These stay in the source representation; their absence from ordinary target layers is permitted by the non-strict tree. |
| DeepSeek V4.1 Flash | The dedicated Flash port reads mapped Engram rows and exposes `forward_spec()` for draft execution. Calibration uses the Flash port's selected-projection path. |

The bundled Kimi K3 eager KDA computes gate and beta values with elementwise operations that keep their results independent of sequence chunk length. This removes the gate-rounding discrepancy between a full CPU prefill and cached chunked prefill. See [eager KDA](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/kimi_k3/eager_kda.py).

For published [DeepSeek V4.1 Flash checkpoints](DeepSeek-V4.1-Flash-Module-Inventory), the dedicated `deepseek_v41` wrapper runs the vision tower and aligner, maps Engram tables for row reads, and exposes explicit dSpark execution. Image patches and grid dimensions are passed on prefill. This loader requires unpadded inputs and provides a selected-projection GPTQ path.

The looper uses `CalibrationConfig.spill_path` for [temporary calibration spill](Memory-Offload-and-Multi-GPU#spill-calibration-layer-inputs-to-disk) on eligible layer captures and replay outputs. Initial capture stays in memory for concurrent module-tree branches and layers with extra positional inputs. See [EXL3 durable recovery](EXL3#durable-capture-recovery-and-projection-checkpoints) for independent capture and projection resume boundaries.

Source contracts:

- [`dots3_note.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/dots3_note.py), [`kimi_k3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/kimi_k3.py), [`kimi_linear.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/kimi_linear.py).
- [`glm5_next.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/glm5_next.py), [`deepseek_v4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/deepseek_v4.py).
- [DeepSeek V4.1 Flash definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/deepseek_v41_flash.py) and [Flash model](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/deepseek_v41_flash/modeling.py).

Bailing MoE shared and routed experts declare `gate:0`, `up:0`, and `down:1`. Down-projection calibration and AWQ scaling follow the quantized gate/up product. [Bailing definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/bailing_moe.py).

### MoE lifecycle internals

`MoELifecycleHooks` in `gptqmodel/models/moe_lifecycle.py` locates declared `:moe` roots and uses the instance's compiled module plan to resolve expert containers. Routed families come from explicit nested `#` placeholders or declared fixed numeric expert indices under a MoE root; non-routed projection families beneath that root identify shared containers. Names such as `experts`, `shared_experts`, and `shared_expert` are examples, not discovery heuristics. Legacy hooks without a plan can explicitly declare container names, and definitions can provide a specialized hook implementation.

AWQ grouping, expert device-placement groups, and replay consumers use declared projection roles and exact expert membership rather than `.expert` substring tests. Renamed projections need explicit role tags when their declared leaf names are not conventional; an unrelated live module does not become an expert because its name looks like one. Inspect `model.module_plan().roles(path)` and `.expert_root(path)` with decoder-relative paths when diagnosing coverage or placement.

When AWQ calibrates with native routing and padded batches, it zeroes padding at the MoE input and drops the resulting all-zero rows from eligible routed captures before counting them toward expert coverage. The filter still applies when a routed subset happens to have as many rows as the batch has kept tokens. This is separate from routing bypass and does not cause unvisited experts to receive data. See [AWQ capture and replay](AWQ#replay-positional-inputs-and-memory) for the row-filter conditions.

| Class / method | Responsibility |
|---|---|
| `MoELifecycleHooks.get_moe_block()` | Default implementation resolves the first tree-reported MoE root by walking its dotted path on the current layer/replica. |
| `get_moe_block_for_subset()` | Default delegates to `get_moe_block()`; specialized implementations can choose a root relevant to the current subset. |
| `get_subset_execution_order()` | Preserve the tree's shared/routed execution order rather than hard-coding shared-first or expert-first. |
| `forward_to_all_experts()` | Extension point for model-specific replay. The base implementation logs that replay is unimplemented and calls the MoE block; it is not an abstract-method guard or an all-expert replay implementation. |
| `ExpertProjectionMoELifecycleHooks` | Configurable gated expert replay using gate/up/down projection names and expert activation. |
| `GateUpDownMoELifecycleHooks` | Projection names `gate`, `up`, `down`. |
| `W1W3W2MoELifecycleHooks` | Projection names `w1`, `w3`, `w2`. |

`ExpertsRoutingBypass` requires a definition with `moe_lifecycle_hooks`. `ModuleLooper` rejects a missing-hook request with `ValueError` during construction, before calibration; its per-forward guard also rejects missing hooks rather than silently using native sparse routing. Use a supported `ExpertsRoutingOverride` or a definition with appropriate lifecycle hooks. With hooks present, `_should_use_moe_lifecycle()` still requires a resolvable MoE block for the subset; a missing block logs a warning and skips lifecycle replay for that subset. A hook declaration alone is not proof that every model layout supports all-expert replay.

For an eligible subset, `MoELifecycleContext` wraps the root `forward` with a call to the lifecycle hook using the subset order and replica information. On exit it restores any prior instance-level `forward` or removes the wrapper to expose the inherited method, then drops its references to the replica. The projection implementation flattens hidden states, resolves the current expert/shared modules, runs needed gate/up projections and expert activation/products, and runs required down projections. It uses full inputs for expert calibration rather than the router's sparse token assignments.

After explicit expert collection, replay pauses normal collection hooks while calling the original routed forward, avoiding double collection and preserving correct layer outputs. If an expert collection hook raises `StopForward`, the implementation propagates that capture stop before the original routed call; it does not promise a complete layer output in this early-stop path. Both forward executors tolerate that empty result: `run_single` already skips such a batch, and the data-parallel `run_parallel` in `looper/forward_executor.py` now mirrors the serial contract instead of raising `RuntimeError: Forward batch returned no output`, so a multi-GPU quantization run that reaches an early-stopping MoE subset no longer crashes. When no expert projection was explicitly replayed, the original forward runs with hooks still active. Replica-relative resolution and thread-local hook pausing matter when forwarding across devices; directly patching an original global module can target the wrong replica.

#### What `ExpertsRoutingBypass.batch_size` actually limits

`stage_subset.py` classifies a subset as MoE when it contains at least `ModuleLooper._moe_subset_threshold`, which is **16** recognized MoE modules in this revision. Only a bypass routing object, positive non-`None` module batch size, and a stage requiring forward execution trigger the deterministic chunk path. It sorts subset module names and slices them into chunks of that size.

This is not an input-example batch size, not a number of experts, not a universal limit for every small MoE, and not a hard total VRAM cap. Other modules, captured inputs, Hessians, replicas, and pending finalizers still consume memory. `normalize_bypass_batch_size()` accepts `None` or a positive int and coerces stripped positive digit strings such as `"2"`. Zero, negative values, bools, floats (including `2.0`), and other strings raise instead of silently disabling batching. The dataclass validates at construction, including tagged config dictionaries; the staged executor revalidates the current attribute so later mutations cannot bypass the guard. Use `None`, not zero, for unchunked execution.

### Pitfalls and troubleshooting

| Symptom / misconception | Check |
|---|---|
| Vision tower weights remain dense | Expected for the decoder-only trees documented here. Check the definition rather than increasing a global bit setting. |
| Mllama cross-attention layers remain dense | Explicit unsupported-quantization boundary; both layer and module hooks enforce it. |
| Raw video rejected on Qwen2/2.5-VL | Its image helper does not load video. Qwen3's video helper is a different implementation with optional `qwen_vl_utils` dependency. |
| Processor/chat-template failure | Correct processor files/version, adapter's expected conversation shape, and exact media placeholder/content format. Tokenizer-only preprocessing is not equivalent. |
| Meta tensor error before decoder capture | Tower, projector, rotary buffer, embedding, or an omitted checkpoint parameter may need architecture-specific materialization. Do not blindly `.to()` a meta shell. |
| Expert receives little calibration data | Normal routing may not visit it. Choose supported bypass or override deliberately; confirm lifecycle hooks are active. |
| `Quantization coverage`: specs matched no layer and were NOT quantized | Check the definition's actual runtime paths after GPT-QModel's bundled expert defusing. A partial-match hybrid summary is different from a zero-match warning. |
| Bypass warning: no hooks/block | Check the definition's `moe_lifecycle_hooks`, `:moe` tree root, Defuser conversion, and expert container names. |
| OOM despite small bypass batch size | It limits modules only in qualifying subsets; inspect tower inputs, captured activations, dense pools, forward replication, and finalizers. |
| Invalid MoE device pool | Pool must be a nonempty normalized subset of visible compute devices. Account for visibility renumbering. |
| Shared-input dedup disabled | Concrete `model_type` must be verified on the definition. Never deduplicate distinct expert parents just because their projection names match. |
| MiMo direct-load failure | Mixed FP8/MXFP4 input requires a checkpoint-backed shell; generic HF CPU loading cannot preserve/interpret the encoded source correctly. |
| Good quantization loss but broken multimodal inference | Validate the saved processor/template and dense tower/projector/skip weights as well as quantized decoder weights. Compare against an unquantized baseline using the exact rendered inputs. |

When a zero-route MoE expert is pruned from a calibrated run, any deferred `AUTO_NF12` source is restored to its original dense representation before the expert is excluded. Otherwise calibration-only `nf12_*` source buffers could survive to export and fail the writer's ownership check. This cleanup preserves the existing coverage/pruning policy; it does not quantize the excluded expert or disable source-compression checks. [Pruned-source handoff](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/looper/stage_subset.py).

AWQ with `fallback=None` also removes uncovered experts from its layer-level module and pending sets. Those experts stay dense and are exported as dynamic exclusions, while covered projections finish AWQ normally. Groups missing a pruned member are skipped rather than folding or quantizing the excluded expert. See [AWQ coverage handling](AWQ#workflow-at-a-glance) and the [coverage contract](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/quantizer-moe.md).

### Source files

* `gptqmodel/models/definitions/base_qwen2_vl.py`, `qwen2_vl.py`, `qwen2_5_vl.py`, `base_qwen3_vl.py`, `qwen3_vl.py` — language trees, multimodal preprocessing, processor validation, video helper, MoE VL expert structure.
* `gptqmodel/models/definitions/qwen3_5.py`, `qwen3_5_moe.py`, `qwen3_5_text.py`, `qwen3_5_moe_text.py` — hybrid dense/MoE trees and distinct preprocessing inheritance.
* `gptqmodel/models/definitions/ovis.py`, `ovis2.py`, `ovis2_5.py`, `ovis2_6_moe.py` — version-specific vision tokenization/materialization and dense/MoE language paths.
* `gptqmodel/models/definitions/internvl.py`, `internvl_chat.py`, `mllama.py` — InternVL ports, Mllama layout variants and cross-attention exclusions.
* `gptqmodel/models/definitions/qwen2_audio.py`, `base_qwen2_5_omni.py`, `qwen2_5_omni.py`, `qwen3_omni_moe.py` — audio/thinker/talker boundaries.
* `gptqmodel/models/definitions/glm_ocr.py`, `minimax_m3_vl.py`, `gemma3.py`, `gemma3n.py`, `nemotron_omni.py`, `mimo_v2.py` — additional multimodal/hybrid calibration, capture, and replay implementations.
* `gptqmodel/utils/image.py`, `gptqmodel/utils/audio.py` — media loading helpers and optional dependencies.
* `gptqmodel/utils/mimo.py`, `gptqmodel/utils/structure.py` — MiMo source decoding and checkpoint-backed materialization.
* `gptqmodel/models/base.py`, `gptqmodel/models/_const.py`, `gptqmodel/models/shared_input.py` — expert expansion, metadata flags, shared-input isolation.
* `gptqmodel/models/moe_lifecycle.py`, `gptqmodel/quantization/config.py` — lifecycle interfaces, routing classes, normalization, placement options.
* `gptqmodel/looper/module_looper.py`, `stage_subset.py`, `weight_only_looper.py` — contexts, pool validation, chunking and device placement.
* `gptqmodel/models/loader.py`, `writer.py`, `auto.py` — architecture dispatch, Defuser/lazy source, saved processor and passthrough tensors.
* `gptqmodel/utils/calibration.py`, `gptqmodel/utils/model.py`, `requirements.txt` — conversation normalization, modality enum, source-version dependencies.

### See also

* [Model Definitions and Module Tree](Model-Definitions-and-Module-Tree)
* [Quantization Lifecycle](Quantization-Lifecycle)
* [QuantizeConfig Reference](QuantizeConfig-Reference)
* [Memory Offload and Multi-GPU](Memory-Offload-and-Multi-GPU)
* [Looper Processors](Looper-Processors)
* [FP8 and NVFP4](FP8-and-NVFP4)
* [Loading and Inference](Loading-and-Inference)
* [HuggingFace Integration](HuggingFace-Integration)
* [Installation and Quickstart](Installation-and-Quickstart)
* [Troubleshooting and FAQ](Troubleshooting-and-FAQ)
