# 🗂️ Supported Models

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [🧭 Choose, use, then inspect](#-choose-use-then-inspect)
- [Index](#index)
- [Choosing a decoder checkpoint](#choosing-a-decoder-checkpoint)
- [`AfMoeQModel`](#afmoeqmodel)
- [`AgnesQModel`](#agnesqmodel)
- [`Apertus1p5QModel`](#apertus1p5qmodel)
- [`Apertus1p5TextQModel`](#apertus1p5textqmodel)
- [`ApertusQModel`](#apertusqmodel)
- [`AXK2QModel`](#axk2qmodel)
- [`BaiChuanQModel`](#baichuanqmodel)
- [`BailingMoeQModel`](#bailingmoeqmodel)
- [`BloomQModel`](#bloomqmodel)
- [`BrumbyQModel`](#brumbyqmodel)
- [`ChatGLMQModel`](#chatglmqmodel)
- [`CloverMoeQModel`](#clovermoeqmodel)
- [`CodeGenQModel`](#codegenqmodel)
- [`Cohere2MoeQModel`](#cohere2moeqmodel)
- [`CohereCompassQModel`](#coherecompassqmodel)
- [`DbrxConvertedQModel`](#dbrxconvertedqmodel)
- [`DbrxQModel`](#dbrxqmodel)
- [`DeciLMQModel`](#decilmqmodel)
- [`DecisionTransformerQModel`](#decisiontransformerqmodel)
- [`DeepSeekOCR2QModel`](#deepseekocr2qmodel)
- [`DeepSeekV2QModel`](#deepseekv2qmodel)
- [`DeepSeekV32QModel`](#deepseekv32qmodel)
- [`DeepSeekV3QModel`](#deepseekv3qmodel)
- [`DeepSeekV4QModel`](#deepseekv4qmodel)
- [`DeepSeekV41FlashQModel`](#deepseekv41flashqmodel)
- [`DeepSeekVLQModel`](#deepseekvlqmodel)
- [`DeepSeekVLV2QModel`](#deepseekvlv2qmodel)
- [`DiffusionGemmaQModel`](#diffusiongemmaqmodel)
- [`DoryQModel`](#doryqmodel)
- [`Dots3NoteQModel`](#dots3noteqmodel)
- [`Dots1QModel`](#dots1qmodel)
- [`DotsOCRQModel`](#dotsocrqmodel)
- [`DreamQModel`](#dreamqmodel)
- [`ErgoQModel`](#ergoqmodel)
- [`Ernie4_5_MoeQModel`](#ernie4_5_moeqmodel)
- [`Ernie4_5_VLMoeQModel`](#ernie4_5_vlmoeqmodel)
- [`Ernie4_5QModel`](#ernie4_5qmodel)
- [`Ernie5_5QModel`](#ernie5_5qmodel)
- [`Exaone4_5QModel`](#exaone4_5qmodel)
- [`Exaone4QModel`](#exaone4qmodel)
- [`ExaoneMoeQModel`](#exaonemoeqmodel)
- [`ExaOneQModel`](#exaoneqmodel)
- [`FalconH1QModel`](#falconh1qmodel)
- [`FalconMambaQModel`](#falconmambaqmodel)
- [`FalconQModel`](#falconqmodel)
- [`FlintQModel`](#flintqmodel)
- [`Gemma2QModel`](#gemma2qmodel)
- [`Gemma3ForConditionalGenerationGPTQ`](#gemma3forconditionalgenerationgptq)
- [`Gemma3nForConditionalGenerationGPTQ`](#gemma3nforconditionalgenerationgptq)
- [`Gemma3nTextQModel`](#gemma3ntextqmodel)
- [`Gemma3QModel`](#gemma3qmodel)
- [`Gemma4ForConditionalGenerationGPTQ`](#gemma4forconditionalgenerationgptq)
- [`Gemma4TextQModel`](#gemma4textqmodel)
- [`Gemma4UnifiedForConditionalGenerationGPTQ`](#gemma4unifiedforconditionalgenerationgptq)
- [`Gemma4UnifiedTextQModel`](#gemma4unifiedtextqmodel)
- [`GLM4MoEGPTQ`](#glm4moegptq)
- [`GigaChat35QModel`](#gigachat35qmodel)
- [`GigaChat4QModel`](#gigachat4qmodel)
- [`Glm4MoeLiteQModel`](#glm4moeliteqmodel)
- [`Glm4vGPTQ`](#glm4vgptq)
- [`Glm4vMoeQModel`](#glm4vmoeqmodel)
- [`Glm4vMoeTextQModel`](#glm4vmoetextqmodel)
- [`Glm5NextQModel`](#glm5nextqmodel)
- [`GlmASRGPTQ`](#glmasrgptq)
- [`GlmMoeDsaQModel`](#glmmoedsaqmodel)
- [`GlmOCRGPTQ`](#glmocrgptq)
- [`GlmQModel`](#glmqmodel)
- [`GPT2QModel`](#gpt2qmodel)
- [`GptBigCodeQModel`](#gptbigcodeqmodel)
- [`GptJQModel`](#gptjqmodel)
- [`GptNeoQModel`](#gptneoqmodel)
- [`GPTNeoXQModel`](#gptneoxqmodel)
- [`GPTOSSGPTQ`](#gptossgptq)
- [`GraniteDoclingQModel`](#granitedoclingqmodel)
- [`GraniteMoeHybridQModel`](#granitemoehybridqmodel)
- [`GraniteMoeQModel`](#granitemoeqmodel)
- [`GraniteMoeSWAQModel`](#granitemoeswaqmodel)
- [`GraniteSWAQModel`](#graniteswaqmodel)
- [`GrinMoeQModel`](#grinmoeqmodel)
- [`HrmTextQModel`](#hrmtextqmodel)
- [`HunYuanDenseV1QModel`](#hunyuandensev1qmodel)
- [`HunYuanMoEV1QModel`](#hunyuanmoev1qmodel)
- [`HunYuanVLQModel`](#hunyuanvlqmodel)
- [`HymbaQModel`](#hymbaqmodel)
- [`HYV3QModel`](#hyv3qmodel)
- [`HYV4VLQModel`](#hyv4vlqmodel)
- [`Inkling2LoopQModel`](#inkling2loopqmodel)
- [`Inkling2QModel`](#inkling2qmodel)
- [`InklingMMQModel`](#inklingmmqmodel)
- [`InstellaQModel`](#instellaqmodel)
- [`InternLM2QModel`](#internlm2qmodel)
- [`InternLM3QModel`](#internlm3qmodel)
- [`InternLMQModel`](#internlmqmodel)
- [`InternS1QModel`](#interns1qmodel)
- [`InternS2MobiusQModel`](#interns2mobiusqmodel)
- [`InternS2PreviewQModel`](#interns2previewqmodel)
- [`InternVLChatQModel`](#internvlchatqmodel)
- [`InternVLQModel`](#internvlqmodel)
- [`IQuestCoderQModel`](#iquestcoderqmodel)
- [`IQuestLoopCoderQModel`](#iquestloopcoderqmodel)
- [`JambaQModel`](#jambaqmodel)
- [`JevQModel`](#jevqmodel)
- [`K2HorizonQModel`](#k2horizonqmodel)
- [`KimiK3QModel`](#kimik3qmodel)
- [`KimiLinearNativeQModel`](#kimilinearnativeqmodel)
- [`KimiLinearQModel`](#kimilinearqmodel)
- [`KimiK25QModel`](#kimik25qmodel)
- [`KimiVLQModel`](#kimivlqmodel)
- [`KlearQModel`](#klearqmodel)
- [`Kolibri1_1QModel`](#kolibri1_1qmodel)
- [`LagunaQModel`](#lagunaqmodel)
- [`LaraMiniQModel`](#laraminiqmodel)
- [`LFM2MoeQModel`](#lfm2moeqmodel)
- [`LFM2QModel`](#lfm2qmodel)
- [`LFM2VLQModel`](#lfm2vlqmodel)
- [`LFM3OmniQModel`](#lfm3omniqmodel)
- [`LFM3QModel`](#lfm3qmodel)
- [`LFM3VLQModel`](#lfm3vlqmodel)
- [`LLaDA2MoeQModel`](#llada2moeqmodel)
- [`Llama4QModel`](#llama4qmodel)
- [`Llama4TextQModel`](#llama4textqmodel)
- [`LlamaQModel`](#llamaqmodel)
- [`LlavaOnevision15QModel`](#llavaonevision15qmodel)
- [`LlavaQModel`](#llavaqmodel)
- [`LlavaQwen2QModel`](#llavaqwen2qmodel)
- [`LocateAnythingQModel`](#locateanythingqmodel)
- [`LongCatFlashQModel`](#longcatflashqmodel)
- [`MageVLQModel`](#magevlqmodel)
- [`MimoQModel`](#mimoqmodel)
- [`MimoV2FlashQModel`](#mimov2flashqmodel)
- [`MimoV2QModel`](#mimov2qmodel)
- [`MiniCPM5MoeQModel`](#minicpm5moeqmodel)
- [`MiniCpm3QModel`](#minicpm3qmodel)
- [`MiniCPMGPTQ`](#minicpmgptq)
- [`MiniCPMOQModel`](#minicpmoqmodel)
- [`MiniCPMSALAQModel`](#minicpmsalaqmodel)
- [`MiniCPMV4_6QModel`](#minicpmv4_6qmodel)
- [`MiniCPMVQModel`](#minicpmvqmodel)
- [`MiniMaxM2GPTQ`](#minimaxm2gptq)
- [`MiniMaxQModel`](#minimaxqmodel)
- [`MiniMaxM3VLGPTQ`](#minimaxm3vlgptq)
- [`Ministral3GPTQ`](#ministral3gptq)
- [`Mistral3GPTQ`](#mistral3gptq)
- [`MistralLarge4QModel`](#mistrallarge4qmodel)
- [`MixtralQModel`](#mixtralqmodel)
- [`MLlamaQModel`](#mllamaqmodel)
- [`MLlamaTextQModel`](#mllamatextqmodel)
- [`MobileLLMQModel`](#mobilellmqmodel)
- [`ModernBertDecoderQModel`](#modernbertdecoderqmodel)
- [`Molmo3QModel`](#molmo3qmodel)
- [`MossQModel`](#mossqmodel)
- [`MptQModel`](#mptqmodel)
- [`MuseGlimmerQModel`](#museglimmerqmodel)
- [`NanbeigeQModel`](#nanbeigeqmodel)
- [`NemotronHPuzzleQModel`](#nemotronhpuzzleqmodel)
- [`NemotronHQModel`](#nemotronhqmodel)
- [`NemotronLabsDiffusionQModel`](#nemotronlabsdiffusionqmodel)
- [`NemotronOmniQModel`](#nemotronomniqmodel)
- [`NemotronParseQModel`](#nemotronparseqmodel)
- [`Olmo2QModel`](#olmo2qmodel)
- [`Olmo3QModel`](#olmo3qmodel)
- [`OlmoHybridQModel`](#olmohybridqmodel)
- [`OlmoeQModel`](#olmoeqmodel)
- [`OmniASRQModel`](#omniasrqmodel)
- [`OpenVLAQModel`](#openvlaqmodel)
- [`OptQModel`](#optqmodel)
- [`OuroQModel`](#ouroqmodel)
- [`Ovis2_5QModel`](#ovis2_5qmodel)
- [`Ovis2_6_MoeQModel`](#ovis2_6_moeqmodel)
- [`Ovis2_6_NextQModel`](#ovis2_6_nextqmodel)
- [`Ovis2QModel`](#ovis2qmodel)
- [`OvisQModel`](#ovisqmodel)
- [`PanguAlphaQModel`](#pangualphaqmodel)
- [`PaddleOCRVLQModel`](#paddleocrvlqmodel)
- [`Param2MoeQModel`](#param2moeqmodel)
- [`Phi3QModel`](#phi3qmodel)
- [`Phi3VQModel`](#phi3vqmodel)
- [`Phi3SmallQModel`](#phi3smallqmodel)
- [`Phi4MMGPTQ`](#phi4mmgptq)
- [`PhiMoEGPTQForCausalLM`](#phimoegptqforcausallm)
- [`PhiQModel`](#phiqmodel)
- [`Plamo3QModel`](#plamo3qmodel)
- [`Qwen2_5_OmniGPTQ`](#qwen2_5_omnigptq)
- [`Qwen2_5_VLQModel`](#qwen2_5_vlqmodel)
- [`Qwen2_5_VLTextQModel`](#qwen2_5_vltextqmodel)
- [`Qwen2AudioGPTQ`](#qwen2audiogptq)
- [`Qwen2MoeQModel`](#qwen2moeqmodel)
- [`Qwen2QModel`](#qwen2qmodel)
- [`Qwen2VLQModel`](#qwen2vlqmodel)
- [`Qwen2VLTextQModel`](#qwen2vltextqmodel)
- [`Qwen3_5_MoeQModel`](#qwen3_5_moeqmodel)
- [`Qwen3_5_MoeTextQModel`](#qwen3_5_moetextqmodel)
- [`Qwen3_5QModel`](#qwen3_5qmodel)
- [`Qwen3_5TextQModel`](#qwen3_5textqmodel)
- [`Qwen3_VL_MoeQModel`](#qwen3_vl_moeqmodel)
- [`Qwen3_VLQModel`](#qwen3_vlqmodel)
- [`Qwen3MoeQModel`](#qwen3moeqmodel)
- [`Qwen3NextGPTQ`](#qwen3nextgptq)
- [`Qwen3OmniMoeGPTQ`](#qwen3omnimoegptq)
- [`Qwen3QModel`](#qwen3qmodel)
- [`Qwen4ExpQModel`](#qwen4expqmodel)
- [`Qwen4ExpTextQModel`](#qwen4exptextqmodel)
- [`Qwen4MoeQModel`](#qwen4moeqmodel)
- [`Qwen4MoeTextQModel`](#qwen4moetextqmodel)
- [`Qwen4QModel`](#qwen4qmodel)
- [`Qwen4TextQModel`](#qwen4textqmodel)
- [`QwenDriveQModel`](#qwendriveqmodel)
- [`QwenQModel`](#qwenqmodel)
- [`Raon1MiniQModel`](#raon1miniqmodel)
- [`RicursiveQModel`](#ricursiveqmodel)
- [`RwgQModel`](#rwgqmodel)
- [`SarvamMLAQModel`](#sarvammlaqmodel)
- [`SarvamMoEQModel`](#sarvammoeqmodel)
- [`SDARQModel`](#sdarqmodel)
- [`SenseNovaLoopQModel`](#sensenovaloopqmodel)
- [`SmolVLMQModel`](#smolvlmqmodel)
- [`SolarOpen2QModel`](#solaropen2qmodel)
- [`SolarOpenQModel`](#solaropenqmodel)
- [`Spark2_5QModel`](#spark2_5qmodel)
- [`Starcoder2QModel`](#starcoder2qmodel)
- [`Step3p5QModel`](#step3p5qmodel)
- [`Step3p7QModel`](#step3p7qmodel)
- [`Step5TextQModel`](#step5textqmodel)
- [`Step5VLQModel`](#step5vlqmodel)
- [`StepRoboticsQModel`](#steproboticsqmodel)
- [`TeleChat2QModel`](#telechat2qmodel)
- [`UnlimitedOCRQModel`](#unlimitedocrqmodel)
- [`VoxtralGPTQ`](#voxtralgptq)
- [`Xing4_0QModel`](#xing4_0qmodel)
- [`XverseQModel`](#xverseqmodel)
- [`Zamba2QModel`](#zamba2qmodel)
- [`ZambaQModel`](#zambaqmodel)
- [`ZDTaichu5QModel`](#zdtaichu5qmodel)

</details>
<!-- navigation:end -->

<a id="supported-models"></a>

Find the model definition that matches your checkpoint **before** choosing a quantizer. This page is for users checking architecture coverage and contributors locating the wrapper that owns a model's loading and quantization rules.

## 🧭 Choose, use, then inspect

| Your task | Read now | Go deeper |
| --- | --- | --- |
| Check a model | Find its exact `config.json` `model_type` in the [index](#index) | Open the definition's source and constraints |
| Choose a compatible recipe | [Method and dtype guide](Choosing-a-Method-and-Dtype) | [Backends](Inference-Backends) · [Multimodal/MoE](Multimodal-and-MoE-Models) |
| Add missing coverage | [Developer Guide](Developer-Guide) | [Module-plan requirements](Module-Plan-Guide) |

**Support has layers:** registry lookup, successful loading, quantization method, packed layout, and runtime hardware each have their own gates. A listed definition is not proof of every combination or measured quality/speed. The reference below states its source baseline; check the [target revision's registry](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/auto.py) for version-sensitive choices.

**Declaration excerpts are not runnable programs.** The `class Foo(Base):` listings below identify class signatures; text fences intentionally distinguish them from complete Python examples. Do not paste them into a script as class implementations.

**Next:** find your definition below, then use the [Quickstart](Installation-and-Quickstart) or [Loading and Inference](Loading-and-Inference).

> Source baseline: revision [`5fe758129`](https://github.com/ModelCloud/GPTQModel/tree/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5) of `ModelCloud/GPTQModel` (main declares version 8.0.0).

GPT-QModel resolves a checkpoint's `config.json` `model_type` string to a `BaseQModel` definition through the `MODEL_MAP` registry in [`gptqmodel/models/auto.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/auto.py). Kimi-Linear and Qwen4 selection also read the checkpoint config. Lookup is case-insensitive, including legacy `RefinedWeb`/`RefinedWebModel` spellings. This page lists supported definitions: registry presence does not imply that every model supports the ordinary quantization looper. Creator, official base weights where listed, summaries, and declaration excerpts are drawn from [`gptqmodel/models/definitions/`](https://github.com/ModelCloud/GPTQModel/tree/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions).

**Tags used below:** `MoE` = mixture-of-experts architecture; `dynamic experts` = expert count read from each checkpoint's config (`dynamic_expert_index`); `multimodal` = vision/audio/omni checkpoint.

For WavTokenizer, PI0.5, Beam token classification, JEV decision scores, and standalone OmniASR speech encoders or CTC, see the [local task entry points](HuggingFace-Integration#local-task-entry-points).

The native Beam token classifier uses `classifier_dropout`, then `hidden_dropout`, then `0.1` when both fields are unset. `token_classification_bias` defaults to `true`. [Beam config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/beam/configuration.py)

The bundled model ports run without a separate Transformers installation, including [Cohere Compass](#coherecompassqmodel) and [GLM-5 Next](#glm5nextqmodel). See [Transformers and model ports](Installation-and-Quickstart#transformers-and-model-ports).

For local INT4 conversion and inference with the standalone wheel, check the [standalone PyTorch decoder registry](Loading-and-Inference#standalone-4-bit-inference) and the input requirements for [Aria](Loading-and-Inference#aria-text-and-images) and [causal X-MOD](Loading-and-Inference#x-mod-language-selection).

For model types shared by encoder and decoder checkpoints, check the required architecture and inputs in [Choosing a decoder checkpoint](#choosing-a-decoder-checkpoint).

Load [ZONOS3-Small](Multimodal-and-MoE-Models#zonos3-small-speech-and-text-inference) directly with `Zonos3Small` for floating-point transcription, audio captioning, chat and speech synthesis outside the quantization registry.

The [YuE2 audio codec](Multimodal-and-MoE-Models#yue2-audio-codec), [ZAC-1 speech encoder](Multimodal-and-MoE-Models#zac-1-speech-encoder) and [decoder](Multimodal-and-MoE-Models#zac-1-speech-decoder), and [ZONOS3-Mini speech generator](Multimodal-and-MoE-Models#zonos3-mini-speech-generation) run in floating point outside the quantization registry. Load them directly with `YuE2VAE`, `ZacEncoder`, `ZacDecoder`, and `Zonos3Mini`, respectively.

## Index

| `arcee` | [`ArceeQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/decoder_variants.py) | — | — |
| `aria` | [`AriaQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/aria.py) | — | — |
| `aria_text` | [`AriaTextQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/aria_text.py) | — | — |
| `axk1` | [`AXK1QModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/decoder_variants.py) | — | — |
| `bamba` | [`BambaQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/bamba.py) | — | — |
| `bart` | [`BartQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/seq_decoders.py) | — | — |
| `beam` | [`BeamQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/beam.py) | — | — |
| `bert` | [`BertDecoderQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/bert_decoders.py) | — | — |
| `bert-generation` | [`BertGenerationQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/bert_decoders.py) | — | — |
| `big_bird` | [`BigBirdDecoderQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/bert_decoders.py) | — | — |
| `bigbird_pegasus` | [`BigBirdPegasusQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/seq_decoders.py) | — | — |
| `biogpt` | [`BioGptQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/biogpt.py) | — | — |
| `bitnet` | [`BitNetQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/differential.py) | — | — |
| `blenderbot` | [`BlenderbotQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/seq_decoders.py) | — | — |
| `blenderbot-small` | [`BlenderbotSmallQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/seq_decoders.py) | — | — |
| `blt` | [`BltQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/blt.py) | — | — |
| `camembert` | [`CamembertDecoderQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/bert_decoders.py) | — | — |
| `cohere_compass_text` | [`CohereCompassTextQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/text_backbones.py) | — | — |
| `cpmant` | [`CpmAntQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/cpmant.py) | — | — |
| `ctrl` | [`CTRLQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ctrl.py) | — | — |
| `cwm` | [`CwmQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/cwm.py) | — | — |
| `data2vec-text` | [`Data2VecTextDecoderQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/bert_decoders.py) | — | — |
| `diffllama` | [`DiffLlamaQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/differential.py) | — | — |
| `doge` | [`DogeQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/doge.py) | — | — |
| `dots3_note_text` | [`Dots3NoteTextQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/text_backbones.py) | — | — |
| `electra` | [`ElectraDecoderQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/bert_decoders.py) | — | — |
| `Emu3`, `emu3_text_model` | [`Emu3DecoderQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/emu3.py) | — | — |
| `ernie` | [`ErnieDecoderQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/bert_decoders.py) | — | — |
| `exaone_moe` | [`ExaoneMoeQModel`](#exaonemoeqmodel) | LG AI Research | [`LGAI-EXAONE/K-EXAONE-236B-A23B`](https://huggingface.co/LGAI-EXAONE/K-EXAONE-236B-A23B) |
| `flex_olmo` | [`FlexOlmoQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/flex_olmo.py) | — | — |
| `fuyu` | [`FuyuQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/fuyu.py) | — | — |
| `git` | [`GitQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/git.py) | — | — |
| `got_ocr2` | [`GotOcr2QModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/native_media_decoders.py) | — | — |
| `gpt_neox_japanese` | [`GPTNeoXJapaneseQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gpt_neox_japanese.py) | — | — |
| `granitemoeshared` | [`GraniteMoeSharedQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/granitemoeshared.py) | — | — |
| `hy_v4` | [`HYV4QModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/hy_v4.py) | — | — |
| `hyperclovax` | [`HyperCLOVAXQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/decoder_variants.py) | — | — |
| `inkling2_loop_text` | [`Inkling2LoopTextQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/text_backbones.py) | — | — |
| `inkling2_text` | [`Inkling2TextQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/text_backbones.py) | — | — |
| `inkling_text` | [`InklingTextQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/text_backbones.py) | — | — |
| `jais2` | [`Jais2QModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/jais2.py) | — | — |
| `jetmoe` | [`JetMoeQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/jetmoe.py) | — | — |
| `kolibri1` | [`Kolibri1QModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/decoder_variants.py) | — | — |
| `mamba` | [`MambaQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mamba_ssm.py) | — | — |
| `mamba2` | [`Mamba2QModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mamba_ssm.py) | — | — |
| `marian` | [`MarianQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/seq_decoders.py) | — | — |
| `mbart` | [`MBartQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/seq_decoders.py) | — | — |
| `megatron-bert` | [`MegatronBertDecoderQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/bert_decoders.py) | — | — |
| `mellum` | [`MellumQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mellum.py) | — | — |
| `minimax_m3_vl_text` | [`MiniMaxM3VLTextQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/text_backbones.py) | — | — |
| `ministral` | [`MinistralQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/decoder_variants.py) | — | — |
| `model_type` key(s) | Definition class | Creator | Base weights (Hugging Face) |
|---|---|---|---|
| `afmoe` | [`AfMoeQModel`](#afmoeqmodel) | Arcee AI | [Trinity Nano Preview](https://huggingface.co/arcee-ai/Trinity-Nano-Preview), [Trinity Mini](https://huggingface.co/arcee-ai/Trinity-Mini), [Trinity Large Preview](https://huggingface.co/arcee-ai/Trinity-Large-Preview) |
| `agnes` | [`AgnesQModel`](#agnesqmodel) | Agnes AI | [`Agnes-AI/Agnes-2.5-Flash-Base`](https://huggingface.co/Agnes-AI/Agnes-2.5-Flash-Base), [`Agnes-AI/Agnes-3.0-Flash`](https://huggingface.co/Agnes-AI/Agnes-3.0-Flash) |
| `apertus1p5` | [`Apertus1p5QModel`](#apertus1p5qmodel) | Swiss AI Initiative (EPFL/ETH) | [`swiss-ai/Apertus-8B-Instruct-2509`](https://huggingface.co/swiss-ai/Apertus-8B-Instruct-2509), [`swiss-ai/Apertus-70B-Instruct-2509`](https://huggingface.co/swiss-ai/Apertus-70B-Instruct-2509) |
| `apertus1p5_text` | [`Apertus1p5TextQModel`](#apertus1p5textqmodel) | Swiss AI Initiative (EPFL/ETH) | [`swiss-ai/Apertus-8B-Instruct-2509`](https://huggingface.co/swiss-ai/Apertus-8B-Instruct-2509), [`swiss-ai/Apertus-70B-Instruct-2509`](https://huggingface.co/swiss-ai/Apertus-70B-Instruct-2509) |
| `apertus` | [`ApertusQModel`](#apertusqmodel) | Swiss AI Initiative (EPFL/ETH) | [`swiss-ai/Apertus-8B-Instruct-2509`](https://huggingface.co/swiss-ai/Apertus-8B-Instruct-2509), [`swiss-ai/Apertus-70B-Instruct-2509`](https://huggingface.co/swiss-ai/Apertus-70B-Instruct-2509) |
| `axk2` | [`AXK2QModel`](#axk2qmodel) | SK Telecom (A.X) | [`skt/A.X-K2`](https://huggingface.co/skt/A.X-K2) |
| `baichuan` | [`BaiChuanQModel`](#baichuanqmodel) | Baichuan | [`baichuan-inc/Baichuan2-13B-Chat`](https://huggingface.co/baichuan-inc/Baichuan2-13B-Chat) |
| `bailing_moe`, `bailing_hybrid` | [`BailingMoeQModel`](#bailingmoeqmodel) | inclusionAI (Ant Group) | [`inclusionAI/Ling-2.6-flash`](https://huggingface.co/inclusionAI/Ling-2.6-flash) |
| `bloom` | [`BloomQModel`](#bloomqmodel) | BigScience | [`bigscience/bloom`](https://huggingface.co/bigscience/bloom) |
| `brumby` | [`BrumbyQModel`](#brumbyqmodel) | Manifest AI | [`manifestai/Brumby-14B-Base`](https://huggingface.co/manifestai/Brumby-14B-Base), [`manifestai/Brumby-4B-Base`](https://huggingface.co/manifestai/Brumby-4B-Base) |
| `chatglm` | [`ChatGLMQModel`](#chatglmqmodel) | Zhipu AI / THUDM | [`THUDM/chatglm3-6b`](https://huggingface.co/THUDM/chatglm3-6b), [`THUDM/glm-4-9b`](https://huggingface.co/THUDM/glm-4-9b) |
| `clover_moe` | [`CloverMoeQModel`](#clovermoeqmodel) | Diffuspace | [`Diffuspace/Clover-35B-A3B-Preview`](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview) |
| `codegen` | [`CodeGenQModel`](#codegenqmodel) | Salesforce | [`Salesforce/codegen-2B-multi`](https://huggingface.co/Salesforce/codegen-2B-multi) |
| `cohere2_moe` | [`Cohere2MoeQModel`](#cohere2moeqmodel) | Cohere | [`CohereLabs/c4ai-command-a-03-2025`](https://huggingface.co/CohereLabs/c4ai-command-a-03-2025), [`CohereLabs/command-a-vision-07-2025`](https://huggingface.co/CohereLabs/command-a-vision-07-2025) |
| `cohere_asr_v2` | [`CohereAsrV2QModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/cohere_asr_v2.py) | Cohere | — |
| `cohere_compass` | [`CohereCompassQModel`](#coherecompassqmodel) | Cohere | — |
| `dbrx_converted` | [`DbrxConvertedQModel`](#dbrxconvertedqmodel) | Databricks | [`alpindale/dbrx-instruct`](https://huggingface.co/alpindale/dbrx-instruct) |
| `dbrx` | [`DbrxQModel`](#dbrxqmodel) | Databricks | [`alpindale/dbrx-instruct`](https://huggingface.co/alpindale/dbrx-instruct) |
| `deci`, `nemotron-nas` | [`DeciLMQModel`](#decilmqmodel) | Deci / NVIDIA | [`Deci/DeciLM-7B`](https://huggingface.co/Deci/DeciLM-7B), [`Deci/DeciLM-6b-instruct`](https://huggingface.co/Deci/DeciLM-6b-instruct), [`nvidia/Llama-3_1-Nemotron-Ultra-253B-v1`](https://huggingface.co/nvidia/Llama-3_1-Nemotron-Ultra-253B-v1) |
| `decision_transformer` | [`DecisionTransformerQModel`](#decisiontransformerqmodel) | — | — |
| `deepseek_ocr2` | [`DeepSeekOCR2QModel`](#deepseekocr2qmodel) | DeepSeek | [`deepseek-ai/DeepSeek-OCR-2`](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2) |
| `deepseek_v2` | [`DeepSeekV2QModel`](#deepseekv2qmodel) | DeepSeek | [`deepseek-ai/DeepSeek-V2`](https://huggingface.co/deepseek-ai/DeepSeek-V2), [`deepseek-ai/DeepSeek-V2-Lite`](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite) |
| `deepseek_v32` | [`DeepSeekV32QModel`](#deepseekv32qmodel) | DeepSeek | [`deepseek-ai/DeepSeek-V3.2-Exp`](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp) |
| `kimi_k2`, `deepseek_v3` | [`DeepSeekV3QModel`](#deepseekv3qmodel) | DeepSeek | [`deepseek-ai/DeepSeek-V3-0324`](https://huggingface.co/deepseek-ai/DeepSeek-V3-0324), [`deepseek-ai/DeepSeek-V3.1`](https://huggingface.co/deepseek-ai/DeepSeek-V3.1) |
| `deepseek_v4` | [`DeepSeekV4QModel`](#deepseekv4qmodel) | DeepSeek | [`deepseek-ai/DeepSeek-V4-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash), [`deepseek-ai/DeepSeek-V4-Pro`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) |
| `deepseek_v41` | [`DeepSeekV41FlashQModel`](#deepseekv41flashqmodel) | DeepSeek | [`deepseek-ai/DeepSeek-V4.1-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash), [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) |
| `deepseek_vl` | [`DeepSeekVLQModel`](#deepseekvlqmodel) | DeepSeek | [`deepseek-ai/deepseek-vl-1.3b-base`](https://huggingface.co/deepseek-ai/deepseek-vl-1.3b-base) |
| `deepseek_vl_v2` | [`DeepSeekVLV2QModel`](#deepseekvlv2qmodel) | DeepSeek | [`deepseek-ai/deepseek-vl2`](https://huggingface.co/deepseek-ai/deepseek-vl2) |
| `diffusion_gemma` | [`DiffusionGemmaQModel`](#diffusiongemmaqmodel) | Google DeepMind | [`google/diffusiongemma-26B-A4B-it`](https://huggingface.co/google/diffusiongemma-26B-A4B-it) |
| `dots1` | [`Dots1QModel`](#dots1qmodel) | dots studio (Xiaohongshu) | [`dots-studio/dots.llm1.base`](https://huggingface.co/dots-studio/dots.llm1.base), [`rednote-hilab/dots.llm1.inst`](https://huggingface.co/rednote-hilab/dots.llm1.inst) |
| `dory` | [`DoryQModel`](#doryqmodel) | — | — |
| `dots3_note` | [`Dots3NoteQModel`](#dots3noteqmodel) | — | — |
| `dots_ocr` | [`DotsOCRQModel`](#dotsocrqmodel) | dots-studio | [`dots-studio/dots.ocr`](https://huggingface.co/dots-studio/dots.ocr) |
| `dream` | [`DreamQModel`](#dreamqmodel) | Dream team (HKU / Huawei Noah) | [`Dream-org/Dream-v0-Instruct-7B`](https://huggingface.co/Dream-org/Dream-v0-Instruct-7B) |
| `ergo` | [`ErgoQModel`](#ergoqmodel) | — | — |
| `ernie4_5_moe` | [`Ernie4_5_MoeQModel`](#ernie4_5_moeqmodel) | Baidu | [`baidu/ERNIE-4.5-21B-A3B-PT`](https://huggingface.co/baidu/ERNIE-4.5-21B-A3B-PT) |
| `ernie4_5_moe_vl`, `ernie4_5_vl_moe` | [`Ernie4_5_VLMoeQModel`](#ernie4_5_vlmoeqmodel) | Baidu | [`baidu/ERNIE-4.5-VL-28B-A3B-PT`](https://huggingface.co/baidu/ERNIE-4.5-VL-28B-A3B-PT) |
| `ernie4_5` | [`Ernie4_5QModel`](#ernie4_5qmodel) | Baidu | [`baidu/ERNIE-4.5-0.3B-Base-PT`](https://huggingface.co/baidu/ERNIE-4.5-0.3B-Base-PT) |
| `ernie5_5_moe` | [`Ernie5_5QModel`](#ernie5_5qmodel) | Baidu | [`baidu/ERNIE-5.5-Flash-Preview`](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview) |
| `exaone4_5` | [`Exaone4_5QModel`](#exaone4_5qmodel) | LG AI Research | [`LGAI-EXAONE/EXAONE-4.5-33B`](https://huggingface.co/LGAI-EXAONE/EXAONE-4.5-33B) |
| `exaone4`, `exaone4_5_text` | [`Exaone4QModel`](#exaone4qmodel) | LG AI Research | [`LGAI-EXAONE/EXAONE-4.0-32B`](https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-32B) |
| `exaone` | [`ExaOneQModel`](#exaoneqmodel) | LG AI Research | [`LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct`](https://huggingface.co/LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct) |
| `falcon_h1` | [`FalconH1QModel`](#falconh1qmodel) | Technology Innovation Institute (TII) | [`tiiuae/falcon-h1-7b-base`](https://huggingface.co/tiiuae/falcon-h1-7b-base) |
| `falcon_mamba` | [`FalconMambaQModel`](#falconmambaqmodel) | Technology Innovation Institute (TII) | [`tiiuae/falcon-mamba-7b`](https://huggingface.co/tiiuae/falcon-mamba-7b) |
| `falcon` | [`FalconQModel`](#falconqmodel) | Technology Innovation Institute (TII) | [`tiiuae/falcon-40b`](https://huggingface.co/tiiuae/falcon-40b) |
| `flint` | [`FlintQModel`](#flintqmodel) | RecursiveSI | [`RecursiveSI/flint`](https://huggingface.co/RecursiveSI/flint) |
| `gemma2` | [`Gemma2QModel`](#gemma2qmodel) | Google | [`google/gemma-2-27b-it`](https://huggingface.co/google/gemma-2-27b-it) |
| `gemma3` | [`Gemma3ForConditionalGenerationGPTQ`](#gemma3forconditionalgenerationgptq) | Google | [`google/gemma-3-27b-it`](https://huggingface.co/google/gemma-3-27b-it) |
| `gemma3n` | [`Gemma3nForConditionalGenerationGPTQ`](#gemma3nforconditionalgenerationgptq) | Google | [`google/gemma-3n-E4B-it`](https://huggingface.co/google/gemma-3n-E4B-it) |
| `gemma3n_text` | [`Gemma3nTextQModel`](#gemma3ntextqmodel) | Google | [`google/gemma-3n-E4B-it`](https://huggingface.co/google/gemma-3n-E4B-it) |
| `gemma3_text` | [`Gemma3QModel`](#gemma3qmodel) | Google | [`google/gemma-3-27b-it`](https://huggingface.co/google/gemma-3-27b-it) |
| `gemma4` | [`Gemma4ForConditionalGenerationGPTQ`](#gemma4forconditionalgenerationgptq) | Google | [`google/gemma-4-e2b-it`](https://huggingface.co/google/gemma-4-e2b-it) |
| `gemma4_assistant` | [`Gemma4AssistantQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gemma4_assistant.py) | Google | — |
| `gemma4_text` | [`Gemma4TextQModel`](#gemma4textqmodel) | Google | [`google/gemma-4-e2b-it`](https://huggingface.co/google/gemma-4-e2b-it) |
| `gemma4_unified` | [`Gemma4UnifiedForConditionalGenerationGPTQ`](#gemma4unifiedforconditionalgenerationgptq) | Google | [`google/gemma-4-e4b-it`](https://huggingface.co/google/gemma-4-e4b-it) |
| `gemma4_unified_assistant` | [`Gemma4UnifiedAssistantQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gemma4_assistant.py) | Google | — |
| `gemma4_unified_text` | [`Gemma4UnifiedTextQModel`](#gemma4unifiedtextqmodel) | Google | [`google/gemma-4-e4b-it`](https://huggingface.co/google/gemma-4-e4b-it) |
| `glm4_moe` | [`GLM4MoEGPTQ`](#glm4moegptq) | Z.ai (Zhipu) | [`zai-org/GLM-4.5-Air`](https://huggingface.co/zai-org/GLM-4.5-Air), [`zai-org/GLM-4.7-Flash`](https://huggingface.co/zai-org/GLM-4.7-Flash) |
| `glm4_moe_lite` | [`Glm4MoeLiteQModel`](#glm4moeliteqmodel) | Z.ai (Zhipu) | [`zai-org/GLM-4.5-Air`](https://huggingface.co/zai-org/GLM-4.5-Air) |
| `glm4v` | [`Glm4vGPTQ`](#glm4vgptq) | Z.ai (Zhipu) | [`zai-org/GLM-4.6V-Flash`](https://huggingface.co/zai-org/GLM-4.6V-Flash) |
| `glm4v_moe` | [`Glm4vMoeQModel`](#glm4vmoeqmodel) | Z.ai (Zhipu) | [`zai-org/GLM-4.5V`](https://huggingface.co/zai-org/GLM-4.5V) |
| `glm4v_moe_text` | [`Glm4vMoeTextQModel`](#glm4vmoetextqmodel) | Z.ai (Zhipu) | [`zai-org/GLM-4.5V`](https://huggingface.co/zai-org/GLM-4.5V) |
| `glm5_next` | [`Glm5NextQModel`](#glm5nextqmodel) | Z.ai (Zhipu) | [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) |
| `glmasr` | [`GlmASRGPTQ`](#glmasrgptq) | Z.ai (Zhipu) | [`zai-org/GLM-ASR-Nano-2512`](https://huggingface.co/zai-org/GLM-ASR-Nano-2512) |
| `glm_moe_dsa` | [`GlmMoeDsaQModel`](#glmmoedsaqmodel) | Z.ai (Zhipu) | [`zai-org/GLM-4.7-Flash`](https://huggingface.co/zai-org/GLM-4.7-Flash) |
| `glm_ocr` | [`GlmOCRGPTQ`](#glmocrgptq) | Z.ai (Zhipu) | [`zai-org/GLM-OCR`](https://huggingface.co/zai-org/GLM-OCR) |
| `gigachat3_5` | [`GigaChat35QModel`](#gigachat35qmodel) | ai-sage | [`ai-sage/GigaChat3.5-432B-A28B`](https://huggingface.co/ai-sage/GigaChat3.5-432B-A28B) |
| `gigachat4` | [`GigaChat4QModel`](#gigachat4qmodel) | ai-sage | [`ai-sage/GigaChat4-37B-A4B`](https://huggingface.co/ai-sage/GigaChat4-37B-A4B) |
| `glm`, `glm4` | [`GlmQModel`](#glmqmodel) | Zhipu AI | [`THUDM/glm-4-9b`](https://huggingface.co/THUDM/glm-4-9b) |
| `gpt2` | [`GPT2QModel`](#gpt2qmodel) | OpenAI | [`openai-community/gpt2`](https://huggingface.co/openai-community/gpt2) |
| `gpt-sw3` | [`GPT2QModel`](#gpt2qmodel) | — | — |
| `gpt_bigcode` | [`GptBigCodeQModel`](#gptbigcodeqmodel) | BigCode | [`bigcode/starcoder`](https://huggingface.co/bigcode/starcoder) |
| `gptj` | [`GptJQModel`](#gptjqmodel) | EleutherAI | [`EleutherAI/gpt-j-6b`](https://huggingface.co/EleutherAI/gpt-j-6b) |
| `gpt_neo` | [`GptNeoQModel`](#gptneoqmodel) | EleutherAI | [`EleutherAI/gpt-neo-1.3B`](https://huggingface.co/EleutherAI/gpt-neo-1.3B) |
| `gpt_neox` | [`GPTNeoXQModel`](#gptneoxqmodel) | EleutherAI | [`EleutherAI/gpt-neox-20b`](https://huggingface.co/EleutherAI/gpt-neox-20b), [`EleutherAI/pythia-12b`](https://huggingface.co/EleutherAI/pythia-12b) |
| `gpt_oss` | [`GPTOSSGPTQ`](#gptossgptq) | OpenAI | [`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b) |
| `granite_docling` | [`GraniteDoclingQModel`](#granitedoclingqmodel) | — | — |
| `granitemoehybrid` | [`GraniteMoeHybridQModel`](#granitemoehybridqmodel) | IBM | [`ibm-granite/granite-4.0-h-small`](https://huggingface.co/ibm-granite/granite-4.0-h-small), [`ibm-granite/granite-4.0-tiny-preview`](https://huggingface.co/ibm-granite/granite-4.0-tiny-preview) |
| `granitemoe` | [`GraniteMoeQModel`](#granitemoeqmodel) | IBM | [`ibm-granite/granite-3.0-1b-a400m-instruct`](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-instruct) |
| `granitemoe_swa` | [`GraniteMoeSWAQModel`](#granitemoeswaqmodel) | IBM | [`ibm-granite/granite-swash-3b-a600m`](https://huggingface.co/ibm-granite/granite-swash-3b-a600m) |
| `granite_swa` | [`GraniteSWAQModel`](#graniteswaqmodel) | IBM | [`ibm-granite/granite-swash-2b`](https://huggingface.co/ibm-granite/granite-swash-2b) |
| `grinmoe` | [`GrinMoeQModel`](#grinmoeqmodel) | Microsoft | [`microsoft/Phi-3.5-MoE-instruct`](https://huggingface.co/microsoft/Phi-3.5-MoE-instruct) |
| `hrm_text` | [`HrmTextQModel`](#hrmtextqmodel) | Sapient Intelligence | [`sapientinc/HRM-Text-1B`](https://huggingface.co/sapientinc/HRM-Text-1B) |
| `hunyuan_v1_dense` | [`HunYuanDenseV1QModel`](#hunyuandensev1qmodel) | Tencent | [`tencent/HunYuan-7B-Instruct`](https://huggingface.co/tencent/HunYuan-7B-Instruct) |
| `hunyuan_v1_moe` | [`HunYuanMoEV1QModel`](#hunyuanmoev1qmodel) | Tencent | [`tencent/Hunyuan-A13B-Instruct`](https://huggingface.co/tencent/Hunyuan-A13B-Instruct) |
| `hunyuan_vl` | [`HunYuanVLQModel`](#hunyuanvlqmodel) | Tencent | [`tencent/HunyuanOCR`](https://huggingface.co/tencent/HunyuanOCR) |
| `hymba` | [`HymbaQModel`](#hymbaqmodel) | NVIDIA | [`nvidia/Hymba-1.5B-Base`](https://huggingface.co/nvidia/Hymba-1.5B-Base) |
| `hy_v3` | [`HYV3QModel`](#hyv3qmodel) | Tencent | [`tencent/Hy3`](https://huggingface.co/tencent/Hy3), [`tencent/Hy3-preview`](https://huggingface.co/tencent/Hy3-preview), [`tencent/Hy3-FP8`](https://huggingface.co/tencent/Hy3-FP8) |
| `hy_v4_vl` | [`HYV4VLQModel`](#hyv4vlqmodel) | — | — |
| `inkling2_loop` | [`Inkling2LoopQModel`](#inkling2loopqmodel) | Thinking Machines Lab | [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) |
| `inkling2` | [`Inkling2QModel`](#inkling2qmodel) | — | — |
| `inkling_mm_model` | [`InklingMMQModel`](#inklingmmqmodel) | Thinking Machines Lab | [`thinkingmachines/Inkling`](https://huggingface.co/thinkingmachines/Inkling) |
| `instella` | [`InstellaQModel`](#instellaqmodel) | AMD | [`amd/Instella-3B-Instruct`](https://huggingface.co/amd/Instella-3B-Instruct) |
| `internlm2` | [`InternLM2QModel`](#internlm2qmodel) | Shanghai AI Laboratory | [`internlm/internlm2-chat-7b`](https://huggingface.co/internlm/internlm2-chat-7b) |
| `internlm3` | [`InternLM3QModel`](#internlm3qmodel) | — | — |
| `internlm` | [`InternLMQModel`](#internlmqmodel) | Shanghai AI Laboratory | [`internlm/internlm-7b`](https://huggingface.co/internlm/internlm-7b) |
| `interns1` | [`InternS1QModel`](#interns1qmodel) | Shanghai AI Laboratory | [`internlm/Intern-S1`](https://huggingface.co/internlm/Intern-S1), [`internlm/Intern-S1-mini`](https://huggingface.co/internlm/Intern-S1-mini) |
| `interns2_mobius` | [`InternS2MobiusQModel`](#interns2mobiusqmodel) | Shanghai AI Laboratory | [`internlm/Intern-S2-Mobius`](https://huggingface.co/internlm/Intern-S2-Mobius) |
| `intern_s2_preview` | [`InternS2PreviewQModel`](#interns2previewqmodel) | Shanghai AI Laboratory | [`internlm/Intern-S2-Preview`](https://huggingface.co/internlm/Intern-S2-Preview) |
| `internvl_chat` | [`InternVLChatQModel`](#internvlchatqmodel) | OpenGVLab | [`OpenGVLab/InternVL-Chat-V1-5`](https://huggingface.co/OpenGVLab/InternVL-Chat-V1-5) |
| `internvl` | [`InternVLQModel`](#internvlqmodel) | OpenGVLab | [`OpenGVLab/InternVL3-14B`](https://huggingface.co/OpenGVLab/InternVL3-14B), [`OpenGVLab/InternVL3_5-14B`](https://huggingface.co/OpenGVLab/InternVL3_5-14B) |
| `iquestcoder` | [`IQuestCoderQModel`](#iquestcoderqmodel) | — | — |
| `iquestloopcoder` | [`IQuestLoopCoderQModel`](#iquestloopcoderqmodel) | IQuestLab | [`IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct`](https://huggingface.co/IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct) |
| `jamba` | [`JambaQModel`](#jambaqmodel) | AI21 Labs | [`ai21labs/AI21-Jamba-Large-1.5`](https://huggingface.co/ai21labs/AI21-Jamba-Large-1.5), [`AI21Labs/Jamba-v0.1`](https://huggingface.co/AI21Labs/Jamba-v0.1) |
| `jev` | [`JevQModel`](#jevqmodel) | — | — |
| `k2_horizon` | [`K2HorizonQModel`](#k2horizonqmodel) | IFM | [`IFM/K2-Horizon-7B`](https://huggingface.co/IFM/K2-Horizon-7B), [`IFM/K2-Horizon-MoVA-36B-A4B`](https://huggingface.co/IFM/K2-Horizon-MoVA-36B-A4B) |
| `kimi_k25` | [`KimiK25QModel`](#kimik25qmodel) | Moonshot AI | [`moonshotai/Kimi-K2.5`](https://huggingface.co/moonshotai/Kimi-K2.5) |
| `kimi_k3` | [`KimiK3QModel`](#kimik3qmodel) | Moonshot AI | — |
| `kimi_linear` | [`KimiLinearNativeQModel`](#kimilinearnativeqmodel) or legacy [`KimiLinearQModel`](#kimilinearqmodel), config-dependent | Moonshot AI | — |
| `kimi_vl` | [`KimiVLQModel`](#kimivlqmodel) | Moonshot AI | [`moonshotai/Kimi-VL-A3B-Instruct`](https://huggingface.co/moonshotai/Kimi-VL-A3B-Instruct) |
| `klear` | [`KlearQModel`](#klearqmodel) | Kuaishou Kwai-Klear | [`Kwai-Klear/Klear-46B-A2.5B-Base`](https://huggingface.co/Kwai-Klear/Klear-46B-A2.5B-Base) |
| `kolibri1_1` | [`Kolibri1_1QModel`](#kolibri1_1qmodel) | — | — |
| `laguna` | [`LagunaQModel`](#lagunaqmodel) | poolside | [`poolside/Laguna-XS-2.1`](https://huggingface.co/poolside/Laguna-XS-2.1), [`poolside/Laguna-XS.2-FP8`](https://huggingface.co/poolside/Laguna-XS.2-FP8) |
| `lara_mini` | [`LaraMiniQModel`](#laraminiqmodel) | — | — |
| `lfm2_moe` | [`LFM2MoeQModel`](#lfm2moeqmodel) | Liquid AI | [`LiquidAI/LFM2-8B-A1B`](https://huggingface.co/LiquidAI/LFM2-8B-A1B) |
| `lfm2` | [`LFM2QModel`](#lfm2qmodel) | Liquid AI | [`LiquidAI/LFM2-1.2B`](https://huggingface.co/LiquidAI/LFM2-1.2B) |
| `lfm2_vl` | [`LFM2VLQModel`](#lfm2vlqmodel) | Liquid AI | [`LiquidAI/LFM2.5-VL-1.6B`](https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B) |
| `lfm3_omni` | [`LFM3OmniQModel`](#lfm3omniqmodel) | Liquid AI | [`LiquidAI/LFM3-Omni-2B`](https://huggingface.co/LiquidAI/LFM3-Omni-2B) |
| `lfm3` | [`LFM3QModel`](#lfm3qmodel) | Liquid AI | [`LiquidAI/LFM3-1.7B`](https://huggingface.co/LiquidAI/LFM3-1.7B) |
| `lfm3_vl` | [`LFM3VLQModel`](#lfm3vlqmodel) | Liquid AI | [`LiquidAI/LFM3-VL-2B`](https://huggingface.co/LiquidAI/LFM3-VL-2B) |
| `llada2_moe` | [`LLaDA2MoeQModel`](#llada2moeqmodel) | inclusionAI (Ant Group) | [`inclusionAI/LLaDA2.2-mini`](https://huggingface.co/inclusionAI/LLaDA2.2-mini), [`inclusionAI/LLaDA2.2-flash`](https://huggingface.co/inclusionAI/LLaDA2.2-flash) |
| `llama4` | [`Llama4QModel`](#llama4qmodel) | Meta | [`meta-llama/Llama-4-Scout-17B-16E-Instruct`](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct) |
| `llama4_text` | [`Llama4TextQModel`](#llama4textqmodel) | Meta | [`meta-llama/Llama-4-Scout-17B-16E-Instruct`](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct) |
| `llama`, `smollm3`, `cohere`, `cohere2`, `mistral`, `yi`, `stablelm_epoch`, `stablelm`, `longllama`, `gemma`, `granite`, `olmo`, `helium`, `seed_oss` | [`LlamaQModel`](#llamaqmodel) | Meta | [`meta-llama/Meta-Llama-3-8B`](https://huggingface.co/meta-llama/Meta-Llama-3-8B) |
| `llava_onevision1_5` | [`LlavaOnevision15QModel`](#llavaonevision15qmodel) | — | — |
| `llava` | [`LlavaQModel`](#llavaqmodel) | LLaVA team | [`llava-hf/llava-1.5-7b-hf`](https://huggingface.co/llava-hf/llava-1.5-7b-hf) |
| `llava_qwen2` | [`LlavaQwen2QModel`](#llavaqwen2qmodel) | LLaVA / lmms-lab | [`lmms-lab/LLaVA-Video-7B-Qwen2`](https://huggingface.co/lmms-lab/LLaVA-Video-7B-Qwen2) |
| `locateanything` | [`LocateAnythingQModel`](#locateanythingqmodel) | LocateAnything | — |
| `longcat_flash` | [`LongCatFlashQModel`](#longcatflashqmodel) | Meituan LongCat | [`meituan-longcat/LongCat-Flash-Chat`](https://huggingface.co/meituan-longcat/LongCat-Flash-Chat) |
| `mage_vl` | [`MageVLQModel`](#magevlqmodel) | Mage | — |
| `mimo` | [`MimoQModel`](#mimoqmodel) | Xiaomi MiMo | [`XiaomiMiMo/MiMo-7B-Base`](https://huggingface.co/XiaomiMiMo/MiMo-7B-Base), [`XiaomiMiMo/MiMo-VL-7B-RL`](https://huggingface.co/XiaomiMiMo/MiMo-VL-7B-RL) |
| `mimo_v2` | [`MimoV2QModel`](#mimov2qmodel) | Xiaomi MiMo | [`XiaomiMiMo/MiMo-V2.6-Flash-RL`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL) |
| `mimo_v2_flash` | [`MimoV2FlashQModel`](#mimov2flashqmodel) | Xiaomi MiMo | — |
| `minicpm5_moe` | [`MiniCPM5MoeQModel`](#minicpm5moeqmodel) | — | — |
| `minicpm3` | [`MiniCpm3QModel`](#minicpm3qmodel) | OpenBMB | [`openbmb/MiniCPM3-4B`](https://huggingface.co/openbmb/MiniCPM3-4B) |
| `minicpm` | [`MiniCPMGPTQ`](#minicpmgptq) | OpenBMB | [`openbmb/MiniCPM-2B-sft-bf16`](https://huggingface.co/openbmb/MiniCPM-2B-sft-bf16), [`openbmb/MiniCPM4-8B`](https://huggingface.co/openbmb/MiniCPM4-8B), [`openbmb/MiniCPM4.1-8B`](https://huggingface.co/openbmb/MiniCPM4.1-8B) |
| `minicpmo` | [`MiniCPMOQModel`](#minicpmoqmodel) | OpenBMB | [`OpenBMB/MiniCPM-o-2_6`](https://huggingface.co/OpenBMB/MiniCPM-o-2_6) |
| `minicpm_sala` | [`MiniCPMSALAQModel`](#minicpmsalaqmodel) | OpenBMB | [`openbmb/MiniCPM-SALA`](https://huggingface.co/openbmb/MiniCPM-SALA) |
| `minicpmv4_6` | [`MiniCPMV4_6QModel`](#minicpmv4_6qmodel) | OpenBMB | [`openbmb/MiniCPM-V-4.6`](https://huggingface.co/openbmb/MiniCPM-V-4.6) |
| `minicpmv` | [`MiniCPMVQModel`](#minicpmvqmodel) | OpenBMB | [`openbmb/MiniCPM-Llama3-V-2_5`](https://huggingface.co/openbmb/MiniCPM-Llama3-V-2_5), [`openbmb/MiniCPM-V-2_6`](https://huggingface.co/openbmb/MiniCPM-V-2_6) |
| `minimax` | [`MiniMaxQModel`](#minimaxqmodel) | MiniMax | — |
| `minimax_m2` | [`MiniMaxM2GPTQ`](#minimaxm2gptq) | MiniMax | [`MiniMaxAI/MiniMax-M2`](https://huggingface.co/MiniMaxAI/MiniMax-M2) |
| `minimax_m3_vl` | [`MiniMaxM3VLGPTQ`](#minimaxm3vlgptq) | MiniMax | [`MiniMaxAI/MiniMax-M3.1-Flash`](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash), [`MiniMaxAI/MiniMax-M3`](https://huggingface.co/MiniMaxAI/MiniMax-M3) |
| `ministral3` | [`Ministral3GPTQ`](#ministral3gptq) | Mistral AI | [`mistralai/Ministral-3-8B-Instruct-2512`](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512) |
| `mistral3` | [`Mistral3GPTQ`](#mistral3gptq) | Mistral AI | [`mistralai/Mistral-Small-3.2-24B-Instruct-2506`](https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506), [`mistralai/Mistral-Small-3.1-24B-Instruct-2503`](https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503) |
| `mistral_large4` | [`MistralLarge4QModel`](#mistrallarge4qmodel) | Mistral AI | [`mistralai/Mistral-Large-4-1T-A52B`](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B) |
| `mixtral` | [`MixtralQModel`](#mixtralqmodel) | Mistral AI | [`mistralai/Mixtral-8x7B-v0.1`](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1) |
| `mllama` | [`MLlamaQModel`](#mllamaqmodel) | Meta | [`meta-llama/Llama-3.2-11B-Vision-Instruct`](https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct) |
| `mllama_text_model` | [`MLlamaTextQModel`](#mllamatextqmodel) | Meta | [`meta-llama/Llama-3.2-11B-Vision-Instruct`](https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct) |
| `mobilellm` | [`MobileLLMQModel`](#mobilellmqmodel) | Meta (FAIR) | [`facebook/MobileLLM-125M`](https://huggingface.co/facebook/MobileLLM-125M) |
| `molmo3` | [`Molmo3QModel`](#molmo3qmodel) | Allen Institute for AI | [`allenai/Molmo3-4B`](https://huggingface.co/allenai/Molmo3-4B), [`allenai/Molmo3-8B`](https://huggingface.co/allenai/Molmo3-8B) |
| `modernbert-decoder` | [`ModernBertDecoderQModel`](#modernbertdecoderqmodel) | — | — |
| `moshi` | [`MoshiQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/moshi.py) | — | — |
| `moss` | [`MossQModel`](#mossqmodel) | Fudan / OpenLMLab | [`fnlp/MOSS-MOON-003-Base`](https://huggingface.co/fnlp/MOSS-MOON-003-Base), [`fnlp/moss-moon-003-sft`](https://huggingface.co/fnlp/moss-moon-003-sft) |
| `moss_transcribe_diarize` | [`MossTranscribeDiarizeQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/moss_transcribe_diarize.py) | — | — |
| `mpt` | [`MptQModel`](#mptqmodel) | MosaicML | [`TehVenom/mpt-7b-Apache-2.0`](https://huggingface.co/TehVenom/mpt-7b-Apache-2.0) |
| `muse_glimmer` | [`MuseGlimmerQModel`](#museglimmerqmodel) | Meta Models | [`meta-models/Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B) |
| `musicgen` | [`MusicgenCompositeQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/musicgen.py) | Meta | — |
| `musicgen_decoder` | [`MusicgenQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/musicgen.py) | — | — |
| `musicgen_melody` | [`MusicgenMelodyCompositeQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/musicgen.py) | Meta | — |
| `musicgen_melody_decoder` | [`MusicgenMelodyQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/musicgen.py) | — | — |
| `mvp` | [`MvpQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/seq_decoders.py) | — | — |
| `nanbeige` | [`NanbeigeQModel`](#nanbeigeqmodel) | Nanbeige | [`Nanbeige/Nanbeige4.2-3B`](https://huggingface.co/Nanbeige/Nanbeige4.2-3B) |
| `nanochat` | [`NanoChatQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/nanochat.py) | — | — |
| `nemotron` | [`NemotronQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/decoder_variants.py) | — | — |
| `nemotron_h_puzzle` | [`NemotronHPuzzleQModel`](#nemotronhpuzzleqmodel) | NVIDIA | — |
| `nemotron_h` | [`NemotronHQModel`](#nemotronhqmodel) | NVIDIA | [`nvidia/Nemotron-H-8B-Reasoning-128K`](https://huggingface.co/nvidia/Nemotron-H-8B-Reasoning-128K), [`nvidia/Nemotron-H-8B-Base-8K`](https://huggingface.co/nvidia/Nemotron-H-8B-Base-8K) |
| `nemotron_labs_diffusion` | [`NemotronLabsDiffusionQModel`](#nemotronlabsdiffusionqmodel) | NVIDIA | [`nvidia/Nemotron-Labs-Diffusion-8B-Base`](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-8B-Base) |
| `nemotron_parse` | [`NemotronParseQModel`](#nemotronparseqmodel) | NVIDIA | [`nvidia/NVIDIA-Nemotron-Parse-v1.2`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Parse-v1.2), [`nvidia/NVIDIA-Nemotron-Parse-2.0`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Parse-2.0) |
| `nemotronh_nano_omni_reasoning_v3` | [`NemotronOmniQModel`](#nemotronomniqmodel) | NVIDIA | [`nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16`](https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16) |
| `olmo2` | [`Olmo2QModel`](#olmo2qmodel) | Ai2 | — |
| `olmo3` | [`Olmo3QModel`](#olmo3qmodel) | Ai2 | [`allenai/Olmo-3-1025-7B`](https://huggingface.co/allenai/Olmo-3-1025-7B) |
| `olmo_hybrid` | [`OlmoHybridQModel`](#olmohybridqmodel) | Ai2 | — |
| `olmoe` | [`OlmoeQModel`](#olmoeqmodel) | Ai2 | [`allenai/OLMoE-1B-7B-0924`](https://huggingface.co/allenai/OLMoE-1B-7B-0924) |
| `omniasr` | [`OmniASRQModel`](#omniasrqmodel) | — | — |
| `openai-gpt` | [`OpenAIGPTQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/openai_gpt.py) | — | — |
| `openvla` | [`OpenVLAQModel`](#openvlaqmodel) | OpenVLA | [`openvla/openvla-7b`](https://huggingface.co/openvla/openvla-7b) |
| `opt` | [`OptQModel`](#optqmodel) | Meta (FAIR) | [`facebook/opt-1.3b`](https://huggingface.co/facebook/opt-1.3b) |
| `ouro` | [`OuroQModel`](#ouroqmodel) | ByteDance Seed | [`ByteDance/Ouro-1.4B`](https://huggingface.co/ByteDance/Ouro-1.4B), [`ByteDance/Ouro-2.6B`](https://huggingface.co/ByteDance/Ouro-2.6B) |
| `ovis2_5` | [`Ovis2_5QModel`](#ovis2_5qmodel) | AIDC-AI (Alibaba) | [`AIDC-AI/Ovis2.5-9B`](https://huggingface.co/AIDC-AI/Ovis2.5-9B), [`AIDC-AI/Ovis2.5-2B`](https://huggingface.co/AIDC-AI/Ovis2.5-2B) |
| `ovis2_6_moe` | [`Ovis2_6_MoeQModel`](#ovis2_6_moeqmodel) | AIDC-AI / ATH-MaaS | [`ATH-MaaS/Ovis2.6-30B-A3B`](https://huggingface.co/ATH-MaaS/Ovis2.6-30B-A3B), [`ATH-MaaS/Ovis2.6-80B-A3B`](https://huggingface.co/ATH-MaaS/Ovis2.6-80B-A3B) |
| `ovis2_6_next` | [`Ovis2_6_NextQModel`](#ovis2_6_nextqmodel) | AIDC-AI / ATH-MaaS | [`ATH-MaaS/Ovis2.6-30B-A3B`](https://huggingface.co/ATH-MaaS/Ovis2.6-30B-A3B), [`ATH-MaaS/Ovis2.6-80B-A3B`](https://huggingface.co/ATH-MaaS/Ovis2.6-80B-A3B) |
| `ovis2` | [`Ovis2QModel`](#ovis2qmodel) | AIDC-AI (Alibaba) | [`AIDC-AI/Ovis2-8B`](https://huggingface.co/AIDC-AI/Ovis2-8B) |
| `ovis` | [`OvisQModel`](#ovisqmodel) | AIDC-AI (Alibaba) | [`AIDC-AI/Ovis1.6-Gemma2-9B`](https://huggingface.co/AIDC-AI/Ovis1.6-Gemma2-9B) |
| `gpt_pangu` | [`PanguAlphaQModel`](#pangualphaqmodel) | Huawei Noah's Ark Lab | [`ModelCloud/pangu_alpha_2_6B`](https://huggingface.co/ModelCloud/pangu_alpha_2_6B) |
| `paddleocr_vl` | [`PaddleOCRVLQModel`](#paddleocrvlqmodel) | PaddlePaddle | [`PaddlePaddle/PaddleOCR-VL-1.5`](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.5) |
| `paligemma` | [`PaliGemmaQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/paligemma.py) | Google | — |
| `param2moe` | [`Param2MoeQModel`](#param2moeqmodel) | — | — |
| `pegasus` | [`PegasusQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/seq_decoders.py) | — | — |
| `persimmon` | [`PersimmonQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/persimmon.py) | — | — |
| `phi3` | [`Phi3QModel`](#phi3qmodel) | Microsoft | [`microsoft/Phi-3-mini-4k-instruct`](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct) |
| `phi3_v` | [`Phi3VQModel`](#phi3vqmodel) | Microsoft | [`microsoft/Phi-3.5-vision-instruct`](https://huggingface.co/microsoft/Phi-3.5-vision-instruct) |
| `phi3small` | [`Phi3SmallQModel`](#phi3smallqmodel) | Microsoft | [`microsoft/Phi-3-small-8k-instruct`](https://huggingface.co/microsoft/Phi-3-small-8k-instruct) |
| `phi4_multimodal` | [`Phi4MultimodalQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/native_media_decoders.py) | — | — |
| `phi4mm` | [`Phi4MMGPTQ`](#phi4mmgptq) | Microsoft | [`microsoft/phi-4-multimodal-instruct`](https://huggingface.co/microsoft/phi-4-multimodal-instruct) |
| `phimoe` | [`PhiMoEGPTQForCausalLM`](#phimoegptqforcausallm) | Microsoft | [`microsoft/Phi-3.5-MoE-instruct`](https://huggingface.co/microsoft/Phi-3.5-MoE-instruct) |
| `phi` | [`PhiQModel`](#phiqmodel) | Microsoft | [`microsoft/phi-2`](https://huggingface.co/microsoft/phi-2) |
| `plamo3` | [`Plamo3QModel`](#plamo3qmodel) | pfnet | [`pfnet/plamo-3-translate-0.8b`](https://huggingface.co/pfnet/plamo-3-translate-0.8b) |
| `plbart` | [`PLBartQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/seq_decoders.py) | — | — |
| `prophetnet` | [`ProphetNetQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/prophetnet.py) | — | — |
| `qwen2_5_omni` | [`Qwen2_5_OmniGPTQ`](#qwen2_5_omnigptq) | Alibaba Qwen | [`Qwen/Qwen2.5-Omni-7B`](https://huggingface.co/Qwen/Qwen2.5-Omni-7B) |
| `qwen2_5_vl` | [`Qwen2_5_VLQModel`](#qwen2_5_vlqmodel) | Alibaba Qwen | [`Qwen/Qwen2.5-VL-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) |
| `qwen2_5_vl_text` | [`Qwen2_5_VLTextQModel`](#qwen2_5_vltextqmodel) | Alibaba Qwen | — |
| `qwen2_audio` | [`Qwen2AudioGPTQ`](#qwen2audiogptq) | Alibaba Qwen | [`Qwen/Qwen2-Audio-7B-Instruct`](https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct) |
| `qwen2_moe` | [`Qwen2MoeQModel`](#qwen2moeqmodel) | Alibaba Qwen | [`Qwen/Qwen2-57B-A14B`](https://huggingface.co/Qwen/Qwen2-57B-A14B) |
| `qwen2` | [`Qwen2QModel`](#qwen2qmodel) | Alibaba Qwen | [`Qwen/Qwen2-72B`](https://huggingface.co/Qwen/Qwen2-72B) |
| `qwen2_vl` | [`Qwen2VLQModel`](#qwen2vlqmodel) | Alibaba Qwen | [`Qwen/Qwen2-VL-7B-Instruct`](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct) |
| `qwen2_vl_text` | [`Qwen2VLTextQModel`](#qwen2vltextqmodel) | Alibaba Qwen | — |
| `qwen3_5_moe` | [`Qwen3_5_MoeQModel`](#qwen3_5_moeqmodel) | Alibaba Qwen | [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) |
| `qwen3_5_moe_text` | [`Qwen3_5_MoeTextQModel`](#qwen3_5_moetextqmodel) | Alibaba Qwen | [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) |
| `qwen3_5` | [`Qwen3_5QModel`](#qwen3_5qmodel) | Alibaba Qwen | [`Qwen/Qwen3.5-397B-A17B`](https://huggingface.co/Qwen/Qwen3.5-397B-A17B) |
| `qwen3_5_text` | [`Qwen3_5TextQModel`](#qwen3_5textqmodel) | Alibaba Qwen | [`Qwen/Qwen3.5-397B-A17B`](https://huggingface.co/Qwen/Qwen3.5-397B-A17B) |
| `qwen3_vl_moe` | [`Qwen3_VL_MoeQModel`](#qwen3_vl_moeqmodel) | Alibaba Qwen | [`Qwen/Qwen3-VL-30B-A3B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct) |
| `qwen3_vl` | [`Qwen3_VLQModel`](#qwen3_vlqmodel) | Alibaba Qwen | [`Qwen/Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) |
| `qwen3_moe` | [`Qwen3MoeQModel`](#qwen3moeqmodel) | Alibaba Qwen | [`Qwen/Qwen3-30B-A3B`](https://huggingface.co/Qwen/Qwen3-30B-A3B) |
| `qwen3_next` | [`Qwen3NextGPTQ`](#qwen3nextgptq) | Alibaba Qwen | [`Qwen/Qwen3-Next-80B-A3B-Instruct`](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) |
| `qwen3_omni_moe` | [`Qwen3OmniMoeGPTQ`](#qwen3omnimoegptq) | Alibaba Qwen | [`Qwen/Qwen3-Omni-30B-A3B-Instruct`](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct) |
| `qwen3`, `marin` | [`Qwen3QModel`](#qwen3qmodel) | Alibaba Qwen | [`Qwen/Qwen3-32B`](https://huggingface.co/Qwen/Qwen3-32B) |
| `qwen3_asr` | [`Qwen3ASRQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3_asr.py) | Alibaba Qwen | — |
| `qwen4_exp` | [`Qwen4ExpQModel`](#qwen4expqmodel) or [`Qwen4ExpTextQModel`](#qwen4exptextqmodel), depending on config | Alibaba Qwen | [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) |
| `qwen4_exp_text` | [`Qwen4ExpTextQModel`](#qwen4exptextqmodel) | Alibaba Qwen | [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) |
| `qwen4`, `qwen4_dense`, `qwen4dense` | [`Qwen4QModel`](#qwen4qmodel) or [`Qwen4TextQModel`](#qwen4textqmodel), depending on config | Alibaba Qwen | — |
| `qwen4_text`, `qwen4_dense_text` | [`Qwen4TextQModel`](#qwen4textqmodel) | Alibaba Qwen | — |
| `qwen4_moe`, `qwen4moe` | [`Qwen4MoeQModel`](#qwen4moeqmodel) or [`Qwen4MoeTextQModel`](#qwen4moetextqmodel), depending on config | Alibaba Qwen | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| `qwen4_moe_text` | [`Qwen4MoeTextQModel`](#qwen4moetextqmodel) | Alibaba Qwen | — |
| `qwen_drive` | [`QwenDriveQModel`](#qwendriveqmodel) | Alibaba Qwen | [`Qwen/Qwen-Drive-1.0-4B`](https://huggingface.co/Qwen/Qwen-Drive-1.0-4B/tree/28484089a7cc8c335cf5089fb0745cf7c49b6eaa) |
| `qwen` | [`QwenQModel`](#qwenqmodel) | Alibaba Qwen | [`Qwen/Qwen1.5-7B-Chat`](https://huggingface.co/Qwen/Qwen1.5-7B-Chat) |
| `raon1_mini` | [`Raon1MiniQModel`](#raon1miniqmodel) | KRAFTON | [`KRAFTON/Raon-1-mini-preview`](https://huggingface.co/KRAFTON/Raon-1-mini-preview) |
| `recurrent_gemma` | [`RecurrentGemmaQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/recurrent_gemma.py) | — | — |
| `reformer` | [`ReformerQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/reformer.py) | — | — |
| `rembert` | [`RemBertDecoderQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/bert_decoders.py) | — | — |
| `ricursive` | [`RicursiveQModel`](#ricursiveqmodel) | Ricursive AI | [`ricursiveAI/Ripple-65B-Preview`](https://huggingface.co/ricursiveAI/Ripple-65B-Preview) |
| `refinedWebModel`, `refinedWeb` | [`RwgQModel`](#rwgqmodel) | Technology Innovation Institute (TII) | — |
| `roberta` | [`RobertaDecoderQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/bert_decoders.py) | — | — |
| `roberta-prelayernorm` | [`RobertaPreLayerNormDecoderQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/bert_decoders.py) | — | — |
| `roc_bert` | [`RoCBertDecoderQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/bert_decoders.py) | — | — |
| `roformer` | [`RoFormerDecoderQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/bert_decoders.py) | — | — |
| `rwkv` | [`RwkvQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/rwkv.py) | — | — |
| `sarvam_mla` | [`SarvamMLAQModel`](#sarvammlaqmodel) | — | — |
| `sarvam_moe` | [`SarvamMoEQModel`](#sarvammoeqmodel) | — | — |
| `sdar` | [`SDARQModel`](#sdarqmodel) | JetLM | [`JetLM/SDAR-1.7B-Chat`](https://huggingface.co/JetLM/SDAR-1.7B-Chat) |
| `sensenova_loop` | [`SenseNovaLoopQModel`](#sensenovaloopqmodel) | — | [`sensenova/SenseNova-Loop-9B`](https://huggingface.co/sensenova/SenseNova-Loop-9B) |
| `smolvlm` | [`SmolVLMQModel`](#smolvlmqmodel) | HuggingFaceTB | [`HuggingFaceTB/SmolVLM-Instruct`](https://huggingface.co/HuggingFaceTB/SmolVLM-Instruct), [`HuggingFaceTB/SmolVLM-256M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) |
| `solar_open2` | [`SolarOpen2QModel`](#solaropen2qmodel) | Upstage | [`upstage/Solar-Open2-250B`](https://huggingface.co/upstage/Solar-Open2-250B) |
| `solar_open` | [`SolarOpenQModel`](#solaropenqmodel) | Upstage | [`upstage/Solar-Open-100B`](https://huggingface.co/upstage/Solar-Open-100B) |
| `spark2_5` | [`Spark2_5QModel`](#spark2_5qmodel) | XHToken | [`XHToken/Spark-X2.5-4B`](https://huggingface.co/XHToken/Spark-X2.5-4B) |
| `starcoder2` | [`Starcoder2QModel`](#starcoder2qmodel) | BigCode | [`bigcode/starcoder2-15b`](https://huggingface.co/bigcode/starcoder2-15b) |
| `step3p5` | [`Step3p5QModel`](#step3p5qmodel) | StepFun | [`stepfun-ai/Step-3.5-Flash`](https://huggingface.co/stepfun-ai/Step-3.5-Flash) |
| `step3p7` | [`Step3p7QModel`](#step3p7qmodel) | StepFun | [`stepfun-ai/Step-3.7-Flash`](https://huggingface.co/stepfun-ai/Step-3.7-Flash) |
| `step5` | [`Step5TextQModel`](#step5textqmodel) | StepFun | — |
| `step5_vl` | [`Step5VLQModel`](#step5vlqmodel) | StepFun | [`stepfun-ai/Step-5-Preview-BF16`](https://huggingface.co/stepfun-ai/Step-5-Preview-BF16) |
| `step_robotics` | [`StepRoboticsQModel`](#steproboticsqmodel) | StepFun | [`stepfun-ai/Step3-VL-10B`](https://huggingface.co/stepfun-ai/Step3-VL-10B) |
| `telechat` | [`TeleChat2QModel`](#telechat2qmodel) | TeleAI (China Telecom) | [`Tele-AI/TeleChat2-7B-32K`](https://huggingface.co/Tele-AI/TeleChat2-7B-32K), [`Tele-AI/TeleChat2-115B`](https://huggingface.co/Tele-AI/TeleChat2-115B) |
| `trocr` | [`TrOCRQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/seq_decoders.py) | — | — |
| `unlimited_ocr`, `unlimited-ocr` | [`UnlimitedOCRQModel`](#unlimitedocrqmodel) | Baidu | [`baidu/Unlimited-OCR`](https://huggingface.co/baidu/Unlimited-OCR) |
| `vaultgemma` | [`VaultGemmaQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/decoder_variants.py) | — | — |
| `voxtral` | [`VoxtralGPTQ`](#voxtralgptq) | Mistral AI | [`mistralai/Voxtral-Small-24B-2507`](https://huggingface.co/mistralai/Voxtral-Small-24B-2507), [`mistralai/Voxtral-Mini-3B-2507`](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507) |
| `whisper` | [`WhisperDecoderQModel` or `WhisperConditionalQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/seq_decoders.py) | — | — |
| `xglm` | [`XGLMQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/xglm.py) | — | — |
| `xing4_0` | [`Xing4_0QModel`](#xing4_0qmodel) | XingChen-AGI | [`XingChen-AGI/Xing4.0-29B-A4B`](https://huggingface.co/XingChen-AGI/Xing4.0-29B-A4B) |
| `xlm` | [`XLMDecoderQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/xlm_causal.py) | — | — |
| `xlm-roberta` | [`XLMRobertaDecoderQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/bert_decoders.py) | — | — |
| `xlm-roberta-xl` | [`XLMRobertaXLDecoderQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/bert_decoders.py) | — | — |
| `xlnet` | [`XLNetDecoderQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/xlnet_decoder.py) | — | — |
| `xlstm` | [`xLSTMQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/xlstm.py) | — | — |
| `xmod` | [`XmodDecoderQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/bert_decoders.py) | — | — |
| `xverse` | [`XverseQModel`](#xverseqmodel) | XVERSE | [`xverse/XVERSE-13B-Chat`](https://huggingface.co/xverse/XVERSE-13B-Chat) |
| `youtu` | [`YoutuQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/decoder_variants.py) | — | — |
| `zamba2` | [`Zamba2QModel`](#zamba2qmodel) | Zyphra | [`Zyphra/Zamba2-7B`](https://huggingface.co/Zyphra/Zamba2-7B) |
| `zamba` | [`ZambaQModel`](#zambaqmodel) | Zyphra | [`Zyphra/Zamba-7B-v1`](https://huggingface.co/Zyphra/Zamba-7B-v1) |
| `zaya` | [`ZayaQModel`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/zaya.py) | — | — |
| `zdtaichu5_0` | [`ZDTaichu5QModel`](#zdtaichu5qmodel) | TaichuAI | [`TaichuAI/ZDTaichu5.0-9B`](https://huggingface.co/TaichuAI/ZDTaichu5.0-9B) |

## Choosing a decoder checkpoint

Check the architecture in `config.json` when the model family ships several tasks. An encoder, classifier, or masked-language checkpoint can share a `model_type` with the causal decoder.

| Family | Checkpoint and calibration requirements |
| --- | --- |
| BERT-family decoders, RoFormer, and Reformer | Use a trained causal checkpoint with `is_decoder: true`. BigBird also requires `attention_type: "original_full"`. X-MOD needs `lang_ids` or a configured `default_language`. In the native BERT config, `rescale_embeddings` and `use_task_id` both default to `false`. [BERT decoder config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/bert_decoders/configuration.py) |
| XLM and XLNet | XLM requires `causal: true`. For standalone XLNet, use `XLNetLMHeadModel` with `attn_type: "uni"` and local safetensors. |
| Standalone text models | See [checkpoint layouts and decoding](Loading-and-Inference#standalone-text-model-support) for models such as Xing4.0, Kolibri 1 and 1.1, Lara Mini, gpt-oss, Bailing/Ling, and MiniMax M3. See [causal XLM](Loading-and-Inference#causal-xlm-generation) for per-token language input. |
| BART, mBART, BigBird-Pegasus, BlenderBot, BlenderBot Small, Marian, MVP, Pegasus, PLBART, ProphetNet, and TrOCR | Load the standalone causal decoder, for example `BartForCausalLM`. Its cross-attention keeps the original checkpoint precision for inference with encoder states. |
| Whisper | Use `WhisperForConditionalGeneration` for audio features or `WhisperForCausalLM` with decoder token IDs and optional precomputed encoder states. The quantization plan targets decoder self-attention projections and feed-forward layers. The audio encoder and cross-attention stay dense. [Standalone Whisper inference](Loading-and-Inference#decode-a-whisper-segment) |
| GLM-4V, GLM-4V MoE, and Voxtral | Use the [standalone prepared-media routes](Loading-and-Inference#glm-4v-and-voxtral-prepared-media) for image/video or log-Mel audio prompts. |
| Phi-4 multimodal | Use the [standalone Phi-4 route](Loading-and-Inference#phi-4-multimodal-prepared-images-and-speech) for text, prepared image tiles, or prepared speech features. |
| GOT-OCR2 and DeepSeek-OCR2 | Use the [standalone OCR routes](Loading-and-Inference#got-ocr2-and-deepseek-ocr2-prepared-images) for prepared document images and expanded prompts. |
| HunyuanOCR and Unlimited-OCR | See [standalone OCR inputs](Loading-and-Inference#hunyuanocr-and-unlimited-ocr-prepared-images) for flat image patches or global and local views with the matching expanded prompts. |
| Qwen2.5-Omni and MiniCPM-V 4.6 | See [Qwen2.5-Omni Thinker](Loading-and-Inference#qwen25-omni-thinker-from-prepared-media) for text generation with prepared images, video, or audio, and [MiniCPM-V 4.6](Loading-and-Inference#minicpm-v-46-prepared-images-and-video) for prepared image tiles and video frames. |
| InternVL and InternVL Chat | Use the [standalone InternVL routes](Loading-and-Inference#internvl-prepared-image-and-video-inputs) for prepared image tiles or video frames. The decoder key follows the checkpoint layout. |
| Intern-S1 and Intern-S1 Mini | Use the [standalone Intern-S1 route](Loading-and-Inference#intern-s1-and-intern-s1-mini-prepared-images-and-video) for text, prepared image tiles, or video frames. |
| Ovis2.5 and Ovis2.6 | Use the [standalone Ovis route](Loading-and-Inference#ovis25-and-ovis26-prepared-images-and-video) with the patch and grid fields for the publisher or community checkpoint schema. |
| Inkling and Inkling 2 | Use the [standalone Inkling routes](Loading-and-Inference#inkling-and-inkling-2-prepared-media) for text and prepared media. Original Inkling also accepts audio codes. |
| Molmo3, MiniMax M3 BF16, ZDTaichu-5.0, Intern-S2 Preview, Mage-VL, Agnes Flash, and Kimi K2.5 | See [standalone image and video inputs](Loading-and-Inference#more-prepared-image-and-video-routes) for checkpoint formats and processor fields. |
| Ovis 1.x and Ovis2 | Use the [legacy Ovis crop route](Loading-and-Inference#ovis-1x-and-ovis2-prepared-crops) with the publisher or community prompt layout. |
| Qwen3-Omni | The [standalone Thinker](Loading-and-Inference#qwen3-omni-thinker-from-prepared-media) generates text from prepared images, video, or audio. |
| LocateAnything-3B and OpenVLA-7B | See [packed grounding and action prediction](Loading-and-Inference#locateanything-and-openvla-7b-with-prepared-images). |
| Nemotron-Labs Diffusion | The [standalone text route](Loading-and-Inference#nemotron-labs-diffusion-text-generation) supports Base and Instruct checkpoints at 3B, 8B, and 14B. Use the [8B VLM route](Loading-and-Inference#nemotron-labs-diffusion-vlm) for image prompts. |
| BLT, Decision Transformer, JEV, GEV, and D3 | See [byte generation](Loading-and-Inference#byte-latent-transformer-byte-generation), [trajectory prediction](Loading-and-Inference#decision-transformer-trajectory-prediction), and [option scoring](Loading-and-Inference#jev-gev-and-d3-option-scoring). |
| Kimi K3, GLM-5.3-Flash, Muse Glimmer, SenseNova Loop, and MiniCPM-o | See the standalone routes for [Kimi K3](Loading-and-Inference#kimi-k3-text-and-prepared-media), [GLM-5.3-Flash, Muse Glimmer, and SenseNova Loop](Loading-and-Inference#glm-53-flash-muse-glimmer-and-sensenova-loop), and [MiniCPM-o](Loading-and-Inference#minicpm-o-26-and-45-prepared-media-and-pcm). |
| MiMo-V2.5 | Use the [standalone media route](Loading-and-Inference#mimo-v25-prepared-media) for V2.5 and V2.5-Base. The Pro and Pro-Base checkpoints use the [standalone text route](Loading-and-Inference#standalone-text-model-support). |
| GIT, MOSS Transcribe Diarize, and OmniASR LLM | See [GIT images and video](Loading-and-Inference#microsoft-git-images-and-video), [MOSS transcription and diarization](Loading-and-Inference#moss-transcription-and-diarization), and [OmniASR waveform decoding](Loading-and-Inference#omniasr-llm-waveform-decoding) for standalone inputs. |
| PaliGemma and PaliGemma 2 | Use [image prompts and answer suffixes](Multimodal-and-MoE-Models#paligemma-and-paligemma-2) to calibrate the language decoder. |
| Cohere Transcribe 2 and Nano, Qwen3-ASR | Use the processor for each family to prepare speech and prompts. See [Cohere calibration and alignment](Multimodal-and-MoE-Models#cohere-transcribe-2-short-clips) and [Qwen3-ASR transcription](Multimodal-and-MoE-Models#qwen3-asr). |
| MusicGen and MusicGen Melody | Load the [full checkpoint](Multimodal-and-MoE-Models#musicgen-composite-checkpoints) for text conditioning and waveform generation. |
| MusicGen, MusicGen Melody, and Moshi | Pack the decoder directly from a local composite release or a standalone decoder export. See [audio decoder conversion and generation](Multimodal-and-MoE-Models#standalone-audio-decoders). |
| Aria, Fuyu, GIT, and MOSS Transcribe Diarize | Use representative images or audio. The bundled processor prepares the media conditioning and quantization targets the decoder projections. [Multimodal calibration](Multimodal-and-MoE-Models) |
| Emu3 | Use the standalone discrete-token decoder. Supply text IDs and visual IDs from the matching tokenizer and image codec. |
| Byte Latent Transformer | Calibrate on byte IDs. GPT-QModel runs the patcher and local encoder and quantizes the global transformer's projections. |
| BitNet | Use dense source weights for online AutoBitLinear checkpoints. The standalone converter fits the quantizer to the ternary weights used during inference. If an older converter fails on a missing `dtype` while packing, update the standalone runtime. [BitNet converter](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/bitnet.py) |

For the native sequence decoder ports that share `StandaloneDecoderConfig`, `decoder_vocab_size` defaults to `null`. The decoder embedding and output projection use `decoder_vocab_size` when nonzero and `vocab_size` otherwise. Set `cross_attention_hidden_size` to the width of the supplied encoder states when it differs from `d_model`. The pre-norm BigBird-Pegasus, BlenderBot, mBART, and Pegasus decoders use `use_bias`, which defaults to `true`. [Decoder config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/seq_decoders/configuration.py) · [Decoder implementation](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/seq_decoders/__init__.py)

In the native BERT-family decoder configs, an omitted or null `embedding_size` resolves to `hidden_size`, and an omitted or null `input_embedding_size` resolves to `embedding_size`. A model-specific default still applies when the subclass declares one. [Shared config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/roberta/configuration_roberta.py) · [BERT-family configs](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/bert_decoders/configuration.py)

The MusicGen and MusicGen Melody decoder exports register as `musicgen_decoder` and `musicgen_melody_decoder`. See the [source inventory](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/supported-models.md#choosing-a-decoder-checkpoint) for checkpoint details.

For Gemma 4 and Gemma 4 Unified speculative decoding, load the matching assistant with `GPTQModel.load()` and pass `assistant_model=assistant.model` to the parent’s `generate()` call. The assistant reads the parent’s shared keys and values. [Assistant implementation](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/gemma4_assistant/modeling.py)

For GPTQ or AWQ calibration, use `batch_size=1` and supply `position_ids`, `shared_kv_states` and `inputs_embeds`. Build `inputs_embeds` by concatenating the parent’s token embedding and hidden state along the last dimension, in that order. The assistant plan targets `self_attn.q`, `self_attn.out` and the MLP projections. [Calibration](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gemma4_assistant.py) · [Draft inputs](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/runtime/generation_candidate.py)

The original Ministral 2410 configuration can declare `model_type: "mistral"`. When its `layer_types` contains both `full_attention` and `sliding_attention`, GPT-QModel selects the Ministral port. [Config dispatch](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/local.py)

---

## `AfMoeQModel`

- **`model_type` key(s):** `afmoe`
- **Creator:** Arcee AI
- **Base weights (Hugging Face):** [Trinity Nano Preview](https://huggingface.co/arcee-ai/Trinity-Nano-Preview), [Trinity Mini](https://huggingface.co/arcee-ai/Trinity-Mini), [Trinity Large Preview](https://huggingface.co/arcee-ai/Trinity-Large-Preview)
- **Traits:** MoE · dynamic experts (`num_experts`)
- **Definition:** [`gptqmodel/models/definitions/afmoe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/afmoe.py)
- **Summary:** Sparse mixture-of-experts architecture with [standalone INT4 conversion and text decoding](Loading-and-Inference#afmoe-minimax-m2-solar-open-and-laguna-text).
- **Native config:** `head_dim` defaults to `128`. An explicit `null` derives the width from `hidden_size // num_attention_heads`. When `layer_types` is unset, the port uses full attention every `global_attn_every_n_layers` layers (default `4`) and sliding attention in between. [AFMoE config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/afmoe/configuration_afmoe.py)
- **Config compatibility:** The decoder accepts a stock `AfmoeConfig` that omits `mlp_bias` and `n_routed_experts`. It fills those with `False` and `num_experts` respectively. [AFMoE decoder](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/afmoe/modeling_afmoe.py)

```text
class AfMoeQModel(BaseQModel):
```

## `AgnesQModel`

- **`model_type` key(s):** `agnes`
- **Creator:** Agnes AI
- **Base weights (Hugging Face):** [`Agnes-AI/Agnes-2.5-Flash-Base`](https://huggingface.co/Agnes-AI/Agnes-2.5-Flash-Base), [`Agnes-AI/Agnes-3.0-Flash`](https://huggingface.co/Agnes-AI/Agnes-3.0-Flash)
- **Definition:** [`gptqmodel/models/definitions/agnes.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/agnes.py)
- **Summary:** Quantization layout for the multimodal Agnes 3.0 Flash decoder.

```python
class AgnesQModel(BaseQModel):
    """Quantization layout for the multimodal Agnes 3.0 Flash decoder."""
```

## `Apertus1p5QModel`

- **`model_type` key(s):** `apertus1p5`
- **Creator:** Swiss AI Initiative (EPFL/ETH)
- **Base weights (Hugging Face):** [`swiss-ai/Apertus-8B-Instruct-2509`](https://huggingface.co/swiss-ai/Apertus-8B-Instruct-2509), [`swiss-ai/Apertus-70B-Instruct-2509`](https://huggingface.co/swiss-ai/Apertus-70B-Instruct-2509)
- **Definition:** [`gptqmodel/models/definitions/apertus.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/apertus.py)
- **Summary:** Apertus 1.5 multimodal wrapper with an Apertus language backbone. During lazy loading, GPT-QModel maps vision tokenizer weights from the released encoder layout and reconstructs the audio tokenizer's convolution buffers. The model accepts waveforms as `input_values` with `padding_mask`, or as `input_features` with `feature_attention_mask`. See [audio inputs](Multimodal-and-MoE-Models#audio-and-omni).

```python
class Apertus1p5QModel(BaseQModel):
    """Apertus 1.5 multimodal wrapper with an Apertus language backbone."""
```

See [standalone INT4 conversion and generation from prepared images or audio](Loading-and-Inference#apertus-15-prepared-images-and-audio).

## `Apertus1p5TextQModel`

- **`model_type` key(s):** `apertus1p5_text`
- **Creator:** Swiss AI Initiative (EPFL/ETH)
- **Base weights (Hugging Face):** [`swiss-ai/Apertus-8B-Instruct-2509`](https://huggingface.co/swiss-ai/Apertus-8B-Instruct-2509), [`swiss-ai/Apertus-70B-Instruct-2509`](https://huggingface.co/swiss-ai/Apertus-70B-Instruct-2509)
- **Definition:** [`gptqmodel/models/definitions/apertus.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/apertus.py)
- **Summary:** Text backbone of the Apertus 1.5 multimodal stack.

```python
class Apertus1p5TextQModel(ApertusQModel):
    """Text-only Apertus 1.5 checkpoints use the original Apertus decoder layout."""
```

## `ApertusQModel`

- **`model_type` key(s):** `apertus`
- **Creator:** Swiss AI Initiative (EPFL/ETH)
- **Base weights (Hugging Face):** [`swiss-ai/Apertus-8B-Instruct-2509`](https://huggingface.co/swiss-ai/Apertus-8B-Instruct-2509), [`swiss-ai/Apertus-70B-Instruct-2509`](https://huggingface.co/swiss-ai/Apertus-70B-Instruct-2509)
- **Definition:** [`gptqmodel/models/definitions/apertus.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/apertus.py)
- **Summary:** Apertus open-weight multilingual decoder.

```text
class ApertusQModel(BaseQModel):
```

## `AXK2QModel`

- **`model_type` key(s):** `axk2`
- **Creator:** SK Telecom (A.X)
- **Base weights (Hugging Face):** [`skt/A.X-K2`](https://huggingface.co/skt/A.X-K2)
- **Traits:** MoE · dynamic experts (`n_routed_experts`)
- **Definition:** [`gptqmodel/models/definitions/axk2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/axk2.py)
- **Summary:** A.X-K2 sparse MoE/MLA model family.

```python
class AXK2QModel(BaseQModel):
    """A.X-K2 (SKT) sparse MoE/MLA model support."""
```

## `BaiChuanQModel`

- **`model_type` key(s):** `baichuan`
- **Creator:** Baichuan
- **Base weights (Hugging Face):** [`baichuan-inc/Baichuan2-13B-Chat`](https://huggingface.co/baichuan-inc/Baichuan2-13B-Chat)
- **Definition:** [`gptqmodel/models/definitions/baichuan.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/baichuan.py)
- **Summary:** Baichuan/Baichuan2 dense decoder family.

```text
class BaiChuanQModel(BaseQModel):
```

## `BailingMoeQModel`

- **`model_type` key(s):** `bailing_moe`, `bailing_hybrid`
- **Creator:** inclusionAI (Ant Group)
- **Base weights (Hugging Face):** [`inclusionAI/Ling-2.6-flash`](https://huggingface.co/inclusionAI/Ling-2.6-flash)
- **Traits:** MoE · dynamic experts (`num_experts`)
- **Definition:** [`gptqmodel/models/definitions/bailing_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/bailing_moe.py)
- **Summary:** Bailing/Ling sparse MoE decoders. The bundled Bailing port selects the hybrid attention variant from the checkpoint config. Its runtime uses `self_attn` for every variant, including Ling-2.6-flash’s low-rank MLA Q/KV projections. See [decoder layout repairs](Model-Definitions-and-Module-Tree#decoder-leaf-coverage-and-layout-repairs).

```text
class BailingMoeQModel(BaseQModel):
```

## `BloomQModel`

- **`model_type` key(s):** `bloom`
- **Creator:** BigScience
- **Base weights (Hugging Face):** [`bigscience/bloom`](https://huggingface.co/bigscience/bloom)
- **Definition:** [`gptqmodel/models/definitions/bloom.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/bloom.py)
- **Summary:** BLOOM multilingual dense model family.
- With `slow_but_exact=True` and `pretraining_tp > 1`, quantization keeps `self_attn.out` and `mlp.down` dense for ordered partial sums. AWQ skips its scale-folding groups in this mode. [BLOOM definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/bloom.py)

```text
class BloomQModel(BaseQModel):
```

## `BrumbyQModel`

- **`model_type` key(s):** `brumby`
- **Creator:** Manifest AI
- **Base weights (Hugging Face):** [`manifestai/Brumby-14B-Base`](https://huggingface.co/manifestai/Brumby-14B-Base), [`manifestai/Brumby-4B-Base`](https://huggingface.co/manifestai/Brumby-4B-Base)
- **Definition:** [`gptqmodel/models/definitions/brumby.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/brumby.py)
- **Summary:** Brumby retentive/attention-hybrid decoder. Brumby-14B-Base supports [standalone INT4 conversion and text generation](Loading-and-Inference#standalone-text-model-support).

```text
class BrumbyQModel(BaseQModel):
```

## `ChatGLMQModel`

- **`model_type` key(s):** `chatglm`
- **Creator:** Zhipu AI / THUDM
- **Base weights (Hugging Face):** [`THUDM/chatglm3-6b`](https://huggingface.co/THUDM/chatglm3-6b), [`THUDM/glm-4-9b`](https://huggingface.co/THUDM/glm-4-9b)
- **Definition:** [`gptqmodel/models/definitions/chatglm.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/chatglm.py)
- **Summary:** Text-only ChatGLM2/3 and GLM-4 dense chat models. The `chatglm` port rejects GLM-4V checkpoints that declare a vision tower. [ChatGLM config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/chatglm/configuration_chatglm.py)
- **Native config:** `initializer_range` defaults to `0.02` and sets the standard deviation for initializing linear and embedding weights. [ChatGLM initialization](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/chatglm/modeling_chatglm.py)

```text
class ChatGLMQModel(BaseQModel):
```

## `CloverMoeQModel`

- **Model type** `clover_moe`
- **Example checkpoint** [`Diffuspace/Clover-35B-A3B-Preview`](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview)
- **Definition** [`gptqmodel/models/definitions/clover_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/clover_moe.py)
- **Projection coverage** Clover MoE combines full and linear attention with routed and shared experts. The plan targets full-attention `q`, `k`, `v`, linear-attention `fused_qkv` and `gate`, both attention outputs and the expert MLPs. The convolution, decay and update-rate projections and router stay at source precision. AWQ uses plain quantization without scale folding.

## `CodeGenQModel`

- **`model_type` key(s):** `codegen`
- **Creator:** Salesforce
- **Base weights (Hugging Face):** [`Salesforce/codegen-2B-multi`](https://huggingface.co/Salesforce/codegen-2B-multi)
- **Definition:** [`gptqmodel/models/definitions/codegen.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/codegen.py)
- **Summary:** CodeGen code-generation decoder family.
- **Module paths.** Under `transformer.h.<layer>`, use `self_attn.fused_qkv`, `self_attn.out`, `mlp.up`, `mlp.down`, and `input_layernorm` in the module plan. The published checkpoint uses `qkv_proj`, `out_proj`, `fc_in`, `fc_out`, and `ln_1`. The embedding and final norm map between runtime `token_embedding` / `final_layernorm` and checkpoint `wte` / `ln_f`. [CodeGen loading aliases](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/codegen/modeling_codegen.py)

```text
class CodeGenQModel(BaseQModel):
```

## `Cohere2MoeQModel`

- **`model_type` key(s):** `cohere2_moe`
- **Creator:** Cohere
- **Base weights (Hugging Face):** [`CohereLabs/c4ai-command-a-03-2025`](https://huggingface.co/CohereLabs/c4ai-command-a-03-2025), [`CohereLabs/command-a-vision-07-2025`](https://huggingface.co/CohereLabs/command-a-vision-07-2025)
- **Traits:** MoE · dynamic experts (`num_experts`)
- **Definition:** [`gptqmodel/models/definitions/cohere2_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/cohere2_moe.py)
- **Summary:** Cohere Command A mixture-of-experts models.

```text
class Cohere2MoeQModel(BaseQModel):
```

## `CohereCompassQModel`

- **`model_type` key(s):** `cohere_compass`
- **Creator:** Cohere
- **Base weights (Hugging Face):** _no public checkpoint located — partner/internal checkpoints only_
- **Definition:** [`gptqmodel/models/definitions/cohere_compass.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/cohere_compass.py)
- **Summary:** Cohere Compass VLM adapter (North Micro Vision); partner checkpoint, no public HF base weights located.
- **Native text config:** `use_qk_norm` defaults to `false`. Set it to `true` for checkpoints with query/key normalization weights. [Cohere Compass config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/cohere_compass/configuration_cohere_compass.py)

```python
class CohereCompassQModel(BaseQModel):
    """Cohere Compass VLM adapter used by North Micro Vision."""
```

## `DbrxConvertedQModel`

- **`model_type` key(s):** `dbrx_converted`
- **Creator:** Databricks
- **Base weights (Hugging Face):** [`alpindale/dbrx-instruct`](https://huggingface.co/alpindale/dbrx-instruct)
- **Definition:** [`gptqmodel/models/definitions/dbrx_converted.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/dbrx_converted.py)
- **Summary:** DBRX in the converted (transformers-native) layout. Routed experts expand from `ffn_config.moe_num_experts`; attention norms and router weights remain dense. The original `databricks/*` repos were removed; the link is a community mirror.

```text
class DbrxConvertedQModel(BaseQModel):
```

## `DbrxQModel`

- **`model_type` key(s):** `dbrx`
- **Creator:** Databricks
- **Base weights (Hugging Face):** [`alpindale/dbrx-instruct`](https://huggingface.co/alpindale/dbrx-instruct)
- **Definition:** [`gptqmodel/models/definitions/dbrx.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/dbrx.py)
- **Summary:** DBRX original MoE layout. The original `databricks/*` repos were removed; the link is a community mirror.
- **Module paths.** The native original-layout model registers `norm_attn_norm.self_attn.fused_qkv`. The converted model registers split `q`, `k`, and `v` projections under `norm_attn_norm.self_attn`. [Original DBRX port](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/dbrx/modeling_dbrx.py) · [Converted DBRX definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/dbrx_converted.py)
- **Standalone:** [Calibrated GPTQ conversion](Loading-and-Inference#dbrx-and-raon1-mini-text) accepts original and split DBRX safetensors and emits the split layout.

```text
class DbrxQModel(BaseQModel):
```

## `DeciLMQModel`

- **`model_type` key(s):** `deci`, `nemotron-nas`
- **Creator:** Deci / NVIDIA
- **Base weights (Hugging Face):** [`Deci/DeciLM-7B`](https://huggingface.co/Deci/DeciLM-7B), [`Deci/DeciLM-6b-instruct`](https://huggingface.co/Deci/DeciLM-6b-instruct), [`nvidia/Llama-3_1-Nemotron-Ultra-253B-v1`](https://huggingface.co/nvidia/Llama-3_1-Nemotron-Ultra-253B-v1)
- **Definition:** [`gptqmodel/models/definitions/decilm.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/decilm.py)
- **Summary:** DeciLM and NVIDIA Nemotron-NAS variable-depth decoders sharing this layout.

```text
class DeciLMQModel(LlamaQModel):
```

## `DecisionTransformerQModel`

- **`model_type` key(s):** `decision_transformer`
- **Definition:** [`gptqmodel/models/definitions/decision_transformer.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/decision_transformer.py)
- **Summary:** Offline-RL Decision Transformer loaded through `AutoModel`, not a causal-LM loader. Source and quantized loads skip tokenizer construction. GPTQ targets attention/MLP projections in `encoder.h.#`; `embed_*`/`predict_*` heads and norms remain native. Supply already-batched named tensor rows, not text or token IDs; see [tensor calibration](Quantization-Lifecycle#tensor-input-models-decision-transformer). AWQ and projection fusion are not qualified by this support addition.

```text
class DecisionTransformerQModel(BaseQModel):
```

## `DeepSeekOCR2QModel`

- **`model_type` key(s):** `deepseek_ocr2`
- **Creator:** DeepSeek
- **Base weights (Hugging Face):** [`deepseek-ai/DeepSeek-OCR-2`](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2)
- **Traits:** MoE · dynamic experts (`n_routed_experts`)
- **Definition:** [`gptqmodel/models/definitions/deepseek_ocr2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/deepseek_ocr2.py)
- **Summary:** DeepSeek-OCR-2 document/OCR model.

```text
class DeepSeekOCR2QModel(BaseQModel):
```

## `DeepSeekV2QModel`

- **`model_type` key(s):** `deepseek_v2`
- **Creator:** DeepSeek
- **Base weights (Hugging Face):** [`deepseek-ai/DeepSeek-V2`](https://huggingface.co/deepseek-ai/DeepSeek-V2), [`deepseek-ai/DeepSeek-V2-Lite`](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite)
- **Traits:** MoE · dynamic experts (`n_routed_experts`)
- **Definition:** [`gptqmodel/models/definitions/deepseek_v2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/deepseek_v2.py)
- **Summary:** DeepSeek-V2 MLA + MoE models. When the checkpoint enables `norm_topk_prob` and selects more than one expert per token, the bundled router normalizes the selected probabilities before multiplying by `routed_scaling_factor`. See the [DeepSeek-V2 port](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/deepseek_v2/modeling_deepseek_v2.py#L49-L53).

```text
class DeepSeekV2QModel(BaseQModel):
```

The DeepSeek V2 forward pass accepts a non-offloaded `DynamicCache` from `gptqmodel.models.ports.runtime.cache` through `cache=`. Start with an empty cache or supply one `DynamicLayer` per decoder layer, all with the same prefix length. For lazy creation, use `DynamicLayer` as the factory. Transformers caches and subclasses of `DynamicCache` or `DynamicLayer` raise `TypeError` before the first cache update. [Cache validation](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/deepseek_v2/modeling_deepseek_v2.py#L87-L124)

The native DeepSeek V2, V3 and V3.2, GLM4 MoE Lite, GLM MoE DSA, LongCat Flash, and MiniCPM3 configs expose `latent_projection` for RoPE Q/K, non-RoPE Q/K, and V head widths and for query and KV ranks. Checkpoint JSON uses `qk_rope_head_dim`, `qk_nope_head_dim`, `v_head_dim`, `q_lora_rank`, and `kv_lora_rank`. DeepSeek V2 and V3 preserve an explicit `q_lora_rank: null` for direct query projection. [MLA projection fields](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/mla_config.py) · [Native config coverage](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/tests/test_native_latent_projection.py)

DeepSeek V2, V3, and OCR-2 native configs expose grouped routing through `expert_selection`. Checkpoint JSON keeps the original routing fields, including `n_group`, `topk_group`, `num_experts_per_tok`, and `routed_scaling_factor`. V2 and V3 also include `norm_topk_prob` in the group. [Expert selection fields](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/expert_selection.py)

## `DeepSeekV32QModel`

- **`model_type` key(s):** `deepseek_v32`
- **Creator:** DeepSeek
- **Base weights (Hugging Face):** [`deepseek-ai/DeepSeek-V3.2-Exp`](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp)
- **Traits:** MoE · dynamic experts (`n_routed_experts`)
- **Definition:** [`gptqmodel/models/definitions/deepseek_v32.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/deepseek_v32.py)
- **Summary:** DeepSeek-V3.2 MLA/DSA model with dense and routed/shared-MoE layers.

```python
class DeepSeekV32QModel(BaseQModel):
    """DeepSeek-V3.2 MLA/DSA model with dense and routed/shared-MoE layers."""
```

## `DeepSeekV3QModel`

- **`model_type` key(s):** `kimi_k2`, `deepseek_v3`
- **Creator:** DeepSeek
- **Base weights (Hugging Face):** [`deepseek-ai/DeepSeek-V3-0324`](https://huggingface.co/deepseek-ai/DeepSeek-V3-0324), [`deepseek-ai/DeepSeek-V3.1`](https://huggingface.co/deepseek-ai/DeepSeek-V3.1)
- **Traits:** MoE · dynamic experts (`n_routed_experts`)
- **Definition:** [`gptqmodel/models/definitions/deepseek_v3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/deepseek_v3.py)
- **Summary:** DeepSeek-V3.x MLA + MoE models; `kimi_k2` (Kimi K2) reuses the DeepSeek-V3 layout.

```text
class DeepSeekV3QModel(BaseQModel):
```

## `DeepSeekV4QModel`

- **`model_type` key(s):** `deepseek_v4`
- **Creator:** DeepSeek
- **Base weights (Hugging Face):** [`deepseek-ai/DeepSeek-V4-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash), [`deepseek-ai/DeepSeek-V4-Pro`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro)
- **Traits:** dynamic experts (`n_routed_experts`)
- **Definition:** [`gptqmodel/models/definitions/deepseek_v4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/deepseek_v4.py)
- **Summary:** DeepSeek V4 generation MLA models. See [AWQ scale folding](AWQ#scaling-groups-follow-actual-data-flow) for the attention projections that stay outside the `input_layernorm` fold.

```text
class DeepSeekV4QModel(DeepSeekV3QModel):
```

## `DeepSeekV41FlashQModel`

- **`model_type` key(s):** `deepseek_v41`
- **Creator:** DeepSeek
- **Base weights (Hugging Face):** [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash), [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
- **Definition:** [`gptqmodel/models/definitions/deepseek_v41_flash.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/deepseek_v41_flash.py)
- **Summary:** Published block-32 FP8/FP4 text and image-to-text checkpoints, separate dSpark execution, and selected-projection GPTQ or routed-expert EXL3 (`q4nx`, `3inst`, `mcg`, `mul1`). See [the loading guide and inventory](DeepSeek-V4.1-Flash-Module-Inventory).

## `DeepSeekVLQModel`

- **`model_type` key(s):** `deepseek_vl`
- **Creator:** DeepSeek
- **Base weights (Hugging Face):** [`deepseek-ai/deepseek-vl-1.3b-base`](https://huggingface.co/deepseek-ai/deepseek-vl-1.3b-base)
- **Definition:** [`gptqmodel/models/definitions/deepseek_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/deepseek_vl.py)
- **Summary:** DeepSeek-VL vision-language model.

```text
class DeepSeekVLQModel(BaseQModel):
```

## `DeepSeekVLV2QModel`

- **`model_type` key(s):** `deepseek_vl_v2`
- **Creator:** DeepSeek
- **Base weights (Hugging Face):** [`deepseek-ai/deepseek-vl2`](https://huggingface.co/deepseek-ai/deepseek-vl2)
- **Traits:** MoE · dynamic experts (`n_routed_experts`)
- **Definition:** [`gptqmodel/models/definitions/deepseek_vl_v2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/deepseek_vl_v2.py)
- **Summary:** DeepSeek-VL2 MoE vision-language model.
- [Standalone DeepSeek-VL2 conversion and image inputs](Loading-and-Inference#deepseek-vl2-prepared-image-tiles)

```text
class DeepSeekVLV2QModel(BaseQModel):
```

## `DiffusionGemmaQModel`

- **`model_type` key(s):** `diffusion_gemma`
- **Creator:** Google DeepMind
- **Base weights (Hugging Face):** [`google/diffusiongemma-26B-A4B-it`](https://huggingface.co/google/diffusiongemma-26B-A4B-it). See [standalone conversion and generation](Loading-and-Inference#diffusiongemma-diffusion-generation).
- **Traits:** dynamic experts (`num_experts`)
- **Definition:** [`gptqmodel/models/definitions/diffusion_gemma.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/diffusion_gemma.py)
- **Summary:** Quantization requires tied encoder/decoder text weights. GPT-QModel quantizes the encoder and shares those modules with the decoder. A saved quantized checkpoint stores the encoder-owned weights; on reload, the decoder's shared modules and dense parameter aliases are reattached before checkpoint validation and loading. A checkpoint declaring `tie_word_embeddings=False` can be loaded without quantizing; the independent stacks remain separate, and quantization raises `NotImplementedError`.

```python
class DiffusionGemmaQModel(BaseQModel):
    """Quantization definition for native Transformers DiffusionGemma checkpoints."""
```

## `DoryQModel`

- **Model type** `dory`
- **Definition** [`gptqmodel/models/definitions/dory.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/dory.py)
- Gated spherical causal decoder. The plan targets attention and MLP projections. AWQ runs without scale folding.

## `Dots3NoteQModel`

- **`model_type` key:** `dots3_note`
- **Base weights (Hugging Face):** [BF16 Preview](https://huggingface.co/dots-studio/dots3-note-prev), [FP8 Preview](https://huggingface.co/dots-studio/dots3-note-prev-fp8)
- **Standalone runtime:** [INT4 conversion and text or prepared-media decoding](Loading-and-Inference#dots3-note-prepared-media). The text-only layout uses `dots3_note_text`.
- **Definition:** [`gptqmodel/models/definitions/dots3_note.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/dots3_note.py)
- **Summary:** The bundled text-only port handles dense first layers and shared experts. Separate routed gate/up/down expert modules preserve native checkpoint names and weighted top-k dispatch for EXL3 capture. Routers stay unquantized. Audio, vision, and declared MTP tensors pass through in their source representation. See [AWQ scale folding](AWQ#scaling-groups-follow-actual-data-flow) for the per-head gate and indexer projections.
- **Checkpoint compatibility:** The bundled port stores the stacked routed-expert down projection under the published `down_proj` name and exposes it through the canonical `down` accessor. This fixes recursive lookup of the expert tensor. [Routed-expert tensor storage](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/dots3_note/modeling_dots3_note.py#L122-L132)
- Rotary embeddings initialize for attention types declared in `layer_types` that have RoPE parameters. Indexed-attention-only checkpoints can load with an unused `sliding_attention` entry in `rope_parameters`. [Dots3 Note rotary initialization](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/dots3_note/modeling_dots3_note.py)
- **Sparse indexer:** `indexer.weights_proj` stays dense and preserves its checkpoint FP32 precision. [Dots3 Note definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/dots3_note.py)

```python
class Dots3NoteQModel(BaseQModel):
    layer_modules_strict = False
    dynamic_expert_index = "n_routed_experts"
    pre_lm_head_norm_module = "model.norm"
    rotary_embedding = "model.rotary_emb"
    # Module tree and load/recovery hooks are in the linked definition.
```

## `Dots1QModel`

- **`model_type` key(s):** `dots1`
- **Creator:** dots studio (Xiaohongshu)
- **Base weights (Hugging Face):** [`dots-studio/dots.llm1.base`](https://huggingface.co/dots-studio/dots.llm1.base), [`rednote-hilab/dots.llm1.inst`](https://huggingface.co/rednote-hilab/dots.llm1.inst)
- **Traits:** MoE · dynamic experts (`n_routed_experts`)
- **Definition:** [`gptqmodel/models/definitions/dots1.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/dots1.py)
- **Summary:** dots.llm1 decoder with dense, routed expert, and shared expert projections. The base and instruction releases support [standalone INT4 conversion and inference](Loading-and-Inference#dotsllm1-and-k-exaone-text).
- **Native config:** When `head_dim` is omitted or `null`, the port derives it from `hidden_size // num_attention_heads` after applying load-time overrides. [dots.llm1 config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/dots1/configuration_dots1.py)

```text
class Dots1QModel(BaseQModel):
```

## `DotsOCRQModel`

- **Model type** `dots_ocr`
- **Example checkpoint** [`dots-studio/dots.ocr`](https://huggingface.co/dots-studio/dots.ocr)
- **Definition** [`gptqmodel/models/definitions/dots_ocr.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/dots_ocr.py)
- **Projection coverage** dots.ocr targets the text decoder’s `self_attn.{q,k,v,out}` and `mlp.{gate,up,down}`. The vision tower stays dense. AWQ uses plain quantization without scale folding.

## `DreamQModel`

- **`model_type` key(s):** `dream`
- **Creator:** Dream team (HKU / Huawei Noah)
- **Base weights (Hugging Face):** [`Dream-org/Dream-v0-Instruct-7B`](https://huggingface.co/Dream-org/Dream-v0-Instruct-7B)
- **Definition:** [`gptqmodel/models/definitions/dream.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/dream.py)
- **Summary:** Dream diffusion language model. Released Dream-v0 checkpoints load with the bundled tokenizer and the default `trust_remote_code=False`. [Tokenizer files and selection](HuggingFace-Integration#tokenizer-normalization)
- **Native config:** `head_dim` resolves to `hidden_size // num_attention_heads`. This division must be exact, the resulting width must be even, and any explicit `head_dim` must match it. [Dream config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/dream/configuration_dream.py)
- **Standalone runtime:** [INT4 conversion and diffusion generation](Loading-and-Inference#dream-v0-diffusion-generation) for the Dream v0 Base and Instruct releases.

```text
class DreamQModel(LlamaQModel):
```

## `ErgoQModel`

- **Model type** `ergo`
- **Definition** [`gptqmodel/models/definitions/ergo.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ergo.py)
- The plan covers attention, dense MLP and shared-expert projections. It preserves stacked routed-expert weights in their checkpoint representation, including MXFP4, and leaves the router outside quantization.
- **Native config:** When `head_dim` is omitted, the port derives it from `hidden_size // num_attention_heads` for rotary initialization. [Ergo config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/ergo/configuration_ergo.py)

## `Ernie4_5_MoeQModel`

- **`model_type` key(s):** `ernie4_5_moe`
- **Creator:** Baidu
- **Base weights (Hugging Face):** [`baidu/ERNIE-4.5-21B-A3B-PT`](https://huggingface.co/baidu/ERNIE-4.5-21B-A3B-PT)
- **Traits:** dynamic experts (`moe_num_experts`)
- **Definition:** [`gptqmodel/models/definitions/ernie4_5_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ernie4_5_moe.py)
- **Summary:** ERNIE 4.5 text MoE. The quantization plan groups `self_attn.q`, `self_attn.k`, and `self_attn.v` together and quantizes `self_attn.out` in a separate subset.
- **Standalone inference** [ERNIE 4.5 text loading and conversion](Loading-and-Inference#ernie-45-text).

```text
class Ernie4_5_MoeQModel(BaseQModel):
```

## `Ernie4_5_VLMoeQModel`

- **`model_type` key(s):** `ernie4_5_moe_vl`, `ernie4_5_vl_moe`
- **Creator:** Baidu
- **Base weights (Hugging Face):** [`baidu/ERNIE-4.5-VL-28B-A3B-PT`](https://huggingface.co/baidu/ERNIE-4.5-VL-28B-A3B-PT)
- **Definition:** [`gptqmodel/models/definitions/ernie4_5_vl_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ernie4_5_vl_moe.py)
- **Summary:** ERNIE 4.5 VL multimodal MoE. Both text and vision routed-expert families expand from `moe_num_experts`; modality routers and score-correction bias remain dense. See [expert coverage](Multimodal-and-MoE-Models#definition-side-expert-metadata).
- **Standalone inference** [ERNIE 4.5 VL conversion and prepared media inputs](Loading-and-Inference#ernie-45-vl-moe-prepared-images-and-video).

```text
class Ernie4_5_VLMoeQModel(BaseQModel):
```

## `Ernie4_5QModel`

- **`model_type` key(s):** `ernie4_5`
- **Creator:** Baidu
- **Base weights (Hugging Face):** [`baidu/ERNIE-4.5-0.3B-Base-PT`](https://huggingface.co/baidu/ERNIE-4.5-0.3B-Base-PT)
- **Definition:** [`gptqmodel/models/definitions/ernie4_5.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ernie4_5.py)
- **Summary:** ERNIE 4.5 dense decoder.
- **Standalone inference and calibration** [ERNIE 4.5 text loading and conversion](Loading-and-Inference#ernie-45-text).

```text
class Ernie4_5QModel(LlamaQModel):
```

## `Ernie5_5QModel`

- **Model type** `ernie5_5_moe`
- **Example checkpoint** [`baidu/ERNIE-5.5-Flash-Preview`](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview)
- **Definition** [`gptqmodel/models/definitions/ernie5_5.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ernie5_5.py)
- **Projection coverage** ERNIE 5.5 Flash Preview supports text and uses its built-in module tree with the auto or Torch backend. Start from the published checkpoint with GPTQ or GPTQ v2. AWQ and adapters are unsupported.
- **Reloading** `GPTQModel.load()` accepts GPTQ_V2 exports, including older checkpoints that packed each attention head of `wkv_b` separately. For new runs, select the whole projection by its decoder path, such as `layers.1.self_attn.wkv_b`.
- Pass a `CalibrationConfig` with token rows and a nonempty list of unique projection paths, for example `model.quantize(calibration, projections=["layers.0.self_attn.wq_a"])`. The dataset must exercise each selected projection, including any routed expert you select. [Projection selection](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/ernie5_5/gptq.py)

## `Exaone4_5QModel`

- **`model_type` key(s):** `exaone4_5`
- **Creator:** LG AI Research
- **Base weights (Hugging Face):** [`LGAI-EXAONE/EXAONE-4.5-33B`](https://huggingface.co/LGAI-EXAONE/EXAONE-4.5-33B)
- **Definition:** [`gptqmodel/models/definitions/exaone4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/exaone4.py)
- **Summary:** EXAONE 4.5 decoder.

```python
class Exaone4_5QModel(BaseQwen3VLGPTQ):
    """Quantization layout for the EXAONE 4.5 vision-language model."""
```

## `Exaone4QModel`

- **`model_type` key(s):** `exaone4`, `exaone4_5_text`
- **Creator:** LG AI Research
- **Base weights (Hugging Face):** [`LGAI-EXAONE/EXAONE-4.0-32B`](https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-32B)
- **Definition:** [`gptqmodel/models/definitions/exaone4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/exaone4.py)
- **Summary:** EXAONE 4.x hybrid-attention decoder.

```text
class Exaone4QModel(BaseQModel):
```

## `ExaoneMoeQModel`

- **`model_type` key(s):** `exaone_moe`
- **Creator:** LG AI Research
- **Traits:** MoE · dynamic experts (`num_experts`)
- **Definition:** [`gptqmodel/models/definitions/exaone_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/exaone_moe.py)
- **Summary:** K-EXAONE text decoder with dense MLPs and shared and routed SwiGLU experts. The [standalone decoder](Loading-and-Inference#dotsllm1-and-k-exaone-text) supports [K-EXAONE 236B-A23B](https://huggingface.co/LGAI-EXAONE/K-EXAONE-236B-A23B) and [K-EXAONE 2.0 750B-A37B](https://huggingface.co/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B).

## `ExaOneQModel`

- **`model_type` key(s):** `exaone`
- **Creator:** LG AI Research
- **Base weights (Hugging Face):** [`LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct`](https://huggingface.co/LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct)
- **Definition:** [`gptqmodel/models/definitions/exaone.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/exaone.py)
- **Summary:** EXAONE 3.x dense decoder. The loader resolves both the released `transformer.h.*` tensor names and the native `model.layers.*` layout.

```text
class ExaOneQModel(BaseQModel):
```

## `FalconH1QModel`

- **`model_type` key(s):** `falcon_h1`
- **Creator:** Technology Innovation Institute (TII)
- **Base weights (Hugging Face):** [`tiiuae/falcon-h1-7b-base`](https://huggingface.co/tiiuae/falcon-h1-7b-base)
- **Definition:** [`gptqmodel/models/definitions/falcon_h1.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/falcon_h1.py)
- **Summary:** Falcon-H1 hybrid attention/SSM decoder. Loading through `GPTQModel.load()` preserves the SSM transition parameter `mamba.A_log` in FP32 when the model uses FP16 or BF16. [Native dtype policy](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/falcon_h1/modeling_falcon_h1.py)

```text
class FalconH1QModel(BaseQModel):
```

## `FalconMambaQModel`

- **`model_type` key(s):** `falcon_mamba`
- **Creator:** Technology Innovation Institute (TII)
- **Base weights (Hugging Face):** [`tiiuae/falcon-mamba-7b`](https://huggingface.co/tiiuae/falcon-mamba-7b)
- **Definition:** [`gptqmodel/models/definitions/falcon_mamba.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/falcon_mamba.py)
- **Summary:** Falcon-Mamba state-space decoder, distinct from the dense Falcon decoder.

```text
class FalconMambaQModel(BaseQModel):
```

## `FalconQModel`

- **`model_type` key(s):** `falcon`
- **Creator:** Technology Innovation Institute (TII)
- **Base weights (Hugging Face):** [`tiiuae/falcon-40b`](https://huggingface.co/tiiuae/falcon-40b)
- **Definition:** [`gptqmodel/models/definitions/rw.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/rw.py)
- **Summary:** Selects the two-norm decoder tree when `parallel_attn` is true and `num_ln_in_parallel_attn=2`, or when the count is unset and `new_decoder_architecture=True` in parallel mode. AWQ uses separate `ln_attn` and `ln_mlp` scale sources for the two branches. The single-norm parallel variant still shares `input_layernorm`.

```text
class FalconQModel(RwgQModel):
```

## `FlintQModel`

- **`model_type` key(s):** `flint`
- **Creator:** RecursiveSI
- **Base weights (Hugging Face):** [`RecursiveSI/flint`](https://huggingface.co/RecursiveSI/flint)
- **Traits:** MoE · dynamic experts (`num_experts`)
- **Definition:** [`gptqmodel/models/definitions/flint.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/flint.py)
- **Summary:** RecursiveSI Flint hybrid-attention MoE model.

```python
class FlintQModel(BaseQModel):
    """RecursiveSI Flint hybrid-attention MoE model."""
```

## `Gemma2QModel`

- **`model_type` key(s):** `gemma2`
- **Creator:** Google
- **Base weights (Hugging Face):** [`google/gemma-2-27b-it`](https://huggingface.co/google/gemma-2-27b-it)
- **Definition:** [`gptqmodel/models/definitions/gemma2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gemma2.py)
- **Summary:** Gemma 2 dense decoder. Its explicit module tree keeps pre/post-feed-forward norms unquantized. Quantized models with more than 42 decoder layers (the 27B layout) require vLLM/SGLang with FlashInfer; an unsupported wrapper raises the documented `ValueError`, while an unquantized wrapper warns.

```text
class Gemma2QModel(LlamaQModel):
```

## `Gemma3ForConditionalGenerationGPTQ`

- **`model_type` key(s):** `gemma3`
- **Creator:** Google
- **Base weights (Hugging Face):** [`google/gemma-3-27b-it`](https://huggingface.co/google/gemma-3-27b-it)
- **Definition:** [`gptqmodel/models/definitions/gemma3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gemma3.py)
- **Summary:** Gemma 3 multimodal checkpoints (vision + text). The decoder tree preserves Q/K and pre/post-feed-forward norm weights as non-quantized leaves, using the same decoder declarations as the text model.

```text
class Gemma3ForConditionalGenerationGPTQ(BaseQModel):
```

## `Gemma3nForConditionalGenerationGPTQ`

- **`model_type` key(s):** `gemma3n`
- **Creator:** Google
- **Base weights (Hugging Face):** [`google/gemma-3n-E4B-it`](https://huggingface.co/google/gemma-3n-E4B-it)
- **Definition:** [`gptqmodel/models/definitions/gemma3n.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gemma3n.py)
- **Summary:** Gemma 3n multimodal checkpoints.

```text
class Gemma3nForConditionalGenerationGPTQ(BaseQModel):
```

## `Gemma3nTextQModel`

- **`model_type` key(s):** `gemma3n_text`
- **Creator:** Google
- **Base weights (Hugging Face):** [`google/gemma-3n-E4B-it`](https://huggingface.co/google/gemma-3n-E4B-it)
- **Definition:** [`gptqmodel/models/definitions/gemma3n.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gemma3n.py)
- **Summary:** Gemma 3n text decoder (MatFormer).
- **Native config:** `config.ple` groups per-layer input vocabulary and width. The separate `config.altup` group holds alternate-stream prediction settings. Checkpoint JSON keeps flat fields such as `vocab_size_per_layer_input` and `hidden_size_per_layer_input`. The flat AltUp fields default to `altup_num_inputs=4`, `altup_active_idx=0`, `altup_coef_clip=120.0`, and `altup_correct_scale=true`. [Gemma 3n config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/gemma3n/configuration_gemma3n.py) · [AltUp fields](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/gemma3n_altup_config.py)

```text
class Gemma3nTextQModel(LlamaQModel):
```

## `Gemma3QModel`

- **`model_type` key(s):** `gemma3_text`
- **Creator:** Google
- **Base weights (Hugging Face):** [`google/gemma-3-27b-it`](https://huggingface.co/google/gemma-3-27b-it)
- **Definition:** [`gptqmodel/models/definitions/gemma3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gemma3.py)
- **Summary:** Gemma 3 text decoder. Its explicit module tree preserves per-head `self_attn.q_norm`/`k_norm` and pre/post-feed-forward norm weights as non-quantized leaves.

```text
class Gemma3QModel(LlamaQModel):
```

## `Gemma4ForConditionalGenerationGPTQ`

- **`model_type` key(s):** `gemma4`
- **Creator:** Google
- **Base weights (Hugging Face):** [`google/gemma-4-e2b-it`](https://huggingface.co/google/gemma-4-e2b-it)
- **Definition:** [`gptqmodel/models/definitions/gemma4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gemma4.py)
- **Summary:** Quantization definition for composite Gemma 4 checkpoints.
- **Standalone:** [Gemma 4 26B-A4B MoE conversion and generation](Loading-and-Inference#gemma-4-26b-a4b-moe) supports text and prepared vision inputs. Use the [local still-image processor](Loading-and-Inference#prepare-gemma-4-still-images-locally) for raw images.

```python
class Gemma4ForConditionalGenerationGPTQ(BaseQModel):
    """Quantization definition for composite Gemma 4 checkpoints."""
```

## `Gemma4TextQModel`

- **`model_type` key(s):** `gemma4_text`
- **Creator:** Google
- **Base weights (Hugging Face):** [`google/gemma-4-e2b-it`](https://huggingface.co/google/gemma-4-e2b-it)
- **Definition:** [`gptqmodel/models/definitions/gemma4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gemma4.py)
- **Summary:** Gemma 4 text decoder.
- **Native config:** `config.ple` groups per-layer input vocabulary and width. The checkpoint stores them as `vocab_size_per_layer_input` and `hidden_size_per_layer_input`. [Gemma 4 config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/gemma4/configuration_gemma4.py)

```python
class Gemma4TextQModel(LlamaQModel):
    """Quantization definition for text-only Gemma 4 checkpoints."""
```

## `Gemma4UnifiedForConditionalGenerationGPTQ`

- **`model_type` key(s):** `gemma4_unified`
- **Creator:** Google
- **Base weights (Hugging Face):** [`google/gemma-4-e4b-it`](https://huggingface.co/google/gemma-4-e4b-it)
- **Definition:** [`gptqmodel/models/definitions/gemma4_unified.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gemma4_unified.py)
- **Summary:** Quantization definition for Gemma 4 unified (multimodal) checkpoints.

```python
class Gemma4UnifiedForConditionalGenerationGPTQ(BaseQModel):
    """Quantization definition for Gemma 4 unified (multimodal) checkpoints."""
```

## `Gemma4UnifiedTextQModel`

- **`model_type` key(s):** `gemma4_unified_text`
- **Creator:** Google
- **Base weights (Hugging Face):** [`google/gemma-4-e4b-it`](https://huggingface.co/google/gemma-4-e4b-it)
- **Definition:** [`gptqmodel/models/definitions/gemma4_unified.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gemma4_unified.py)
- **Summary:** Gemma 4 unified text decoder.

```python
class Gemma4UnifiedTextQModel(BaseQModel):
    """Quantization definition for text-only Gemma 4 unified checkpoints (``gemma4_unified_text``)."""
```

## `GLM4MoEGPTQ`

- **`model_type` key(s):** `glm4_moe`
- **Creator:** Z.ai (Zhipu)
- **Base weights (Hugging Face):** [`zai-org/GLM-4.5-Air`](https://huggingface.co/zai-org/GLM-4.5-Air), [`zai-org/GLM-4.7-Flash`](https://huggingface.co/zai-org/GLM-4.7-Flash)
- **Traits:** MoE · dynamic experts (`n_routed_experts`)
- **Definition:** [`gptqmodel/models/definitions/glm4_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/glm4_moe.py)
- **Summary:** GLM-4.x text MoE models.

```text
class GLM4MoEGPTQ(BaseQModel):
```

## `GigaChat35QModel`

- **Model type** `gigachat3_5`
- **Example checkpoint** [`ai-sage/GigaChat3.5-432B-A28B`](https://huggingface.co/ai-sage/GigaChat3.5-432B-A28B)
- **Definition** [`gptqmodel/models/definitions/gigachat35.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gigachat35.py)
- **Projection coverage** GigaChat 3.5 combines multi-head latent attention (MLA) and gated DeltaNet (GDN) layers with dense and MoE blocks. The plan reads the routed expert count from `n_routed_experts`. It quantizes `in_proj_qkvz` and `out` in GDN layers while keeping `in_proj_ba`, convolution, recurrent parameters and norms at source precision.
- **FP8 loading** The [loader](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/loader.py#L2113-L2127) reads checkpoint headers to select projections with `F8_E4M3` or `F8_E5M2` weights. Loading fails if none match a model module.
- **AWQ** The definition supports plain packing and skips scale folding.

## `GigaChat4QModel`

- **Model type** `gigachat4`
- **Example checkpoint** [`ai-sage/GigaChat4-37B-A4B`](https://huggingface.co/ai-sage/GigaChat4-37B-A4B)
- **Definition** [`gptqmodel/models/definitions/gigachat4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gigachat4.py)
- **Projection coverage** GigaChat 4 targets latent attention projections and the gated DeltaNet `in_proj_qkvz` and `out` linears. GPTQ and AWQ keep the sparse attention indexer, normalization gates and recurrent state at source precision. FP8 loading uses checkpoint headers to identify packed modules, including `indexer.q`. AWQ uses plain quantization without scale folding.
- The published weights carry a [noncommercial license](https://huggingface.co/ai-sage/GigaChat4-37B-A4B/blob/1b4ca599016ae8171b67e288811146219c93eea7/LICENSE.txt).

## `Glm4MoeLiteQModel`

- **`model_type` key(s):** `glm4_moe_lite`
- **Creator:** Z.ai (Zhipu)
- **Base weights (Hugging Face):** [`zai-org/GLM-4.5-Air`](https://huggingface.co/zai-org/GLM-4.5-Air)
- **Traits:** MoE · dynamic experts (`n_routed_experts`)
- **Definition:** [`gptqmodel/models/definitions/glm4_moe_lite.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/glm4_moe_lite.py)
- **Summary:** GLM-4 MoE lite variant.

```text
class Glm4MoeLiteQModel(BaseQModel):
```

## `Glm4vGPTQ`

- **`model_type` key(s):** `glm4v`
- **Creator:** Z.ai (Zhipu)
- **Base weights (Hugging Face):** [`zai-org/GLM-4.6V-Flash`](https://huggingface.co/zai-org/GLM-4.6V-Flash)
- **Definition:** [`gptqmodel/models/definitions/glm4v.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/glm4v.py)
- **Summary:** GLM-4.xV multimodal decoder.
- **Native text config:** `attention_bias` defaults to `true`. When `head_dim` is omitted or `null`, it resolves to `hidden_size // num_attention_heads`. [GLM-4V config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/glm4v/configuration_glm4v.py)

```text
class Glm4vGPTQ(BaseQModel):
```

## `Glm4vMoeQModel`

- **`model_type` key(s):** `glm4v_moe`
- **Creator:** Z.ai (Zhipu)
- **Base weights (Hugging Face):** [`zai-org/GLM-4.5V`](https://huggingface.co/zai-org/GLM-4.5V)
- **Traits:** MoE · dynamic experts (`n_routed_experts`)
- **Definition:** [`gptqmodel/models/definitions/glm4v_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/glm4v_moe.py)
- **Summary:** GLM-4V / GLM-4.5V multimodal MoE.

```text
class Glm4vMoeQModel(Glm4vGPTQ):
```

## `Glm4vMoeTextQModel`

- **`model_type` key(s):** `glm4v_moe_text`
- **Creator:** Z.ai (Zhipu)
- **Base weights (Hugging Face):** [`zai-org/GLM-4.5V`](https://huggingface.co/zai-org/GLM-4.5V)
- **Definition:** [`gptqmodel/models/definitions/glm4v_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/glm4v_moe.py)
- **Summary:** Text decoder of GLM-4V MoE checkpoints.

```text
class Glm4vMoeTextQModel(Glm4vMoeQModel):
```

## `Glm5NextQModel`

- **`model_type` key(s):** `glm5_next`
- **Creator:** Z.ai (Zhipu)
- **Base weights (Hugging Face):** [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash)
- **Traits:** MoE · dynamic experts (`n_routed_experts`)
- **Definition:** [`gptqmodel/models/definitions/glm5_next.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/glm5_next.py)
- **Summary:** GLM-5.3-Flash hybrid KDA/DSA multimodal MoE model. See [standalone conversion and generation](Loading-and-Inference#glm-53-flash-muse-glimmer-and-sensenova-loop).
- **Native config:** An explicit `mlp_layer_types` must list one `dense` or `sparse` entry per layer. When absent, the port uses `first_k_dense_replace` (default `3`) to build the dense prefix. [GLM-5.3 config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/glm5_next/configuration_glm5_next.py)

```python
class Glm5NextQModel(BaseQModel):
    """GLM-5.3-Flash hybrid KDA/DSA multimodal MoE model."""
```

## `GlmASRGPTQ`

- **`model_type` key(s):** `glmasr`
- **Creator:** Z.ai (Zhipu)
- **Base weights (Hugging Face):** [`zai-org/GLM-ASR-Nano-2512`](https://huggingface.co/zai-org/GLM-ASR-Nano-2512)
- **Definition:** [`gptqmodel/models/definitions/glmasr.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/glmasr.py)
- **Summary:** GLM-ASR speech model. Uses `AutoModelForMultimodalLM` for the complete conditional-generation wrapper, with decoder `model.language_model.layers`, rotary state `model.language_model.rotary_emb`, and top-level `lm_head`. For GLM-ASR-Nano-2512, see [standalone transcription with prepared audio](Loading-and-Inference#glm-asr-prepared-audio).

```text
class GlmASRGPTQ(BaseQModel):
```

## `GlmMoeDsaQModel`

- **`model_type` key(s):** `glm_moe_dsa`
- **Creator:** Z.ai (Zhipu)
- **Base weights (Hugging Face):** [`zai-org/GLM-4.7-Flash`](https://huggingface.co/zai-org/GLM-4.7-Flash)
- **Traits:** MoE · dynamic experts (`n_routed_experts`)
- **Definition:** [`gptqmodel/models/definitions/glm_moe_dsa.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/glm_moe_dsa.py)
- **Summary:** GLM MoE variants with deep sparse attention (DSA).
- **EXL3 recovery:** Learned-router coverage follows the `sparse` entries in the resolved `mlp_layer_types` schedule, including explicit schedules with dense layers interleaved. [GLM DSA definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/glm_moe_dsa.py)

```text
class GlmMoeDsaQModel(BaseQModel):
```

## `GlmOCRGPTQ`

- **`model_type` key(s):** `glm_ocr`
- **Creator:** Z.ai (Zhipu)
- **Base weights (Hugging Face):** [`zai-org/GLM-OCR`](https://huggingface.co/zai-org/GLM-OCR)
- **Definition:** [`gptqmodel/models/definitions/glm_ocr.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/glm_ocr.py)
- **Summary:** GLM-OCR document model with Qwen3-VL image+text calibration/capture. Image batches require processor-produced `mm_token_type_ids` for multimodal RoPE; the vision tower remains dense. See [multimodal calibration](Multimodal-and-MoE-Models#glm-ocr-minimax-m3-vl-qwen3-omni-and-nemotron-omni-calibration).
- **Native text config:** The text attention projections are bias-free. The config sets `attention_bias` to `false`, including when an older checkpoint records `true`. When `head_dim` is omitted or `null`, it resolves to `hidden_size // num_attention_heads`. [GLM-OCR config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/glm_ocr/configuration_glm_ocr.py)

```text
class GlmOCRGPTQ(BaseQwen3VLGPTQ):
```

## `GlmQModel`

- **`model_type` key(s):** `glm`, `glm4`
- **Creator:** Zhipu AI
- **Base weights (Hugging Face):** [`THUDM/glm-4-9b`](https://huggingface.co/THUDM/glm-4-9b)
- **Definition:** [`gptqmodel/models/definitions/glm.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/glm.py)
- **Summary:** GLM-4 dense decoder.
- **Native config:** For `glm`, `head_dim` defaults to `128`. An explicit `null` derives the width from `hidden_size // num_attention_heads` after load-time overrides. [GLM config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/glm/configuration_glm.py)

```text
class GlmQModel(BaseQModel):
```

## `GPT2QModel`

- **`model_type` key(s):** `gpt2`, `gpt-sw3`
- **Creator:** OpenAI
- **Base weights (Hugging Face):** [`openai-community/gpt2`](https://huggingface.co/openai-community/gpt2)
- **Definition:** [`gptqmodel/models/definitions/gpt2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gpt2.py)
- **Summary:** GPT-2 dense decoder.
- **Native multiple-choice head:** `GPT2DoubleHeadsModel` applies `summary_first_dropout` (default `0.1`) before the summary projection and `summary_last_dropout` (default `0.0`) after the projection and activation. [GPT-2 config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/gpt2/configuration_gpt2.py)

```text
class GPT2QModel(BaseQModel):
```

## `GptBigCodeQModel`

- **`model_type` key(s):** `gpt_bigcode`
- **Creator:** BigCode
- **Base weights (Hugging Face):** [`bigcode/starcoder`](https://huggingface.co/bigcode/starcoder)
- **Definition:** [`gptqmodel/models/definitions/gpt_bigcode.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gpt_bigcode.py)
- **Summary:** StarCoder (first generation) code model.

```text
class GptBigCodeQModel(BaseQModel):
```

## `GptJQModel`

- **`model_type` key(s):** `gptj`
- **Creator:** EleutherAI
- **Base weights (Hugging Face):** [`EleutherAI/gpt-j-6b`](https://huggingface.co/EleutherAI/gpt-j-6b)
- **Definition:** [`gptqmodel/models/definitions/gptj.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gptj.py)
- **Summary:** GPT-J dense decoder.

```text
class GptJQModel(BaseQModel):
```

## `GptNeoQModel`

- **`model_type` key(s):** `gpt_neo`
- **Creator:** EleutherAI
- **Base weights (Hugging Face):** [`EleutherAI/gpt-neo-1.3B`](https://huggingface.co/EleutherAI/gpt-neo-1.3B)
- **Definition:** [`gptqmodel/models/definitions/gpt_neo.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gpt_neo.py)
- **Summary:** GPT-Neo dense decoder.

```text
class GptNeoQModel(BaseQModel):
```

## `GPTNeoXQModel`

- **`model_type` key(s):** `gpt_neox`
- **Creator:** EleutherAI
- **Base weights (Hugging Face):** [`EleutherAI/gpt-neox-20b`](https://huggingface.co/EleutherAI/gpt-neox-20b), [`EleutherAI/pythia-12b`](https://huggingface.co/EleutherAI/pythia-12b)
- **Definition:** [`gptqmodel/models/definitions/gpt_neox.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gpt_neox.py)
- **Summary:** GPT-NeoX / Pythia dense decoders.

```text
class GPTNeoXQModel(BaseQModel):
```

## `GPTOSSGPTQ`

- **`model_type` key(s):** `gpt_oss`
- **Creator:** OpenAI
- **Base weights (Hugging Face):** [`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b)
- **Traits:** dynamic experts (`num_local_experts`)
- **Definition:** [`gptqmodel/models/definitions/gpt_oss.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gpt_oss.py)
- **Summary:** gpt-oss open-weight MoE models.

```text
class GPTOSSGPTQ(BaseQModel):
```

## `GraniteDoclingQModel`

- **Model type** `granite_docling`
- **Base weights (Hugging Face)** [V2 500M](https://huggingface.co/ibm-granite/granite-docling-v2-500m), [V2 2B](https://huggingface.co/ibm-granite/granite-docling-v2-2b)
- **Definition** [`gptqmodel/models/definitions/granite_docling.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/granite_docling.py)
- Document vision-language model. The plan targets the text decoder, includes DeepStack visual residuals in replay, and uses plain AWQ without scale folding.
- **Standalone runtime** [INT4 conversion and prepared page-tile decoding](Loading-and-Inference#granite-docling-v2-page-tiles).

## `GraniteMoeHybridQModel`

- **`model_type` key(s):** `granitemoehybrid`
- **Creator:** IBM
- **Base weights (Hugging Face):** [`ibm-granite/granite-4.0-h-small`](https://huggingface.co/ibm-granite/granite-4.0-h-small), [`ibm-granite/granite-4.0-tiny-preview`](https://huggingface.co/ibm-granite/granite-4.0-tiny-preview)
- **Traits:** dynamic experts (`num_local_experts`)
- **Definition:** [`gptqmodel/models/definitions/granitemoehybrid.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/granitemoehybrid.py)
- **Summary:** Granite 4.0-h hybrid Mamba/attention + MoE models. Quantizes attention, Mamba input/output, routed-expert, and separate shared-MLP projections; retains Mamba state parameters, convolution, gated norm, and router weights in the checkpoint dtype. AWQ blocks unsafe folds across the SSM and incomplete shared/routed consumer boundaries; see [Granite hybrid AWQ policy](AWQ#scaling-groups-follow-actual-data-flow).

```text
class GraniteMoeHybridQModel(BaseQModel):
```

## `GraniteMoeQModel`

- **`model_type` key(s):** `granitemoe`
- **Creator:** IBM
- **Base weights (Hugging Face):** [`ibm-granite/granite-3.0-1b-a400m-instruct`](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-instruct)
- **Traits:** dynamic experts (`num_local_experts`)
- **Definition:** [`gptqmodel/models/definitions/granitemoe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/granitemoe.py)
- **Summary:** Quantization definition for the Transformers Granite MoE decoder.

```python
class GraniteMoeQModel(BaseQModel):
    """Quantization definition for the Transformers Granite MoE decoder."""
```

## `GraniteMoeSWAQModel`

- **`model_type` key(s):** `granitemoe_swa`
- **Creator:** IBM
- **Base weights (Hugging Face):** [`ibm-granite/granite-swash-3b-a600m`](https://huggingface.co/ibm-granite/granite-swash-3b-a600m)
- **Traits:** MoE · dynamic experts (`num_local_experts`) · full/sliding-window attention
- **Definition:** [`gptqmodel/models/definitions/granitemoe_swa.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/granitemoe_swa.py)
- **Summary:** Sparse Granite SWA decoder. Bundled expert defusing exposes packed routed experts as numbered `gate`, `up`, and `down` linears. The shared MLP stays quantizable. The router, norms, and learnable attention sinks remain in their source dtype. Projection fusion is disabled (`fusable=None`).
- **Standalone inference** [Granite SWASH loading and conversion](Loading-and-Inference#granite-swash).

```python
class GraniteMoeSWAQModel(BaseQModel):
    ...
```

## `GraniteSWAQModel`

- **`model_type` key(s):** `granite_swa`
- **Creator:** IBM
- **Base weights (Hugging Face):** [`ibm-granite/granite-swash-2b`](https://huggingface.co/ibm-granite/granite-swash-2b)
- **Traits:** Dense · full/sliding-window attention
- **Definition:** [`gptqmodel/models/definitions/granite_swa.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/granite_swa.py)
- **Summary:** Reuses the Llama decoder layout for attention and SwiGLU projections. Learnable per-head attention sinks and norms remain in their source dtype. Projection fusion is not admitted (`fusable=None`), because the current executor does not model per-layer window dispatch and post-attention sink scaling.
- **Standalone inference** [Granite SWASH loading and conversion](Loading-and-Inference#granite-swash).

```python
class GraniteSWAQModel(LlamaQModel):
    ...
```

## `GrinMoeQModel`

- **`model_type` key(s):** `grinmoe`
- **Creator:** Microsoft
- **Base weights (Hugging Face):** [`microsoft/Phi-3.5-MoE-instruct`](https://huggingface.co/microsoft/Phi-3.5-MoE-instruct)
- **Traits:** MoE · dynamic experts (`num_local_experts`)
- **Definition:** [`gptqmodel/models/definitions/grinmoe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/grinmoe.py)
- **Summary:** GRIN MoE, released as Phi-3.5-MoE.

```text
class GrinMoeQModel(BaseQModel):
```

## `HrmTextQModel`

- **`model_type` key(s):** `hrm_text`
- **Creator:** Sapient Intelligence
- **Base weights (Hugging Face):** [`sapientinc/HRM-Text-1B`](https://huggingface.co/sapientinc/HRM-Text-1B)
- **Definition:** [`gptqmodel/models/definitions/hrm_text.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/hrm_text.py)
- **Summary:** Hierarchical Reasoning Model text decoder. Calibration captures every L/H invocation in the real recurrent forward, with layer-specific caches rather than a single flattened pass. The capture materializes the complete model; see [calibration lifecycle](Quantization-Lifecycle#stageinputscapture).
- **Standalone inference** [HRM-Text weight-only conversion and PrefixLM generation](Loading-and-Inference#hrm-text).

```text
class HrmTextQModel(BaseQModel):
```

## `HunYuanDenseV1QModel`

- **`model_type` key(s):** `hunyuan_v1_dense`
- **Creator:** Tencent
- **Base weights (Hugging Face):** [`tencent/HunYuan-7B-Instruct`](https://huggingface.co/tencent/HunYuan-7B-Instruct)
- **Definition:** [`gptqmodel/models/definitions/hunyuan_v1_dense.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/hunyuan_v1_dense.py)
- **Summary:** Hunyuan Dense V1 follows a Llama-style decoder layout with per-head Q/K

```python
class HunYuanDenseV1QModel(LlamaQModel):
    """Hunyuan Dense V1 follows a Llama-style decoder layout with per-head Q/K     RMSNorm modules inside attention. Those norms are metadata/base modules for     quantization and should not be replaced by quantized linear kernels."""
```

## `HunYuanMoEV1QModel`

- **`model_type` key(s):** `hunyuan_v1_moe`
- **Creator:** Tencent
- **Base weights (Hugging Face):** [`tencent/Hunyuan-A13B-Instruct`](https://huggingface.co/tencent/Hunyuan-A13B-Instruct)
- **Traits:** MoE · dynamic experts (`num_experts`)
- **Definition:** [`gptqmodel/models/definitions/hunyuan_v1_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/hunyuan_v1_moe.py)
- **Summary:** Hunyuan-A13B MoE (V1 layout).

```text
class HunYuanMoEV1QModel(BaseQModel):
```

## `HunYuanVLQModel`

- **`model_type` key(s):** `hunyuan_vl`
- **Creator:** Tencent
- **Base weights (Hugging Face):** [`tencent/HunyuanOCR` 1.5](https://huggingface.co/tencent/HunyuanOCR/tree/47644ecc4fc854efa4f505155158831f36773ee4) and [1.0](https://huggingface.co/tencent/HunyuanOCR/tree/47644ecc4fc854efa4f505155158831f36773ee4/v1.0)
- **Definition:** [`gptqmodel/models/definitions/hunyuan_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/hunyuan_vl.py)
- **Summary:** Quantization definition for Hunyuan-VL checkpoints. HunyuanOCR 1.5 and 1.0 also support [standalone weight-only conversion and decoding](Loading-and-Inference#hunyuanocr-and-unlimited-ocr-prepared-images).
- **Native text config:** `head_dim` accepts the legacy name `attention_head_dim`. If neither supplies a width, the config derives it from `hidden_size // num_attention_heads` and uses it to validate multimodal RoPE. [Hunyuan-VL config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/hunyuan_vl/configuration_hunyuan_vl.py)
- **Vision position table.** The native port sizes the checkpoint table to `(max_image_size // patch_size) ** 2 + 1` entries. With a 2,048-pixel image limit and 16-pixel patches, the table has 16,385 entries even when the checkpoint declares `max_vit_seq_len=65536`. [Native vision patch embedding](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/hunyuan_vl/modeling_hunyuan_vl.py)

```python
class HunYuanVLQModel(BaseQModel):
    """Quantization definition for native Transformers Hunyuan-VL checkpoints."""
```

## `HymbaQModel`

- **`model_type` key(s):** `hymba`
- **Creator:** NVIDIA
- **Base weights (Hugging Face):** [`nvidia/Hymba-1.5B-Base`](https://huggingface.co/nvidia/Hymba-1.5B-Base)
- **Traits:** MoE
- **Definition:** [`gptqmodel/models/definitions/hymba.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/hymba.py)
- **Summary:** Hymba hybrid attention/Mamba decoder.
- **Calibration** — When memory tokens expand the sequence, Hymba rebuilds token-only `position_ids` sequentially from the cached length. To supply custom positions, include the memory slots in the IDs. [Hymba forward](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/hymba/modeling_hymba.py)

```text
class HymbaQModel(BaseQModel):
```

## `HYV3QModel`

- **`model_type` key(s):** `hy_v3`
- **Creator:** Tencent
- **Base weights (Hugging Face):** [`tencent/Hy3`](https://huggingface.co/tencent/Hy3), [`tencent/Hy3-preview`](https://huggingface.co/tencent/Hy3-preview), [`tencent/Hy3-FP8`](https://huggingface.co/tencent/Hy3-FP8)
- **Traits:** MoE · dynamic experts (`num_experts`)
- **Definition:** [`gptqmodel/models/definitions/hy_v3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/hy_v3.py)
- **Summary:** Hy3 uses a dense first MLP layer followed by sparse MoE layers. The [standalone decoder](Loading-and-Inference#standalone-text-model-support) supports INT4 conversion from BF16 and the published scalar-FP8 layout.
- **Native config:** When `layer_types` is omitted or `null`, Hy3 uses `full_attention` for each layer in the effective `num_hidden_layers`. [Hy3 config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/hy_v3/configuration_hy_v3.py)

```text
class HYV3QModel(BaseQModel):
```

## `HYV4VLQModel`

- **Model type** `hy_v4_vl`
- **Definition** [`gptqmodel/models/definitions/hy_v4_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/hy_v4_vl.py)
- Image/video model with a sparse language decoder. Its replay carries the previous layer's `prev_topk_indices`. See [multimodal calibration](Multimodal-and-MoE-Models#vision-language-ports).
- **Native text config:** `projection_norm_eps` falls back to `rms_norm_eps` when omitted or `null`. The decoder uses it for the low-rank query and KV projection norms. [Hy4 config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/hy_v4_vl/configuration.py)
- **Standalone inference** [Hy4 conversion and prepared media inputs](Loading-and-Inference#hy4-prepared-images-and-video).

## `Inkling2LoopQModel`

- **`model_type` key(s):** `inkling2_loop`
- **Creator:** Thinking Machines Lab
- **Base weights (Hugging Face):** [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
- **Traits:** multimodal · MoE · dynamic experts (`n_routed_experts`)
- **Definition:** [`gptqmodel/models/definitions/inkling2_loop.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/inkling2_loop.py)
- **Summary:** Looped decoder with sliding-window and full attention, a vision tower, and routed experts shipped in NVFP4 and MXFP8. See [Inkling 2 Mini loading and calibration](Multimodal-and-MoE-Models#inkling-2-mini).
- **Native config:** The text config groups vocabulary dimensions under `config.vocabulary`. It distinguishes embedding rows, tokens exposed in logits, and physical LM-head rows. Checkpoint JSON uses `vocab_size`, `unpadded_vocab_size`, and `lm_head_size`. [Inkling vocabulary config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/inkling_vocabulary.py)
- **Native initialization:** The port initializes the relative-position projection, expert projections, and router weights with standard deviation `0.02` during model construction. [Inkling 2 loop port](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/inkling2_loop/modeling.py)

```text
class Inkling2LoopQModel(BaseQModel):
```

## `Inkling2QModel`

- **Model type** `inkling2`
- **Definition** [`gptqmodel/models/definitions/inkling2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/inkling2.py)
- Inkling 2 Small uses the local composite model and processor with a single decoder pass and block residuals. This definition uses generic expert defusion.

## `InklingMMQModel`

- **`model_type` key(s):** `inkling_mm_model`
- **Creator:** Thinking Machines Lab
- **Base weights (Hugging Face):** [`thinkingmachines/Inkling`](https://huggingface.co/thinkingmachines/Inkling)
- **Traits:** MoE · dynamic experts (`n_routed_experts`)
- **Definition:** [`gptqmodel/models/definitions/inkling.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/inkling.py)
- **Summary:** Inkling's multimodal calibration stages the vision tower, audio tower, and text embedding before first-layer capture, then releases them to CPU or disk according to the offload setting.
- **Router precision:** The router scores experts in FP32 even under autocast. The selected routed and shared expert weights use the activation dtype. [Inkling router](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/inkling/modeling_inkling.py)

```text
class InklingMMQModel(BaseQModel):
```

## `InstellaQModel`

- **`model_type` key(s):** `instella`
- **Creator:** AMD
- **Base weights (Hugging Face):** [`amd/Instella-3B-Instruct`](https://huggingface.co/amd/Instella-3B-Instruct)
- **Definition:** [`gptqmodel/models/definitions/instella.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/instella.py)
- **Summary:** AMD Instella open decoder.

```text
class InstellaQModel(LlamaQModel):
```

## `InternLM2QModel`

- **`model_type` key(s):** `internlm2`
- **Creator:** Shanghai AI Laboratory
- **Base weights (Hugging Face):** [`internlm/internlm2-chat-7b`](https://huggingface.co/internlm/internlm2-chat-7b)
- **Definition:** [`gptqmodel/models/definitions/internlm2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/internlm2.py)
- **Summary:** InternLM2 dense decoder.
- The bundled and standalone decoders register the input embedding as `model.token_embedding`. The checkpoint key remains `model.tok_embeddings.weight`, including under the `language_model` prefix in InternVL-Chat. [InternLM2 checkpoint mapping](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/internlm2.py) · [InternVL-Chat checkpoint mapping](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/internvl_chat.py)
- **Module paths.** The bundled port and standalone decoder use `self_attn.fused_qkv`, `self_attn.out`, and `mlp.{gate,up,down}` under `model.layers.<layer>`. The published checkpoint uses `attention.{wqkv,wo}` and `feed_forward.{w1,w3,w2}`. [InternLM2 loading aliases](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/internlm2/modeling_internlm2.py) · [Standalone decoder](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/internlm2.py)

```text
class InternLM2QModel(BaseQModel):
```

## `InternLM3QModel`

- **Model type** `internlm3`
- **Definition** [`gptqmodel/models/definitions/language_variants.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/language_variants.py)
- Uses the local Llama decoder and quantization plan with the InternLM3 checkpoint config.

## `InternLMQModel`

- **`model_type` key(s):** `internlm`
- **Creator:** Shanghai AI Laboratory
- **Base weights (Hugging Face):** [`internlm/internlm-7b`](https://huggingface.co/internlm/internlm-7b)
- **Definition:** [`gptqmodel/models/definitions/internlm.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/internlm.py)
- **Summary:** InternLM dense decoder.

```text
class InternLMQModel(LlamaQModel):
```

## `InternS1QModel`

- **`model_type` key(s):** `interns1`
- **Creator:** Shanghai AI Laboratory
- **Base weights (Hugging Face):** [`internlm/Intern-S1`](https://huggingface.co/internlm/Intern-S1), [`internlm/Intern-S1-mini`](https://huggingface.co/internlm/Intern-S1-mini)
- **Definition:** [`gptqmodel/models/definitions/interns1.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/interns1.py)
- **Summary:** Intern-S1 multimodal scientific model.
- **Native routing:** MoE handling is selected by the normalized `text_config.model_type="qwen3_moe"`. For that decoder, `output_router_logits` controls router-logit output. [Intern-S1 decoder](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/interns1/modeling_interns1.py)

```text
class InternS1QModel(BaseQModel):
```

## `InternS2MobiusQModel`

- **Model type** `interns2_mobius`
- **Example checkpoint** [`internlm/Intern-S2-Mobius`](https://huggingface.co/internlm/Intern-S2-Mobius)
- **Definition** [`gptqmodel/models/definitions/interns2_mobius.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/interns2_mobius.py)
- **Projection coverage** Intern-S2-Mobius targets `self_attn.{q,k,v,out}`, `linear_attn.{in_proj_qkv,in_proj_z,out_proj}` and `mlp.shared_expert.{gate,up,down}`. The routed expert banks (`meta_mlp`), routers and vision tower stay dense.
- **Calibration** The local processor accepts text, images and video. AWQ skips scale folding because layers reuse expert banks and share inputs across parallel projections.

## `InternS2PreviewQModel`

- **`model_type` key(s):** `intern_s2_preview`
- **Creator:** Shanghai AI Laboratory
- **Base weights (Hugging Face):** [`internlm/Intern-S2-Preview`](https://huggingface.co/internlm/Intern-S2-Preview)
- **Traits:** MoE · dynamic experts (`num_experts`)
- **Definition:** [`gptqmodel/models/definitions/intern_s2_preview.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/intern_s2_preview.py)
- **Summary:** Intern-S2 preview multimodal MoE. Standalone weight-only INT4 conversion accepts BF16 and block-scaled FP8 releases. See [prepared image and video routes](Loading-and-Inference#more-prepared-image-and-video-routes).

```text
class InternS2PreviewQModel(BaseQModel):
```

## `InternVLChatQModel`

- **`model_type` key(s):** `internvl_chat`
- **Creator:** OpenGVLab
- **Base weights (Hugging Face):** [`OpenGVLab/InternVL-Chat-V1-5`](https://huggingface.co/OpenGVLab/InternVL-Chat-V1-5)
- **Definition:** [`gptqmodel/models/definitions/internvl_chat.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/internvl_chat.py)
- **Summary:** InternVL-Chat vision-language models.
- **Quantization targets:** With an `InternLM2ForCausalLM` text backbone, the decoder plan includes the dense `mlp.{gate,up,down}` projections under `language_model.model.layers.<layer>`. Revisions that still looked under `feed_forward` could leave those projections dense. [InternVL Chat definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/internvl_chat.py)
- **Native config:** When omitted, `system_message` comes from the named conversation `template`, and `img_context_token_id` defaults to `null`. [InternVL-Chat config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/internvl_chat/configuration_internvl_chat.py)

```text
class InternVLChatQModel(BaseQModel):
```

## `InternVLQModel`

- **`model_type` key(s):** `internvl`
- **Creator:** OpenGVLab
- **Base weights (Hugging Face):** [`OpenGVLab/InternVL3-14B`](https://huggingface.co/OpenGVLab/InternVL3-14B), [`OpenGVLab/InternVL3_5-14B`](https://huggingface.co/OpenGVLab/InternVL3_5-14B)
- **Definition:** [`gptqmodel/models/definitions/internvl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/internvl.py)
- **Summary:** Quantization definition for the Transformers-native InternVL model.

```python
class InternVLQModel(BaseQModel):
    """Quantization definition for the Transformers-native InternVL model."""
```

## `IQuestCoderQModel`

- **Model type** `iquestcoder`
- **Definition** [`gptqmodel/models/definitions/language_variants.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/language_variants.py)
- The standard IQuest-Coder decoder uses the local Llama quantization plan. For the weight-shared decoder, see [IQuest Loop Coder](#iquestloopcoderqmodel).

## `IQuestLoopCoderQModel`

- **Model type** `iquestloopcoder`
- **Example checkpoint** [`IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct`](https://huggingface.co/IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct)
- **Definition** [`gptqmodel/models/definitions/iquestloopcoder.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/iquestloopcoder.py)
- **Projection coverage** IQuest Loop Coder shares decoder weights across passes. The plan targets `self_attn.{q,k,v,out}` and `mlp.{gate,up,down}`. The per-head `query_gate` stays at source precision.
- **Loop settings** The config defaults to two passes (`loop_num=2`) and a local window of 64 tokens (`loop_window_size=64`). Later passes combine first-pass global keys and values with local attention.

## `JambaQModel`

- **`model_type` key(s):** `jamba`
- **Creator:** AI21 Labs
- **Base weights (Hugging Face):** [`ai21labs/AI21-Jamba-Large-1.5`](https://huggingface.co/ai21labs/AI21-Jamba-Large-1.5), [`AI21Labs/Jamba-v0.1`](https://huggingface.co/AI21Labs/Jamba-v0.1)
- **Definition:** [`gptqmodel/models/definitions/jamba.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/jamba.py)
- **Traits:** MoE · dynamic experts (`num_experts`)
- **Summary:** Jamba hybrid SSM/attention models, including routed `mlp.experts.{expert_index}.{gate,up,down}` and direct dense `mlp.{gate,up,down}` projections. The `mlp.router` remains unquantized. Projection fusion is limited to attention QKV.

```python
class JambaQModel(BaseQModel):
    dynamic_expert_index = "num_experts"
    layer_modules_strict = False
```

The native Jamba config groups Mamba settings under `mixer`, including expansion, state size, convolution, biases, and time-step rank. The rank defaults to `"auto"`, which resolves to `ceil(hidden_size / 16)`. Checkpoint JSON keeps the `mamba_*` fields. [Jamba mixer configuration](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/hybrid_mamba_config.py)

## `JevQModel`

- **Model type** `jev`
- **Definition** [`gptqmodel/models/definitions/jev.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/jev.py)
- Decision-score model with a backbone-specific quantization plan. Calibrate with tensor mappings containing `input_ids`, `marks`, `num_options`, and `question_type_ids`. The default plan keeps the `proj` readout unquantized, and the decision calibration metadata is retained on reload. See [decision checkpoint loading](HuggingFace-Integration#local-task-entry-points).
- **Standalone:** [JEV-9B, GEV-26B-Decide, and D3 option scoring](Loading-and-Inference#jev-gev-and-d3-option-scoring).

## `K2HorizonQModel`

- **`model_type` key(s):** `k2_horizon`
- **Creator:** IFM
- **Base weights (Hugging Face):** [`IFM/K2-Horizon-7B`](https://huggingface.co/IFM/K2-Horizon-7B), [`IFM/K2-Horizon-MoVA-36B-A4B`](https://huggingface.co/IFM/K2-Horizon-MoVA-36B-A4B)
- **Traits:** MoE · dynamic experts (`num_experts`)
- **Definition:** [`gptqmodel/models/definitions/k2_horizon.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/k2_horizon.py)
- **Summary:** GPT-QModel definition for K2 Horizon dense and MoVA checkpoints.
- **Native config:** `padding_idx` sets the token embedding's padding row and defaults to `None`. [K2 Horizon config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/k2_horizon/configuration_k2_horizon.py) · [Token embedding](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/k2_horizon/modeling_k2_horizon.py)

```python
class K2HorizonQModel(BaseQModel):
    """GPT-QModel definition for K2 Horizon dense and MoVA checkpoints."""
```

## `KimiK3QModel`

- **`model_type` key:** `kimi_k3`
- **Definition:** [`gptqmodel/models/definitions/kimi_k3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/kimi_k3.py)
- **Summary:** Multimodal K3 definition for routed text experts under `language_model.model.layers.#`; vision/projector weights remain native. Inherits Kimi Linear's `NotImplementedError` on `quantize()` because the ordinary looper cannot carry AttnRes state. See [native-source calibration boundaries](Multimodal-and-MoE-Models#bounded-native-source-calibration-and-mtp-replay). Use the [standalone Kimi K3 route](Loading-and-Inference#kimi-k3-text-and-prepared-media) for MXFP4 loading, prepared media, and calibrated GPTQ.

```python
class KimiK3QModel(KimiLinearQModel):
    module_tree = ["language_model", "model", "layers", "#", _ROUTED_MODULES]
    pre_lm_head_norm_module = "language_model.model.norm"
    out_of_model_tensors = {"prefixes": ["vision_tower.", "mm_projector."]}
```

`linear_attn_config` accepts the head-count aliases `attention_heads` and `key_value_heads` for Kimi K3 and Kimi Linear. When both spellings of a field are present, their values must match. Checkpoint JSON writes `num_heads` and `num_kv_heads` in the nested mapping. [Kimi delta attention fields](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/kda_config.py)

## `KimiLinearNativeQModel`

- **`model_type` key:** `kimi_linear`, when neither `use_attn_residuals` nor a non-None `attn_res_block_size` requests the legacy K3 layout.
- **Definition:** [`gptqmodel/models/definitions/kimi_linear.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/kimi_linear.py)
- **Summary:** The bundled Kimi-Linear port uses the ordinary GPTQ looper for this layout. The tree covers KDA and MLA projections under `model.layers.#.self_attn`, dense first-layer MLP and routed/shared gate/up/down experts. Generic expert defusion expands fused 3-D parameters. Final norm is `model.norm`; expert count comes from `num_experts`.
- **Native config:** `attention_dropout` defaults to `0.0`. [Kimi Linear config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/kimi_k3/configuration_kimi_k3.py)

## `KimiLinearQModel`

- **`model_type` key:** `kimi_linear` only when its configuration requests legacy AttnRes/K3 state.
- **Definition:** [`gptqmodel/models/definitions/kimi_k3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/kimi_k3.py)
- **Summary:** The bundled Kimi K3 port exposes `w1`/`w3`/`w2` routed leaves under `model.layers.#`. **`quantize()` raises `NotImplementedError`** because it requires `prefix_sum` and `block_residual` AttnRes state at every layer. The `pre_quantize()` hook also raises on AttnRes layers reached through direct looper entry.

```python
class KimiLinearQModel(BaseQModel):
    layer_modules_strict = False
    dynamic_expert_index = "num_experts"
    pre_lm_head_norm_module = "model.norm"
    module_tree = ["model", "layers", "#", _ROUTED_MODULES]
```

## `KimiK25QModel`

- **`model_type` key(s):** `kimi_k25`
- **Creator:** Moonshot AI
- **Base weights (Hugging Face):** [`moonshotai/Kimi-K2.5`](https://huggingface.co/moonshotai/Kimi-K2.5)
- **Traits:** MoE · dynamic experts (`n_routed_experts`)
- **Definition:** [`gptqmodel/models/definitions/kimi_k25.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/kimi_k25.py)
- **Summary:** Kimi K2.5 model.

```text
class KimiK25QModel(BaseQModel):
```

## `KimiVLQModel`

- **Model type** `kimi_vl`
- **Example checkpoint** [`moonshotai/Kimi-VL-A3B-Instruct`](https://huggingface.co/moonshotai/Kimi-VL-A3B-Instruct)
- **Definition** [`gptqmodel/models/definitions/kimi_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/kimi_vl.py)
- **Projection coverage** Kimi-VL targets `self_attn.{q,wkv_a,wkv_b,out}` and the dense, routed and shared MLPs. The router, vision tower and modality projector stay dense. The definition rejects AWQ scale search.

## `KlearQModel`

- **`model_type` key(s):** `klear`
- **Creator:** Kuaishou Kwai-Klear
- **Base weights (Hugging Face):** [`Kwai-Klear/Klear-46B-A2.5B-Base`](https://huggingface.co/Kwai-Klear/Klear-46B-A2.5B-Base)
- **Traits:** MoE · dynamic experts (`num_experts`)
- **Definition:** [`gptqmodel/models/definitions/klear.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/klear.py)
- **Summary:** Klear reasoning MoE.
- **Router path.** Sparse layers load the published `mlp.gate.weight` into `mlp.router`, which stays dense during AWQ. On dense layers, `mlp.gate` is still the feed-forward gate projection and is eligible for quantization. [Klear module plan](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/klear.py) · [Checkpoint aliases](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/checkpoint_keys.py)

```text
class KlearQModel(BaseQModel):
```

## `Kolibri1_1QModel`

- **Model type** `kolibri1_1`
- **Definition** [`gptqmodel/models/definitions/kolibri1_1.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/kolibri1_1.py)
- Sparse causal decoder. Replay keeps the producer's K/V tensors and each row's index pool. Plain AWQ covers the routed and shared experts.
- **Checkpoint keys.** Loading maps the released router `mlp.gate` to `mlp.router` and the dense projection `mlp.gate_proj` to `mlp.gate`. The router bias `moe.router.expert_bias` maps to `mlp.router.e_score_correction_bias`. Saving restores the released spellings.

## `LagunaQModel`

- **`model_type` key(s):** `laguna`
- **Creator:** poolside
- **Base weights (Hugging Face):** [`poolside/Laguna-XS-2.1`](https://huggingface.co/poolside/Laguna-XS-2.1), [`poolside/Laguna-XS.2-FP8`](https://huggingface.co/poolside/Laguna-XS.2-FP8)
- **Traits:** MoE · dynamic experts (`num_experts`)
- **Definition:** [`gptqmodel/models/definitions/laguna.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/laguna.py)
- **Summary:** Laguna code models with [standalone INT4 conversion and text decoding](Loading-and-Inference#afmoe-minimax-m2-solar-open-and-laguna-text).
- **Native config:** The final RMSNorm uses `norm_eps` when set. If omitted or `null`, the config takes the effective `rms_norm_eps`, which defaults to `1e-6`. [Laguna config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/laguna/configuration_laguna.py)

```text
class LagunaQModel(BaseQModel):
```

## `LaraMiniQModel`

- **Model type** `lara_mini`
- **Definition** [`gptqmodel/models/definitions/lara_mini.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/lara_mini.py)
- Hybrid Gated DeltaNet/MoE decoder. Its declared projections use plain AWQ without scale folding across recurrent state and router inputs.

## `LFM2MoeQModel`

- **`model_type` key(s):** `lfm2_moe`
- **Creator:** Liquid AI
- **Base weights (Hugging Face):** [`LiquidAI/LFM2-8B-A1B`](https://huggingface.co/LiquidAI/LFM2-8B-A1B)
- **Traits:** MoE · dynamic experts (`num_experts`)
- **Definition:** [`gptqmodel/models/definitions/lfm2_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/lfm2_moe.py)
- **Quantization targets:** The bundled port uses `self_attn.out`, defused routed experts at `mlp.experts.{expert_index}.{gate,up,down}`, and dense projections at `mlp.{gate,up,down}`. The router stays unquantized. Revisions whose module plan still used `feed_forward` could skip the routed experts.
- **Checkpoint keys:** The bundled writer uses `w1`, `w3`, and `w2` for the dense MLP and numbered experts. The expert mapper handles both `feed_forward.experts` and `mlp.experts` paths. GPT-QModel also loads checkpoints with canonical `gate`, `up`, and `down` leaves. [LFM2-MoE definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/lfm2_moe.py) · [Expert key mapper](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/lfm2_moe.py)

```text
class LFM2MoeQModel(BaseQModel):
```

## `LFM2QModel`

- **`model_type` key(s):** `lfm2`
- **Creator:** Liquid AI
- **Base weights (Hugging Face):** [`LiquidAI/LFM2-1.2B`](https://huggingface.co/LiquidAI/LFM2-1.2B)
- **Definition:** [`gptqmodel/models/definitions/lfm2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/lfm2.py)
- **Summary:** LFM2 liquid-architecture decoder with [standalone calibrated GPTQ conversion](Loading-and-Inference#lfm2-and-lfm3-text).

```text
class LFM2QModel(BaseQModel):
```

## `LFM2VLQModel`

- **`model_type` key(s):** `lfm2_vl`
- **Creator:** Liquid AI
- **Base weights (Hugging Face):** [`LiquidAI/LFM2.5-VL-1.6B`](https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B)
- **Definition:** [`gptqmodel/models/definitions/lfm2_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/lfm2_vl.py)
- **Summary:** LFM2.5-VL multimodal.

```text
class LFM2VLQModel(BaseQModel):
```

## `LFM3OmniQModel`

- **`model_type` key(s):** `lfm3_omni`
- **Creator:** Liquid AI
- **Base weights (Hugging Face):** [`LiquidAI/LFM3-Omni-2B`](https://huggingface.co/LiquidAI/LFM3-Omni-2B)
- **Definition:** [`gptqmodel/models/definitions/lfm3_omni.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/lfm3_omni.py)
- **Summary:** LFM3-Omni-2B combines an LFM3 text decoder with a vision tower, an audio encoder, and a speech depth decoder. The quantization plan targets text decoder projections. The standalone runtime supports [weight-only INT4 conversion and text and speech generation](Loading-and-Inference#lfm3-omni-text-and-speech).

```text
class LFM3OmniQModel(LFM3QModel):
```

## `LFM3QModel`

- **`model_type` key(s):** `lfm3`
- **Creator:** Liquid AI
- **Base weights (Hugging Face):** [`LiquidAI/LFM3-1.7B`](https://huggingface.co/LiquidAI/LFM3-1.7B)
- **Definition:** [`gptqmodel/models/definitions/lfm3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/lfm3.py)
- **Summary:** LFM3 tri-hybrid decoder alternating depthwise short-conv, full-attention and sliding-attention layers. LFM3-1.7B and LFM3-1.7B-Base support [standalone INT4 conversion and continuous generation](Loading-and-Inference#lfm2-and-lfm3-text).
- **Native config:** The decoder derives missing attention geometry, norm epsilon, gate mode, and FFN width when constructed from a stock Liquid config. [Liquid config normalization](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/liquid_config.py)

```text
class LFM3QModel(BaseQModel):
```

## `LFM3VLQModel`

- **`model_type` key(s):** `lfm3_vl`
- **Creator:** Liquid AI
- **Base weights (Hugging Face):** [`LiquidAI/LFM3-VL-2B`](https://huggingface.co/LiquidAI/LFM3-VL-2B)
- **Definition:** [`gptqmodel/models/definitions/lfm3_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/lfm3_vl.py)
- **Summary:** LFM3-VL multimodal: LFM3 text decoder plus vision tower and multimodal projector. LFM3-VL-2B supports [standalone image and video generation](Loading-and-Inference#lfm3-vl-image-and-video).

```text
class LFM3VLQModel(LFM3QModel):
```

## `LLaDA2MoeQModel`

- **`model_type` key(s):** `llada2_moe`
- **Creator:** inclusionAI (Ant Group)
- **Base weights (Hugging Face):** [`inclusionAI/LLaDA2.2-mini`](https://huggingface.co/inclusionAI/LLaDA2.2-mini), [`inclusionAI/LLaDA2.2-flash`](https://huggingface.co/inclusionAI/LLaDA2.2-flash)
- **Traits:** MoE · dynamic experts (`num_experts`)
- **Definition:** [`gptqmodel/models/definitions/llada2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/llada2.py)
- **Summary:** LLaDA2 MoE diffusion language models.
- **Standalone inference and calibration** [LLaDA2 conversion, generation, and paged KV reuse](Loading-and-Inference#llada2-moe-block-diffusion).

```text
class LLaDA2MoeQModel(BaseQModel):
```

## `Llama4QModel`

- **`model_type` key(s):** `llama4`
- **Creator:** Meta
- **Base weights (Hugging Face):** [`meta-llama/Llama-4-Scout-17B-16E-Instruct`](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct)
- **Traits:** MoE · dynamic experts (`num_local_experts`)
- **Definition:** [`gptqmodel/models/definitions/llama4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/llama4.py)
- **Summary:** Llama 4 multimodal MoE checkpoints. Target `language_model.model.layers.<layer>.mlp` in the text decoder. Loading and saving translate between runtime `mlp` and checkpoint `feed_forward`.

```text
class Llama4QModel(BaseQModel):
```

## `Llama4TextQModel`

- **`model_type` key(s):** `llama4_text`
- **Creator:** Meta
- **Base weights (Hugging Face):** [`meta-llama/Llama-4-Scout-17B-16E-Instruct`](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct)
- **Definition:** [`gptqmodel/models/definitions/llama4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/llama4.py)
- **Summary:** Text decoder of Llama 4 checkpoints. Use `model.layers.<layer>.mlp` for the runtime module and `model.layers.<layer>.feed_forward` for the released checkpoint key prefix.

```text
class Llama4TextQModel(Llama4QModel):
```

## `LlamaQModel`

- **`model_type` key(s):** `llama`, `smollm3`, `cohere`, `cohere2`, `mistral`, `yi`, `stablelm_epoch`, `stablelm`, `longllama`, `gemma`, `granite`, `olmo`, `helium`, `seed_oss`
- **Creator:** Meta
- **Base weights (Hugging Face):** [`meta-llama/Meta-Llama-3-8B`](https://huggingface.co/meta-llama/Meta-Llama-3-8B)
- **Definition:** [`gptqmodel/models/definitions/llama.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/llama.py)
- **Summary:** Llama-family dense decoders; also covers Llama-layout derivatives (Llama 2/3.x, many community models), including OLMo (`olmo`) and Helium (`helium`). These aliases reuse `model.layers.#` attention/MLP projections and `model.norm`; they are not separate definition classes. OLMo 2, OLMo 3, and OLMoE have separate definitions. Original OLMo's norms are non-affine: selecting them for norm tuning raises a missing trainable-gain error. Ordinary projection quantization does not imply norm-tuning support; see [Model Definitions and Module Tree](Model-Definitions-and-Module-Tree).
- The native configs for SmolLM3 (`smollm3`), Cohere (`cohere`), and OLMo (`olmo`) accept an explicit `head_dim`. When it is omitted or `null`, the config derives it from `hidden_size // num_attention_heads` after applying load-time overrides. [Shared head-width resolution](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/decoder_geometry.py)
- For `stablelm` with `qk_layernorm=True`, the module plan includes the per-head `self_attn.q_norm.norms.<index>` and `self_attn.k_norm.norms.<index>` paths and leaves them dense.
- The bundled Cohere2 port keeps the released attention parameter layout even when the config sets `use_qk_norm=True`. It builds attention without Q/K normalization weights. [Cohere2 port](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/cohere2/modeling_cohere2.py)

```text
class LlamaQModel(BaseQModel):
```

## `LlavaOnevision15QModel`

- **Model type** `llava_onevision1_5`
- **Definition** [`gptqmodel/models/definitions/llava_onevision1_5.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/llava_onevision1_5.py)
- Image/video model. The language decoder uses plain AWQ. See [multimodal calibration](Multimodal-and-MoE-Models#vision-language-ports).
- [Standalone OneVision conversion and prepared media inputs](Loading-and-Inference#llava-onevision-15-prepared-images-and-video)

## `LlavaQModel`

- **`model_type` key(s):** `llava`
- **Creator:** LLaVA team
- **Base weights (Hugging Face):** [`llava-hf/llava-1.5-7b-hf`](https://huggingface.co/llava-hf/llava-1.5-7b-hf)
- **Definition:** [`gptqmodel/models/definitions/llava.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/llava.py)
- **Summary:** Hugging Face Transformers LLaVA (e.g. LLaVA-1.5) model definition.
- **Checkpoint limit:** `llava` requires the HF `LlavaForConditionalGeneration` layout. Original non-HF checkpoints (for example `LlavaLlamaForCausalLM` or legacy `mm_vision_tower` configs) are rejected at definition selection with a `ValueError`; use the HF-format example above.

```python
class LlavaQModel(BaseQModel):
    """Hugging Face Transformers LLaVA (e.g. LLaVA-1.5) model definition."""
```

## `LlavaQwen2QModel`

- **`model_type` key(s):** `llava_qwen2`
- **Creator:** LLaVA / lmms-lab
- **Base weights (Hugging Face):** [`lmms-lab/LLaVA-Video-7B-Qwen2`](https://huggingface.co/lmms-lab/LLaVA-Video-7B-Qwen2)
- **Definition:** [`gptqmodel/models/definitions/llava_qwen2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/llava_qwen2.py)
- **Summary:** LLaVA variants built on Qwen-2 backbones.

```text
class LlavaQwen2QModel(BaseQModel):
```

## `LocateAnythingQModel`

- **`model_type` key(s):** `locateanything`
- **Creator:** LocateAnything
- **Base weights (Hugging Face):** _no public checkpoint located — partner/internal checkpoints only_
- **Definition:** [`gptqmodel/models/definitions/locateanything.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/locateanything.py)
- **Summary:** LocateAnything open-vocabulary localization VLM; no public HF base-weights checkpoint verified.
- **Native decoder config:** `text_config.architectures` defaults to `["Qwen2ForCausalLM"]` and also accepts `"Qwen3ForCausalLM"` as its first entry. Omitted block settings resolve to `block_size=6`, `text_mask_token_id=151676`, and `causal_attn=False`. The block defaults also apply when constructing the LocateAnything Qwen2 decoder directly from a plain Qwen config. The composite model takes its `initializer_range` from the decoder config when omitted or `null`. [LocateAnything config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/locateanything/configuration_locateanything.py) · [LocateAnything decoder](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/locateanything/modeling_decoder.py)
- **Native LoRA:** `use_backbone_lora` sets the vision adapter rank and `use_llm_lora` sets the language adapter rank. Both default to `0` (disabled). The [bundled model](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/locateanything/modeling_locateanything.py) loads these adapters without PEFT.
- **Native generation:** Set `n_future_tokens` to the configured `block_size` when calling `generate()`. The composite model supports `"eager"` and `"sdpa"` attention for its vision and text paths. SDPA is the default, and the checkpoint's `"magi"` setting maps to SDPA. [LocateAnything generation](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/locateanything/modeling_locateanything.py) · [LocateAnything config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/locateanything/configuration_locateanything.py)

```python
class LocateAnythingQModel(BaseQModel):
    """Quantize LocateAnything's Qwen decoder while keeping its vision path dense."""
```

## `LongCatFlashQModel`

- **`model_type` key(s):** `longcat_flash`
- **Creator:** Meituan LongCat
- **Base weights (Hugging Face):** [`meituan-longcat/LongCat-Flash-Chat`](https://huggingface.co/meituan-longcat/LongCat-Flash-Chat)
- **Traits:** MoE · dynamic experts (`n_routed_experts`)
- **Definition:** [`gptqmodel/models/definitions/longcat_flash.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/longcat_flash.py)
- **Summary:** LongCat-Flash MoE with zero-computation experts.
- **Native config:** `router_bias` controls the router classifier's linear bias and defaults to `false`. [LongCat Flash config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/longcat_flash/configuration_longcat_flash.py)
- **Checkpoint architectures:** `LongcatFlashForCausalLM` and `LongcatCausalLM`. See [standalone conversion and decoding](Loading-and-Inference#standalone-text-model-support).

```text
class LongCatFlashQModel(BaseQModel):
```

## `MageVLQModel`

- **`model_type` key(s):** `mage_vl`
- **Creator:** Mage
- **Base weights (Hugging Face):** _no public checkpoint located — partner/internal checkpoints only_
- **Definition:** [`gptqmodel/models/definitions/mage_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mage_vl.py)
- **Summary:** Quantize Mage-VL's Qwen3 decoder while keeping the custom vision tower dense.
- **Video preprocessing:** The native processor defaults to `video_backend="frames"`. To use HEVC codec preprocessing, pass `video_backend="codec"` with `cv-preinfer` on `PATH`. The HEVC path derives its frame budget from `target_canvas`, `images_per_group`, and `group_size`, caps it at the available frame count, and warns when a clip is too short to fill the requested canvases. [Mage-VL processor](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/mage_vl/processing_mage_vl.py) · [Codec processing](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/mage_vl/codec_video_processing_mage_vl.py)

```python
class MageVLQModel(BaseQwen3VLGPTQ):
    """Quantize Mage-VL's Qwen3 decoder while keeping the custom vision tower dense."""
```

## `MimoQModel`

- **`model_type` key(s):** `mimo`
- **Creator:** Xiaomi MiMo
- **Base weights (Hugging Face):** [`XiaomiMiMo/MiMo-7B-Base`](https://huggingface.co/XiaomiMiMo/MiMo-7B-Base), [`XiaomiMiMo/MiMo-VL-7B-RL`](https://huggingface.co/XiaomiMiMo/MiMo-VL-7B-RL)
- **Definition:** [`gptqmodel/models/definitions/mimo.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mimo.py)
- **Summary:** MiMo reasoning models.

```text
class MimoQModel(LlamaQModel):
```

## `MimoV2FlashQModel`

- **`model_type` key:** `mimo_v2_flash`
- **Creator:** Xiaomi MiMo
- **Definition:** [`gptqmodel/models/definitions/mimo_v2_flash.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mimo_v2_flash.py)
- **Summary:** Native Transformers text-only MiMo-V2-Flash, distinct from the repository-defined `mimo_v2` layout. The ordinary looper covers `model.layers.#` attention and dense/routed gate/up/down MLPs after generic expert defusion. Routers/norms stay dense; expert count comes from `n_routed_experts` and final norm is `model.norm`.

## `MimoV2QModel`

- **`model_type` key(s):** `mimo_v2`
- **Creator:** Xiaomi MiMo
- **Base weights (Hugging Face):** [`XiaomiMiMo/MiMo-V2.6-Flash-RL`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL)
- **Traits:** MoE · dynamic experts (`n_routed_experts`)
- **Definition:** [`gptqmodel/models/definitions/mimo_v2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mimo_v2.py)
- **Summary:** MiMo-V2.x hybrid-attention MoE models.
- **Native vision config:** Use `in_channels` for the input channel count. If omitted or zero, the config falls back to `in_chans`, which defaults to `3`. Omitted `num_key_value_heads` defaults to `num_heads`, `qk_channels` to `64`, and `spatial_merge_size` to `2`. An omitted or empty `vit_window_attn_types` gives one `-1` entry per vision layer. [MiMo V2 config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/mimo_v2/configuration_mimo_v2.py)
- **Native audio config:** `speech_zeroemb_idx` and `speech_vocab_size` accept lists, hyphen-delimited strings, or a scalar repeated across `audio_channels`. Omitted settings default to `input_full_attention=True`, `input_local_hidden_dropout=0.0`, `rope_theta=640000.0`, `partial_rotary_factor=1.0`, `add_post_norm=True`, and `projection_layers=2`. [MiMo V2 config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/mimo_v2/configuration_mimo_v2.py)

```text
class MimoV2QModel(BaseQModel):
```

## `MiniCPM5MoeQModel`

- **Model type** `minicpm5_moe`
- **Definition** [`gptqmodel/models/definitions/minicpm5_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/minicpm5_moe.py)
- Sparse causal decoder with a combined query/gate projection. AWQ uses the declared decoder and expert projections without scale folding.
- **Native config:** `mlp_bias` defaults to `false`. [MiniCPM5 MoE config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/minicpm5_moe/__init__.py)

## `MiniCpm3QModel`

- **`model_type` key(s):** `minicpm3`
- **Creator:** OpenBMB
- **Base weights (Hugging Face):** [`openbmb/MiniCPM3-4B`](https://huggingface.co/openbmb/MiniCPM3-4B)
- **Definition:** [`gptqmodel/models/definitions/minicpm3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/minicpm3.py)
- **Summary:** MiniCPM3 dense decoder with direct or low-rank query projections. See [standalone conversion and calibration](Loading-and-Inference#standalone-text-model-support).

```text
class MiniCpm3QModel(BaseQModel):
```

## `MiniCPMGPTQ`

- **`model_type` key(s):** `minicpm`
- **Creator:** OpenBMB
- **Base weights (Hugging Face):** [`openbmb/MiniCPM-2B-sft-bf16`](https://huggingface.co/openbmb/MiniCPM-2B-sft-bf16), [`openbmb/MiniCPM4-8B`](https://huggingface.co/openbmb/MiniCPM4-8B), [`openbmb/MiniCPM4.1-8B`](https://huggingface.co/openbmb/MiniCPM4.1-8B)
- **Definition:** [`gptqmodel/models/definitions/minicpm.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/minicpm.py)
- **Summary:** Dense text decoder for MiniCPM 1.x/2.x and the MiniCPM4/4.1 checkpoints using `model_type="minicpm"`. The bundled port reads LongRoPE and accepts a serialized `head_dim` when it equals `hidden_size // num_attention_heads`. [MiniCPM config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/minicpm/configuration_minicpm.py)

```text
class MiniCPMGPTQ(BaseQModel):
```

## `MiniCPMOQModel`

- **`model_type` key(s):** `minicpmo`
- **Creator:** OpenBMB
- **Base weights (Hugging Face):** [`OpenBMB/MiniCPM-o-2_6`](https://huggingface.co/OpenBMB/MiniCPM-o-2_6)
- **Definition:** [`gptqmodel/models/definitions/minicpm_o.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/minicpm_o.py)
- **Summary:** MiniCPM-o omni-modal model.

```text
class MiniCPMOQModel(BaseQModel):
```

## `MiniCPMSALAQModel`

- **Model type** `minicpm_sala`
- **Example checkpoint** [`openbmb/MiniCPM-SALA`](https://huggingface.co/openbmb/MiniCPM-SALA)
- **Definition** [`gptqmodel/models/definitions/minicpm_sala.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/minicpm_sala.py)
- **Projection coverage** MiniCPM-SALA combines sparse attention and Lightning linear attention. The plan targets `self_attn.{q,k,v,gate,out}` and `mlp.{gate,up,down}`. The loader maps both `o_gate` and `z_proj` to `self_attn.gate`.
- **Layer configuration** Set `mixer_types` to a pattern such as `["minicpm4", "lightning-attn"]` to alternate full and Lightning attention. Short patterns repeat across layers. Omitting the pattern selects full attention throughout. If you edit the pattern in a checkpoint config, remove `layer_types` or update it to match the expanded sequence of `full_attention` and `linear_attention` entries.
- **Attention mask** Use a 2D padding mask when the decoder includes Lightning layers. During cached decoding, include the prefix mask if the prefix contains padding. The decoder treats omitted leading positions as visible. Custom 4D masks require a full-attention-only configuration.
- **Cached decoding** With `use_cache=True`, pass the returned `MiniCPMSALACache` as `cache` on the next call. With `use_cache=False`, the decoder ignores a supplied MiniCPM-SALA cache. To shorten the context, replay the desired prefix with a fresh cache.

## `MiniCPMV4_6QModel`

- **`model_type` key(s):** `minicpmv4_6`
- **Creator:** OpenBMB
- **Base weights (Hugging Face):** [`openbmb/MiniCPM-V-4.6`](https://huggingface.co/openbmb/MiniCPM-V-4.6)
- **Definition:** [`gptqmodel/models/definitions/minicpmv_4_6.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/minicpmv_4_6.py)
- **Summary:** MiniCPM-V 4.6.
- **Vision inputs** — The bundled vision tower casts `pixel_values` to the patch embedding weight dtype before convolution. This allows FP32 processor output with BF16 vision weights. [Vision embeddings](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/minicpmv4_6/modeling_minicpmv4_6.py)
- **Standalone inference and calibration** [MiniCPM-V 4.6 prepared images and video](Loading-and-Inference#minicpm-v-46-prepared-images-and-video).

```text
class MiniCPMV4_6QModel(BaseQModel):
```

## `MiniCPMVQModel`

- **`model_type` key(s):** `minicpmv`
- **Creator:** OpenBMB
- **Base weights (Hugging Face):** [`openbmb/MiniCPM-Llama3-V-2_5`](https://huggingface.co/openbmb/MiniCPM-Llama3-V-2_5), [`openbmb/MiniCPM-V-2_6`](https://huggingface.co/openbmb/MiniCPM-V-2_6)
- **Definition:** [`gptqmodel/models/definitions/minicpmv.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/minicpmv.py)
- **Summary:** MiniCPM-V multimodal models.
- **Native vision config:** Versions 1 and 2 accept `legacy_vision_config` as a dictionary of options for the bundled port's timm SigLIP constructor. The dictionary defaults to empty. [MiniCPM-V config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/minicpmv/configuration_minicpm.py) · [MiniCPM-V vision construction](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/minicpmv/modeling_minicpmv.py)
- **Standalone inference and calibration** [Original MiniCPM-V and versions 2 through 4.5](Loading-and-Inference#legacy-minicpm-v-prepared-media).

```text
class MiniCPMVQModel(BaseQModel):
```

## `MiniMaxM2GPTQ`

- **`model_type` key(s):** `minimax_m2`
- **Creator:** MiniMax
- **Base weights (Hugging Face):** [`MiniMaxAI/MiniMax-M2`](https://huggingface.co/MiniMaxAI/MiniMax-M2)
- **Traits:** MoE · dynamic experts (`num_local_experts`)
- **Definition:** [`gptqmodel/models/definitions/minimax_m2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/minimax_m2.py)
- **Summary:** MiniMax M2 sparse MoE with per-layer RMSNorm and Q/K normalization. The [standalone INT4 converter](Loading-and-Inference#afmoe-minimax-m2-solar-open-and-laguna-text) accepts released block-scaled FP8 weights.

```python
class MiniMaxM2GPTQ(BaseQModel):
    """GPTQ config for MiniMax-M2 (HF: MiniMaxM2*), featuring:       - Per-layer RMSNorm before/after attention       - Standard attention with q/k normalization parameters       - Sparse MoE block (MiniMaxM2SparseMoeBlock) with up to 256 experts"""
```

## `MiniMaxQModel`

- **`model_type` key(s):** `minimax`
- **Creator:** MiniMax
- **Base weights:** Original MiniMax-Text-01 family; check for `model_type="minimax"` rather than assuming the MiniMax-M2 layout.
- **Traits:** MoE · dynamic experts (`num_local_experts`) · hybrid full/linear attention
- **Definition:** [`gptqmodel/models/definitions/minimax_m2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/minimax_m2.py)
- **Summary:** The original MiniMax quantization plan targets `self_attn.{q,k,v,out}` on full-attention layers and `self_attn.{fused_qkv,output_gate,out}` on Lightning Attention layers. The Lightning Attention plan groups `fused_qkv` and `output_gate` in one subset and quantizes `out` separately. Both variants use `mlp.experts.{expert_index}.{gate,up,down}` after bundled expert expansion. The separate `MiniMaxM2GPTQ` definition uses the same routed-expert layout. Optional projections use non-strict resolution, with coverage warnings for specs that match no layers.
- **Checkpoint compatibility:** The native config preserves a nonzero `head_dim` for Lightning Attention. If it is omitted, `null`, or `0`, the config derives the width from `hidden_size // num_attention_heads` after load-time overrides. [MiniMax config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/minimax/configuration_minimax.py)
- **Native config:** `postnorm` defaults to `true`. A positive `shared_intermediate_size` enables the shared MoE projection and defaults to `0` when omitted. [MiniMax-Text-01 config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/minimax_m2/configuration_minimax.py)
- [Standalone MiniMax-Text-01 conversion and decoding](Loading-and-Inference#minimax-text-01)

```python
class MiniMaxQModel(BaseQModel):
    """GPTQ config for the original MiniMax-Text-01 family (HF: ``MiniMax*``)."""
```

## `MiniMaxM3VLGPTQ`

- **`model_type` key(s):** `minimax_m3_vl`
- **Creator:** MiniMax
- **Base weights (Hugging Face):** [`MiniMaxAI/MiniMax-M3.1-Flash`](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash), [`MiniMaxAI/MiniMax-M3`](https://huggingface.co/MiniMaxAI/MiniMax-M3)
- **Traits:** MoE · dynamic experts (`num_local_experts`)
- **Definition:** [`gptqmodel/models/definitions/minimax_m3_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/minimax_m3_vl.py)
- **Summary:** MiniMax-M3 multimodal models with native processor-based image+text calibration. Use `batch_size=1`; the conversation media adapter is image-only. See [multimodal calibration](Multimodal-and-MoE-Models#glm-ocr-minimax-m3-vl-qwen3-omni-and-nemotron-omni-calibration).

```text
class MiniMaxM3VLGPTQ(BaseQModel):
```

## `Ministral3GPTQ`

- **`model_type` key(s):** `ministral3`
- **Creator:** Mistral AI
- **Base weights (Hugging Face):** [`mistralai/Ministral-3-8B-Instruct-2512`](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512)
- **Definition:** [`gptqmodel/models/definitions/ministral3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ministral3.py)
- **Summary:** Ministral 3 dense decoder.

```text
class Ministral3GPTQ(BaseQModel):
```

## `Mistral3GPTQ`

- **`model_type` key(s):** `mistral3`
- **Creator:** Mistral AI
- **Base weights (Hugging Face):** [`mistralai/Mistral-Small-3.2-24B-Instruct-2506`](https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506), [`mistralai/Mistral-Small-3.1-24B-Instruct-2503`](https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503)
- **Definition:** [`gptqmodel/models/definitions/mistral3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mistral3.py)
- **Summary:** Mistral Small 3.x multimodal models.

```text
class Mistral3GPTQ(BaseQModel):
```

## `MistralLarge4QModel`

- **Model type** `mistral_large4`
- **Example checkpoint** [`mistralai/Mistral-Large-4-1T-A52B`](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B)
- **Definition** [`gptqmodel/models/definitions/mistral_large4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mistral_large4.py)
- **Projection coverage** Mistral Large 4 targets the language decoder’s attention `q` and `out` and the dense, routed and shared MLP projections. KV projections and the indexer retain their source precision. The loader rejects AWQ for both new quantization runs and quantized checkpoints.
- The FP8 loader accepts the `consolidated` checkpoint basename and identifies packed projections from shard headers. It maps `qscale_weight` to `weight_scale_inv`. [Checkpoint mapping](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/mistral_large4/checkpoint.py)

## `MixtralQModel`

- **`model_type` key(s):** `mixtral`
- **Creator:** Mistral AI
- **Base weights (Hugging Face):** [`mistralai/Mixtral-8x7B-v0.1`](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1)
- **Traits:** MoE · dynamic experts (`num_local_experts`)
- **Definition:** [`gptqmodel/models/definitions/mixtral.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mixtral.py)
- **Summary:** Mixtral sparse MoE with [standalone routed GPTQ calibration](GPTQ#calibrate-a-local-checkpoint).

```text
class MixtralQModel(BaseQModel):
```

## `MLlamaQModel`

- **`model_type` key(s):** `mllama`
- **Creator:** Meta
- **Base weights (Hugging Face):** [`meta-llama/Llama-3.2-11B-Vision-Instruct`](https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct)
- **Definition:** [`gptqmodel/models/definitions/mllama.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mllama.py)
- **Summary:** Llama 3.2 Vision multimodal checkpoints.

```text
class MLlamaQModel(BaseQModel):
```

## `MLlamaTextQModel`

- **`model_type` key(s):** `mllama_text_model`
- **Creator:** Meta
- **Base weights (Hugging Face):** [`meta-llama/Llama-3.2-11B-Vision-Instruct`](https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct)
- **Definition:** [`gptqmodel/models/definitions/mllama.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mllama.py)
- **Summary:** Text decoder of mllama (Llama 3.2 Vision) checkpoints.

```text
class MLlamaTextQModel(MLlamaQModel):
```

## `MobileLLMQModel`

- **`model_type` key(s):** `mobilellm`
- **Creator:** Meta (FAIR)
- **Base weights (Hugging Face):** [`facebook/MobileLLM-125M`](https://huggingface.co/facebook/MobileLLM-125M)
- **Definition:** [`gptqmodel/models/definitions/mobilellm.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mobilellm.py)
- **Summary:** MobileLLM sub-billion-parameter decoders.

```text
class MobileLLMQModel(LlamaQModel):
```

## `ModernBertDecoderQModel`

- **Model type** `modernbert-decoder`
- **Definition** [`gptqmodel/models/definitions/modernbert_decoder.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/modernbert_decoder.py)
- **Module paths.** The bundled port and standalone decoder use `self_attn.q`, `self_attn.k`, `self_attn.v`, `self_attn.out`, `mlp.fused_gate_up`, and `mlp.down` under `model.layers.<layer>`. The port loads published keys such as `attn.q_proj`, `attn.Wo`, `mlp.Wi`, and `mlp.Wo`. The fused runtime module is named `mlp.fused_gate_up` in new standalone exports. [ModernBERT loading aliases](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/modernbert_decoder/__init__.py) · [Standalone export](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/modernbert_decoder.py)
- The bundled and standalone decoders use `model.embeddings.token_embedding` for the runtime input table. Saved checkpoints use `model.embeddings.tok_embeddings.weight`. [ModernBERT checkpoint mapping](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/modernbert_decoder.py)

## `Molmo3QModel`

- **`model_type` key:** `molmo3`
- **Creator:** Allen Institute for AI
- **Base weights (Hugging Face):** [`allenai/Molmo3-4B`](https://huggingface.co/allenai/Molmo3-4B), [`allenai/Molmo3-8B`](https://huggingface.co/allenai/Molmo3-8B)
- **Definition:** [`gptqmodel/models/definitions/molmo3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/molmo3.py)
- **Summary:** Loads the Molmo3 multimodal model and its processor. Quantization targets the attention and MLP projections at `model.language_model.layers`. Vision, projection, grounding, and normalization modules outside those targets stay dense. See [multimodal coverage](Multimodal-and-MoE-Models#architecture-coverage-and-boundaries).
- **Native config:** If `text_config.layer_types` is omitted or `null`, the decoder config defaults to one `"full_attention"` entry per hidden layer. [Molmo3 text config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/molmo3/configuration_molmo3.py#L9-L30)

## `MossQModel`

- **`model_type` key(s):** `moss`
- **Creator:** Fudan / OpenLMLab
- **Base weights (Hugging Face):** [`fnlp/MOSS-MOON-003-Base`](https://huggingface.co/fnlp/MOSS-MOON-003-Base), [`fnlp/moss-moon-003-sft`](https://huggingface.co/fnlp/moss-moon-003-sft)
- **Definition:** [`gptqmodel/models/definitions/moss.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/moss.py)
- **Summary:** MOSS models.
- **Module paths.** Under `transformer.h.<layer>`, the bundled port uses `self_attn.fused_qkv`, `self_attn.out`, `mlp.up`, and `mlp.down`. The published checkpoint uses `qkv_proj`, `out_proj`, `fc_in`, and `fc_out` for those projections. [MOSS loading aliases](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/moss/modeling_moss.py)

```text
class MossQModel(BaseQModel):
```

## `MptQModel`

- **`model_type` key(s):** `mpt`
- **Creator:** MosaicML
- **Base weights (Hugging Face):** [`TehVenom/mpt-7b-Apache-2.0`](https://huggingface.co/TehVenom/mpt-7b-Apache-2.0)
- **Definition:** [`gptqmodel/models/definitions/mpt.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mpt.py)
- **Summary:** MPT-7B family. The original `mosaicml/*` repos were removed from HF; the link is a surviving Apache-2.0 mirror.
- **Module paths.** Under `transformer.blocks.<layer>`, the plan uses `self_attn.{fused_qkv,out}` and `mlp.{up,down}`. The definition resolves the published `attn.{Wqkv,out_proj}` and `ffn.{up_proj,down_proj}` keys during lazy loading. [MPT definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mpt.py)
- **Native configuration.** `attn_config.alibi=True` applies ALiBi. With ALiBi disabled, `learned_pos_emb=True` uses the learned position table. Both settings default to `True`. Setting `no_bias=False` enables bias for attention and feed-forward projections. [MPT config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/mpt/configuration_mpt.py) · [MPT projection layers](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/mpt_layers.py)

```text
class MptQModel(BaseQModel):
```

## `MuseGlimmerQModel`

- **`model_type` key(s):** `muse_glimmer`
- **Creator:** Meta Models
- **Base weights (Hugging Face):** [`meta-models/Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B)
- **Definition:** [`gptqmodel/models/definitions/muse_glimmer.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/muse_glimmer.py)
- **Summary:** Muse-Glimmer multimodal model.

```text
class MuseGlimmerQModel(BaseQModel):
```

## `NanbeigeQModel`

- **`model_type` key(s):** `nanbeige`
- **Creator:** Nanbeige
- **Base weights (Hugging Face):** [`Nanbeige/Nanbeige4.2-3B`](https://huggingface.co/Nanbeige/Nanbeige4.2-3B)
- **Definition:** [`gptqmodel/models/definitions/nanbeige.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/nanbeige.py)
- **Summary:** Nanbeige's looped decoder reuses a Llama-shaped set of physical layers.
- **Native config:** `config.ngram_embedding` groups embedding geometry, fusion, and layer selection. Checkpoint JSON retains flat fields such as `emb_neighbor_num`, `emb_split_num`, and `ngram_fused_mode`. [Nanbeige n-gram config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/nanbeige_ngram_config.py)

```python
class NanbeigeQModel(LlamaQModel):
    """Nanbeige's looped decoder reuses a Llama-shaped set of physical layers."""
```

## `NemotronHPuzzleQModel`

- **`model_type` key(s):** `nemotron_h_puzzle`
- **Creator:** NVIDIA
- **Base weights (Hugging Face):** _no public checkpoint located — partner/internal checkpoints only_
- **Traits:** dynamic experts (`n_routed_experts`)
- **Definition:** [`gptqmodel/models/definitions/nemotron_h_puzzle.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/nemotron_h_puzzle.py)
- **Summary:** NVIDIA Nemotron-Labs-3 Puzzle hybrid MoE; partner/internal checkpoint, no public HF base weights located. AWQ does not fold `down_proj` scales through the squared-ReLU activation into the routed or shared experts' `up_proj`; `:nosrc` preserves `up_proj` as a quantization target.

```python
class NemotronHPuzzleQModel(NemotronHQModel):
    """GPTQ definition for NVIDIA Nemotron-Labs-3 Puzzle hybrid MoE models."""
```

## `NemotronHQModel`

- **`model_type` key(s):** `nemotron_h`
- **Creator:** NVIDIA
- **Base weights (Hugging Face):** [`nvidia/Nemotron-H-8B-Reasoning-128K`](https://huggingface.co/nvidia/Nemotron-H-8B-Reasoning-128K), [`nvidia/Nemotron-H-8B-Base-8K`](https://huggingface.co/nvidia/Nemotron-H-8B-Base-8K)
- **Definition:** [`gptqmodel/models/definitions/nemotron_h.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/nemotron_h.py)
- **Summary:** Nemotron-H hybrid Mamba/attention (+MoE) models. The bundled port uses the `model.layers` decoder root. Shares its decoder inventory with Nemotron Omni, covering shared/routed experts while retaining the router and SSM convolution unquantized. Dense and expert `up_proj` entries are not AWQ fold sources across squared ReLU; see [decoder coverage](Model-Definitions-and-Module-Tree#decoder-leaf-coverage-and-layout-repairs).
- The bundled base loader ignores `mtp.*` tensors from the checkpoint's multi-token prediction head. For a checkpoint with no attention or recurrent layers, pass `use_cache=False` and omit `cache`. The port initializes missing Mamba state-space parameters (`A_log`, `D`, and `dt_bias`) and preserves values supplied by the checkpoint. [Nemotron-H port](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/nemotron_h/modeling_nemotron_h.py)

```text
class NemotronHQModel(BaseQModel):
```

## `NemotronLabsDiffusionQModel`

- **`model_type` key(s):** `nemotron_labs_diffusion`
- **Creator:** NVIDIA
- **Base weights (Hugging Face):** [`nvidia/Nemotron-Labs-Diffusion-8B-Base`](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-8B-Base)
- **Definition:** [`gptqmodel/models/definitions/nemotron_labs_diffusion.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/nemotron_labs_diffusion.py)
- **Summary:** Nemotron Labs diffusion language models.

```text
class NemotronLabsDiffusionQModel(BaseQModel):
```

## `NemotronOmniQModel`

- **`model_type` key(s):** `nemotronh_nano_omni_reasoning_v3`
- **Creator:** NVIDIA
- **Base weights (Hugging Face):** [`nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16`](https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16)
- **Definition:** [`gptqmodel/models/definitions/nemotron_omni.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/nemotron_omni.py)
- **Summary:** The bundled Nemotron Omni port uses the shared Nemotron-H decoder declaration at `language_model.model.layers`. The plan includes shared and routed expert projections and retains the unquantized router and SSM convolution. The squared-ReLU AWQ fold restrictions are described in [decoder coverage](Model-Definitions-and-Module-Tree#decoder-leaf-coverage-and-layout-repairs). Use `batch_size=1` for image+text calibration. First-layer capture calls the bundled model's forward for both text-only and image-conditioned inputs. See [multimodal calibration](Multimodal-and-MoE-Models#glm-ocr-minimax-m3-vl-qwen3-omni-and-nemotron-omni-calibration).
- **Standalone:** The BF16 release supports [weight-only INT4 conversion and prepared vision](Loading-and-Inference#nemotron-3-nano-omni-prepared-images-and-video) and [prepared Parakeet audio](Loading-and-Inference#nemotron-3-nano-omni-prepared-audio).

```python
class NemotronOmniQModel(NemotronHQModel):
    """GPTQ wrapper for Nemotron Omni models that embed a Nemotron-H language backbone."""
```

## `NemotronParseQModel`

- **Model type** `nemotron_parse`
- **Base weights** [`nvidia/NVIDIA-Nemotron-Parse-v1.2`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Parse-v1.2), [`nvidia/NVIDIA-Nemotron-Parse-2.0`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Parse-2.0)
- **Definition** [`gptqmodel/models/definitions/nemotron_parse.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/nemotron_parse.py)
- **Decoder coverage** GPTQ and plain AWQ cover self-attention, cross-attention and the MLP. The RADIO encoder and page projection stay in floating point. See [Nemotron Parse calibration](Multimodal-and-MoE-Models#nemotron-parse-calibration).

## `Olmo2QModel`

- **`model_type` key(s):** `olmo2`
- **Creator:** Ai2
- **Definition:** [`gptqmodel/models/definitions/olmo2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/olmo2.py)
- **Summary:** OLMo 2 dense decoder with a dedicated module plan. Q/K norms and the post-feed-forward norm stay unquantized; there is no pre-attention `input_layernorm`. Declares shared-input verification for `olmo2` and uses `model.norm` before the LM head.

```python
class Olmo2QModel(LlamaQModel):
    ...
```

## `Olmo3QModel`

- **`model_type` key(s):** `olmo3`
- **Creator:** Ai2
- **Base weights (Hugging Face):** [`allenai/Olmo-3-1025-7B`](https://huggingface.co/allenai/Olmo-3-1025-7B)
- **Definition:** [`gptqmodel/models/definitions/olmo3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/olmo3.py)
- **Summary:** OLMo 3 dense decoder.
- The native OLMo 3 port uses `head_dim` for attention and default RoPE. Omit it or set it to `null` to derive the width from `hidden_size // num_attention_heads` after load-time overrides. [OLMo 3 config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/olmo3/configuration_olmo3.py)

```text
class Olmo3QModel(BaseQModel):
```

## `OlmoHybridQModel`

- **`model_type` key(s):** `olmo_hybrid`
- **Creator:** Ai2
- **Definition:** [`gptqmodel/models/definitions/olmo_hybrid.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/olmo_hybrid.py)
- **Summary:** Hybrid decoder alternating gated-DeltaNet `linear_attn` blocks with full `self_attn` blocks under `model.layers.#`. Both quantize Q/K/V/O and MLP gate/up/down projections; DeltaNet also quantizes `g_proj`. Its `a_proj`, `b_proj`, depthwise convolution, `A_log`, `dt_bias`, and normalization state stay unquantized. Uses non-strict per-layer matching and final norm `model.norm`. Qualified projection fusion covers full-attention QKV and MLP gate/up; it does not admit the DeltaNet parent.

```python
class OlmoHybridQModel(BaseQModel):
    layer_modules_strict = False
    pre_lm_head_norm_module = "model.norm"
```

## `OlmoeQModel`

- **`model_type` key(s):** `olmoe`
- **Creator:** Ai2
- **Base weights (Hugging Face):** [`allenai/OLMoE-1B-7B-0924`](https://huggingface.co/allenai/OLMoE-1B-7B-0924)
- **Traits:** MoE · dynamic experts (`num_experts`)
- **Definition:** [`gptqmodel/models/definitions/olmoe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/olmoe.py)
- **Summary:** Quantization definition for the Transformers OLMoE decoder.

```python
class OlmoeQModel(BaseQModel):
    """Quantization definition for the Transformers OLMoE decoder."""
```

## `OmniASRQModel`

- **Model type** `omniasr`
- **Definition** [`gptqmodel/models/definitions/omniasr.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/omniasr.py)
- Speech-to-text generation with a Llama transcription decoder. The bundled and standalone audio encoders expose each layer’s feed-forward block as `mlp`. The quantization plan preserves the acoustic frontend and multimodal projector. See [standalone OmniASR LLM waveform decoding](Loading-and-Inference#omniasr-llm-waveform-decoding) and [local CTC and encoder entry points](HuggingFace-Integration#local-task-entry-points).

## `OpenVLAQModel`

- **`model_type` key(s):** `openvla`
- **Creator:** OpenVLA
- **Base weights (Hugging Face):** [`openvla/openvla-7b`](https://huggingface.co/openvla/openvla-7b)
- **Definition:** [`gptqmodel/models/definitions/openvla.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/openvla.py)
- **Summary:** Quantization definition for OpenVLA checkpoints such as `openvla/openvla-7b`.

```python
class OpenVLAQModel(BaseQModel):
    """Quantization definition for OpenVLA checkpoints such as `openvla/openvla-7b`."""
```

## `OptQModel`

- **`model_type` key(s):** `opt`
- **Creator:** Meta (FAIR)
- **Base weights (Hugging Face):** [`facebook/opt-1.3b`](https://huggingface.co/facebook/opt-1.3b)
- **Definition:** [`gptqmodel/models/definitions/opt.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/opt.py)
- **Summary:** OPT dense decoder family.

```text
class OptQModel(BaseQModel):
```

## `OuroQModel`

- **`model_type` key(s):** `ouro`
- **Creator:** ByteDance Seed
- **Base weights (Hugging Face):** [`ByteDance/Ouro-1.4B`](https://huggingface.co/ByteDance/Ouro-1.4B), [`ByteDance/Ouro-2.6B`](https://huggingface.co/ByteDance/Ouro-2.6B)
- **Definition:** [`gptqmodel/models/definitions/ouro.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ouro.py)
- **Summary:** GPTQ definition for ByteDance's looped Ouro decoder.
- **Native config:** `early_exit_step` defaults to `null`. Set it to supply a fixed default exit step when a forward call omits `exit_at_step`. [Ouro decoder](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/ouro/modeling_ouro.py)

```python
class OuroQModel(BaseQModel):
    """GPTQ definition for ByteDance's looped Ouro decoder."""
```

## `Ovis2_5QModel`

- **`model_type` key(s):** `ovis2_5`
- **Creator:** AIDC-AI (Alibaba)
- **Base weights (Hugging Face):** [`AIDC-AI/Ovis2.5-9B`](https://huggingface.co/AIDC-AI/Ovis2.5-9B), [`AIDC-AI/Ovis2.5-2B`](https://huggingface.co/AIDC-AI/Ovis2.5-2B)
- **Definition:** [`gptqmodel/models/definitions/ovis2_5.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ovis2_5.py)
- **Summary:** Ovis2.5 multimodal models.
- **Native config:** `native_media_inputs` defaults to `false`. A checkpoint using the community `text_config` and `vision_config` schema enables it during config normalization. [Ovis2.5 config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/ovis2_5/configuration_ovis2_5.py)

```text
class Ovis2_5QModel(BaseQModel):
```

## `Ovis2_6_MoeQModel`

- **`model_type` key(s):** `ovis2_6_moe`
- **Creator:** AIDC-AI / ATH-MaaS
- **Base weights (Hugging Face):** [`ATH-MaaS/Ovis2.6-30B-A3B`](https://huggingface.co/ATH-MaaS/Ovis2.6-30B-A3B), [`ATH-MaaS/Ovis2.6-80B-A3B`](https://huggingface.co/ATH-MaaS/Ovis2.6-80B-A3B)
- **Traits:** MoE · dynamic experts (`num_experts`)
- **Definition:** [`gptqmodel/models/definitions/ovis2_6_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ovis2_6_moe.py)
- **Summary:** Ovis2.6 MoE multimodal models.

```text
class Ovis2_6_MoeQModel(Ovis2_5QModel):
```

## `Ovis2_6_NextQModel`

- **`model_type` key(s):** `ovis2_6_next`
- **Creator:** AIDC-AI / ATH-MaaS
- **Base weights (Hugging Face):** [`ATH-MaaS/Ovis2.6-30B-A3B`](https://huggingface.co/ATH-MaaS/Ovis2.6-30B-A3B), [`ATH-MaaS/Ovis2.6-80B-A3B`](https://huggingface.co/ATH-MaaS/Ovis2.6-80B-A3B)
- **Definition:** [`gptqmodel/models/definitions/ovis2_6_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ovis2_6_moe.py)
- **Summary:** Ovis2.6-Next multimodal models.
- **BF16 initialization:** The shared Qwen gated DeltaNet initializer samples strictly positive decay rates in FP32 and casts their logarithms to the parameter dtype. This keeps `A_log` finite when constructing a fresh BF16 model. [Decay initializer](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/qwen_delta.py#L159-L184) · [Ovis2.6-Next regression test](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/tests/test_ovis2_6_moe_local_port.py#L147-L153)

```text
class Ovis2_6_NextQModel(Ovis2_6_MoeQModel):
```

## `Ovis2QModel`

- **`model_type` key(s):** `ovis2`
- **Creator:** AIDC-AI (Alibaba)
- **Base weights (Hugging Face):** [`AIDC-AI/Ovis2-8B`](https://huggingface.co/AIDC-AI/Ovis2-8B)
- **Definition:** [`gptqmodel/models/definitions/ovis2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ovis2.py)
- **Summary:** Ovis2 multimodal models.
- **Vision checkpoint keys** — Under `model.vision_tower.transformer.encoder.layers`, the loader maps released `attention.{q,k,v,out}_proj` and `ffn.{gate,up,down}_proj` to `self_attn.{q,k,v,out}` and `mlp.{gate,up,down}`. It maps `rms_norm1` and `rms_norm2` to `input_layernorm` and `post_attention_layernorm`. Saving restores the released names.

```text
class Ovis2QModel(BaseQModel):
```

## `OvisQModel`

- **`model_type` key(s):** `ovis`
- **Creator:** AIDC-AI (Alibaba)
- **Base weights (Hugging Face):** [`AIDC-AI/Ovis1.6-Gemma2-9B`](https://huggingface.co/AIDC-AI/Ovis1.6-Gemma2-9B)
- **Definition:** [`gptqmodel/models/definitions/ovis.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ovis.py)
- **Summary:** Ovis 1.x multimodal models.

```text
class OvisQModel(BaseQModel):
```

## `PanguAlphaQModel`

- **`model_type` key(s):** `gpt_pangu`
- **Creator:** Huawei Noah's Ark Lab
- **Base weights (Hugging Face):** [`ModelCloud/pangu_alpha_2_6B`](https://huggingface.co/ModelCloud/pangu_alpha_2_6B)
- **Definition:** [`gptqmodel/models/definitions/pangu_alpha.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/pangu_alpha.py)
- **Summary:** Pangu-α; HF checkpoint hosted under the ModelCloud org.
- **Calibration:** The final top-query replay materializes `transformer.ln_f` and `transformer.wqe` from their lazy or disk-offloaded state before use, even though they sit outside the decoder layer tree. See [calibration replay](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/calibration-replay.md).

```text
class PanguAlphaQModel(BaseQModel):
```

## `PaddleOCRVLQModel`

- **Model type** `paddleocr_vl`
- **Example checkpoint** [`PaddlePaddle/PaddleOCR-VL-1.5`](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.5)
- **Definition** [`gptqmodel/models/definitions/paddleocr_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/paddleocr_vl.py)
- **Projection coverage** PaddleOCR-VL targets the text decoder’s `self_attn.{q,k,v,out}` and `mlp.{gate,up,down}`. The vision tower (`visual`) and `modality_projector` stay dense. AWQ uses plain quantization without scale folding.

## `Param2MoeQModel`

- **Model type** `param2moe`
- **Definition** [`gptqmodel/models/definitions/language_variants.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/language_variants.py)
- Param-2 MoE uses the local GLM-4-MoE decoder and quantization plan with its own config.
- **Standalone runtime:** [INT4 conversion and paged decoding](Loading-and-Inference#standalone-text-model-support) for Param2-17B-A2.4B-Thinking.

## `Phi3QModel`

- **`model_type` key(s):** `phi3`
- **Creator:** Microsoft
- **Base weights (Hugging Face):** [`microsoft/Phi-3-mini-4k-instruct`](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct)
- **Definition:** [`gptqmodel/models/definitions/phi3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/phi3.py)
- **Summary:** Phi-3.x family.

```text
class Phi3QModel(BaseQModel):
```

## `Phi3VQModel`

- **Model type** `phi3_v`
- **Checkpoints** [Phi-3 Vision](https://huggingface.co/microsoft/Phi-3-vision-128k-instruct) and [Phi-3.5 Vision](https://huggingface.co/microsoft/Phi-3.5-vision-instruct) load with the bundled processor and `trust_remote_code=False`.
- **Definition** [`gptqmodel/models/definitions/phi3_v.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/phi3_v.py)
- **Quantization** The language decoder uses `self_attn.{fused_qkv,out}` and `mlp.{gate,up,down}` after defusing. The CLIP tower and image projector stay dense. AWQ uses plain quantization without scale folding. [Image inputs](Multimodal-and-MoE-Models#phi-3-and-phi-35-vision)

## `Phi3SmallQModel`

- **Model type** `phi3small`
- **Example checkpoint** [`microsoft/Phi-3-small-8k-instruct`](https://huggingface.co/microsoft/Phi-3-small-8k-instruct)
- **Definition** [`gptqmodel/models/definitions/phi3small.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/phi3small.py)
- **Projection coverage** Phi-3-small uses the local `Phi3SmallTokenizer`. The plan targets `self_attn.{fused_qkv,out}` and `mlp.{fused_gate_up,down}`, preserving the per-KV-group QKV layout and interleaved gate and up projections.
- **AWQ replay** Packed calibration keeps documents separate in both dense and block-sparse layers. Sparse layers apply the block pattern within each document and score `self_attn.fused_qkv` during scale search.
- **Cached decoding** Block-sparse layers support prefill and single-token decoding with a growing cache. If supplied, the 2D attention mask must cover the full key sequence.

## `Phi4MMGPTQ`

- **`model_type` key(s):** `phi4mm`
- **Creator:** Microsoft
- **Base weights (Hugging Face):** [`microsoft/phi-4-multimodal-instruct`](https://huggingface.co/microsoft/phi-4-multimodal-instruct)
- **Definition:** [`gptqmodel/models/definitions/phi4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/phi4.py)
- **Summary:** Phi-4 multimodal. The bundled port uses SDPA in place of the released checkpoint's serialized `flash_attention_2` hint. It supports explicit `attn_implementation="eager"` or `"sdpa"`; an explicit Flash Attention request raises an error. [Phi-4 config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/phi4/configuration_phi4.py)
- **Audio prompts:** The bundled `phi4mm` speech encoder runs its attention forward through the registered `self_attn.q`, `self_attn.k`, `self_attn.v`, and `self_attn.out` projections. These are the names shown when inspecting the loaded encoder. [Audio attention](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/phi4/modeling_phi4.py#L185-L209)

```text
class Phi4MMGPTQ(BaseQModel):
```

## `PhiMoEGPTQForCausalLM`

- **`model_type` key(s):** `phimoe`
- **Creator:** Microsoft
- **Base weights (Hugging Face):** [`microsoft/Phi-3.5-MoE-instruct`](https://huggingface.co/microsoft/Phi-3.5-MoE-instruct)
- **Definition:** [`gptqmodel/models/definitions/phi3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/phi3.py)
- **Summary:** Phi-3.5-MoE sparse MoE.

```text
class PhiMoEGPTQForCausalLM(BaseQModel):
```

## `PhiQModel`

- **`model_type` key(s):** `phi`
- **Creator:** Microsoft
- **Base weights (Hugging Face):** [`microsoft/phi-2`](https://huggingface.co/microsoft/phi-2)
- **Definition:** [`gptqmodel/models/definitions/phi.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/phi.py)
- **Summary:** Phi-1/2 decoders.

```text
class PhiQModel(BaseQModel):
```

## `Plamo3QModel`

- **Model type** `plamo3`
- **Example checkpoint** [`pfnet/plamo-3-translate-0.8b`](https://huggingface.co/pfnet/plamo-3-translate-0.8b)
- **Definition** [`gptqmodel/models/definitions/plamo3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/plamo3.py)
- **Projection coverage** PLaMo 3 loads locally with `Plamo3Tokenizer` and the checkpoint’s `tokenizer.jsonl`. The plan targets `self_attn.{fused_qkv,out}` and `mlp.{fused_gate_up,down}` under each decoder layer and leaves normalization weights at source precision.
- **Checkpoint keys** The loader accepts released tensor names. New exports use the canonical module paths from the decoder plan.
- **AWQ** The definition supports plain packing and skips scale folding.

## `Qwen2_5_OmniGPTQ`

- **`model_type` key(s):** `qwen2_5_omni`
- **Creator:** Alibaba Qwen
- **Base weights (Hugging Face):** [`Qwen/Qwen2.5-Omni-7B`](https://huggingface.co/Qwen/Qwen2.5-Omni-7B)
- **Definition:** [`gptqmodel/models/definitions/qwen2_5_omni.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen2_5_omni.py)
- **Summary:** Qwen2.5-Omni omni-modal.
- **Native config:** `waveform_config` exposes `token2wav_config` for the shared speech generation helpers. [Qwen2.5-Omni config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/qwen2_5_omni/configuration_qwen2_5_omni.py)

```text
class Qwen2_5_OmniGPTQ(BaseQwen2_5_OmniGPTQ):
```

## `Qwen2_5_VLQModel`

- **`model_type` key(s):** `qwen2_5_vl`
- **Creator:** Alibaba Qwen
- **Base weights (Hugging Face):** [`Qwen/Qwen2.5-VL-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)
- **Definition:** [`gptqmodel/models/definitions/qwen2_5_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen2_5_vl.py)
- **Summary:** Qwen2.5-VL multimodal.
- **Native vision config:** The vision tower uses windowed attention except at layer indices in `fullatt_block_indexes`, which use full attention. [Qwen2.5-VL vision tower](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/qwen2_5_vl/modeling_qwen2_5_vl.py) · [Packed vision attention](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/_qwen2_vision.py)

```text
class Qwen2_5_VLQModel(BaseQwen2VLGPTQ):
```

## `Qwen2_5_VLTextQModel`

- **`model_type` key:** `qwen2_5_vl_text`
- **Creator:** Alibaba Qwen
- **Definition:** [`gptqmodel/models/definitions/qwen2_5_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen2_5_vl.py)
- **Summary:** Standalone text backbone with root-level decoder layers and plain-text calibration. Use [`qwen2_5_vl`](#qwen2_5_vlqmodel) for conditional generation.

## `Qwen2AudioGPTQ`

- **`model_type` key(s):** `qwen2_audio`
- **Creator:** Alibaba Qwen
- **Base weights (Hugging Face):** [`Qwen/Qwen2-Audio-7B-Instruct`](https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct)
- **Definition:** [`gptqmodel/models/definitions/qwen2_audio.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen2_audio.py)
- **Summary:** Qwen2-Audio models.
- **Standalone:** [Prepare a rendered prompt from mono PCM](Loading-and-Inference#prepare-qwen2-audio-prompts-from-pcm) and pass it to continuous dispatch.

```text
class Qwen2AudioGPTQ(BaseQModel):
```

## `Qwen2MoeQModel`

- **`model_type` key(s):** `qwen2_moe`
- **Creator:** Alibaba Qwen
- **Base weights (Hugging Face):** [`Qwen/Qwen2-57B-A14B`](https://huggingface.co/Qwen/Qwen2-57B-A14B)
- **Traits:** MoE · dynamic experts (`num_experts`)
- **Definition:** [`gptqmodel/models/definitions/qwen2_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen2_moe.py)
- **Summary:** Qwen2 MoE definition aligned to the upstream HF forward execution order.
- **Native config:** When `head_dim` is omitted or `null`, the config derives it from `hidden_size // num_attention_heads` after applying load-time overrides. Attention and RoPE use the same resolved width. [Qwen2 MoE config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/qwen2_moe/configuration_qwen2_moe.py)

```python
class Qwen2MoeQModel(BaseQModel):
    """Qwen2 MoE definition aligned to the upstream HF forward execution order."""
```

## `Qwen2QModel`

- **`model_type` key(s):** `qwen2`
- **Creator:** Alibaba Qwen
- **Base weights (Hugging Face):** [`Qwen/Qwen2-72B`](https://huggingface.co/Qwen/Qwen2-72B)
- **Definition:** [`gptqmodel/models/definitions/qwen2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen2.py)
- **Summary:** Qwen2 dense decoders.

```text
class Qwen2QModel(LlamaQModel):
```

## `Qwen2VLQModel`

- **`model_type` key(s):** `qwen2_vl`
- **Creator:** Alibaba Qwen
- **Base weights (Hugging Face):** [`Qwen/Qwen2-VL-7B-Instruct`](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct)
- **Definition:** [`gptqmodel/models/definitions/qwen2_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen2_vl.py)
- **Summary:** Qwen2-VL multimodal.
- **Native vision config:** The Qwen2-VL vision architecture uses full attention within each packed visual sequence. [Qwen2-VL vision tower](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/qwen2_vl/modeling_qwen2_vl.py) · [Packed vision attention](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/_qwen2_vision.py)
- **Standalone:** Prepare [still images](Loading-and-Inference#prepare-qwen-vl-still-images-locally) or [decoded video frames](Loading-and-Inference#prepare-qwen-vl-video-locally) with the local checkpoint processor assets.

```text
class Qwen2VLQModel(BaseQwen2VLGPTQ):
```

## `Qwen2VLTextQModel`

- **`model_type` key:** `qwen2_vl_text`
- **Creator:** Alibaba Qwen
- **Definition:** [`gptqmodel/models/definitions/qwen2_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen2_vl.py)
- **Summary:** Standalone text backbone for feature extraction, with root-level decoder layers and plain-text calibration. Use [`qwen2_vl`](#qwen2vlqmodel) for conditional generation.

## `Qwen3_5_MoeQModel`

- **`model_type` key(s):** `qwen3_5_moe`
- **Creator:** Alibaba Qwen
- **Base weights (Hugging Face):** [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)
- **Traits:** MoE · dynamic experts (`num_experts`)
- **Definition:** [`gptqmodel/models/definitions/qwen3_5_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3_5_moe.py)
- **Summary:** Qwen 3.5/3.6 MoE multimodal.

```text
class Qwen3_5_MoeQModel(BaseQwen3VLGPTQ):
```

## `Qwen3_5_MoeTextQModel`

- **`model_type` key(s):** `qwen3_5_moe_text`
- **Creator:** Alibaba Qwen
- **Base weights (Hugging Face):** [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)
- **Definition:** [`gptqmodel/models/definitions/qwen3_5_moe_text.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3_5_moe_text.py)
- **Summary:** Text-only Qwen 3.5/3.6 MoE shells use the causal LM loader and keep routed
- **Native layer schedule:** With `num_experts > 0`, a layer uses routed experts when its zero-based index is outside `mlp_only_layers` and its one-based index is divisible by `decoder_sparse_step`. The exclusion list defaults to empty and the step to `1`. The same settings apply to the multimodal MoE model's nested text config. [Qwen3.5 MoE config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/qwen3_5_moe/configuration_qwen3_5_moe.py) · [Decoder schedule](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/_qwen_hybrid.py)

```python
class Qwen3_5_MoeTextQModel(Qwen3MoeQModel):
    """Text-only Qwen 3.5/3.6 MoE shells use the causal LM loader and keep routed     experts under `model.layers`."""
```

## `Qwen3_5QModel`

- **`model_type` key(s):** `qwen3_5`
- **Creator:** Alibaba Qwen
- **Base weights (Hugging Face):** [`Qwen/Qwen3.5-397B-A17B`](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)
- **Definition:** [`gptqmodel/models/definitions/qwen3_5.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3_5.py)
- **Summary:** Qwen3_5 inherits the Llama-style layout but inserts Q/K RMS norm layers

```python
class Qwen3_5QModel(LlamaQModel):
    """Qwen3_5 inherits the Llama-style layout but inserts Q/K RMS norm layers     ahead of the attention projections. We mark those helper modules as     non-quantized so the layer walker captures the complete structure."""
```

## `Qwen3_5TextQModel`

- **`model_type` key(s):** `qwen3_5_text`
- **Creator:** Alibaba Qwen
- **Base weights (Hugging Face):** [`Qwen/Qwen3.5-397B-A17B`](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)
- **Definition:** [`gptqmodel/models/definitions/qwen3_5_text.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3_5_text.py)
- **Summary:** Text-only Qwen 3.5 shells use the standard causal LM loader and keep their
- **Native layer schedule:** `num_experts` defaults to `0`, so the feed-forward layers are dense by default. `mlp_only_layers` defaults to empty and `decoder_sparse_step` to `1`. The same settings apply to the multimodal model's nested text config. [Qwen3.5 config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/qwen3_5/configuration_qwen3_5.py)

```python
class Qwen3_5TextQModel(Qwen3QModel):
    """Text-only Qwen 3.5 shells use the standard causal LM loader and keep their     decoder stack directly under `model.layers`."""
```

## `Qwen3_VL_MoeQModel`

- **`model_type` key(s):** `qwen3_vl_moe`
- **Creator:** Alibaba Qwen
- **Base weights (Hugging Face):** [`Qwen/Qwen3-VL-30B-A3B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct)
- **Definition:** [`gptqmodel/models/definitions/qwen3_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3_vl.py)
- **Summary:** Qwen3-VL MoE multimodal.

```python
class Qwen3_VL_MoeQModel(BaseQwen3VLGPTQ):
    """Qwen3-VL MoE decoder with defused per-expert linear projections."""
```

## `Qwen3_VLQModel`

- **`model_type` key(s):** `qwen3_vl`
- **Creator:** Alibaba Qwen
- **Base weights (Hugging Face):** [`Qwen/Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)
- **Definition:** [`gptqmodel/models/definitions/qwen3_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3_vl.py)
- **Summary:** Qwen3-VL dense multimodal.

```text
class Qwen3_VLQModel(BaseQwen3VLGPTQ):
```

## `Qwen3MoeQModel`

- **`model_type` key(s):** `qwen3_moe`
- **Creator:** Alibaba Qwen
- **Base weights (Hugging Face):** [`Qwen/Qwen3-30B-A3B`](https://huggingface.co/Qwen/Qwen3-30B-A3B)
- **Traits:** MoE · dynamic experts (`num_experts`)
- **Definition:** [`gptqmodel/models/definitions/qwen3_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3_moe.py)
- **Summary:** Qwen3 MoE. GPTQ and AWQ resolve the gate, up, and down projections per layer, including dense MLP layers selected by `mlp_only_layers` and layers with routed experts.

```text
class Qwen3MoeQModel(BaseQModel):
```

## `Qwen3NextGPTQ`

- **`model_type` key(s):** `qwen3_next`
- **Creator:** Alibaba Qwen
- **Base weights (Hugging Face):** [`Qwen/Qwen3-Next-80B-A3B-Instruct`](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct)
- **Traits:** MoE · dynamic experts (`num_experts`)
- **Definition:** [`gptqmodel/models/definitions/qwen3_next.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3_next.py)
- **Summary:** GPTQ config for Qwen3-Next (HF: Qwen3Next*), supporting:

```python
class Qwen3NextGPTQ(BaseQModel):
    """GPTQ config for Qwen3-Next (HF: Qwen3Next*), supporting:       - Mixed token mixers per layer: 'full_attention' (self_attn.*) and 'linear_attention' (linear_attn.*)       - Dense MLP (Qwen3NextMLP) and Sparse MoE (Qwen3NextSparseMoeBlock)       - Dynamic expert indexing via config.num_experts"""
```

## `Qwen3OmniMoeGPTQ`

- **`model_type` key(s):** `qwen3_omni_moe`
- **Creator:** Alibaba Qwen
- **Base weights (Hugging Face):** [`Qwen/Qwen3-Omni-30B-A3B-Instruct`](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct)
- **Traits:** MoE · dynamic experts (`num_experts`)
- **Definition:** [`gptqmodel/models/definitions/qwen3_omni_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3_omni_moe.py)
- **Summary:** Qwen3-Omni omni-modal MoE with processor-based image+text calibration. The conversation media adapter is image-only, not an audio/video calibration path. See [multimodal calibration](Multimodal-and-MoE-Models#glm-ocr-minimax-m3-vl-qwen3-omni-and-nemotron-omni-calibration).
- **Native config:** `waveform_config` exposes `code2wav_config` for the shared speech generation helpers. [Qwen3-Omni config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/qwen3_omni_moe/configuration_qwen3_omni_moe.py)

```text
class Qwen3OmniMoeGPTQ(BaseQModel):
```

## `Qwen3QModel`

- **`model_type` key(s):** `qwen3`, `marin`
- **Creator:** Alibaba Qwen
- **Base weights (Hugging Face):** [`Qwen/Qwen3-32B`](https://huggingface.co/Qwen/Qwen3-32B)
- **Marin-32B Base:** The published checkpoint declares `qwen3` and uses the Qwen3 standalone decoder and calibrated GPTQ plan. A checkpoint that declares the `marin` alias uses the same route. [Checkpoint metadata](https://huggingface.co/marin-community/marin-32b-base/blob/f19b346615212ff9a6d92c10861a9cdb100cbf97/config.json)
- **Definition:** [`gptqmodel/models/definitions/qwen3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3.py)
- **Summary:** Qwen3 inherits the Llama-style layout and adds Q/K RMS norm layers. The shared attention module leaves the sliding window unset if the caller's config has no `layer_types` schedule. [Qwen3 attention](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/qwen3/modeling_qwen3.py)

```python
class Qwen3QModel(LlamaQModel):
    """Qwen3 inherits the Llama-style layout but inserts Q/K RMS norm layers     ahead of the attention projections. We mark those helper modules as     non-quantized so the layer walker captures the complete structure."""
```

## `Qwen4ExpQModel`

- **`model_type` key(s):** `qwen4_exp`
- **Creator:** Alibaba Qwen
- **Base weights (Hugging Face):** [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)
- **Traits:** MoE · dynamic experts (`num_experts`)
- **Definition:** [`gptqmodel/models/definitions/qwen4_exp.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen4_exp.py)
- **Summary:** Qwen3.8-Flash-Next / Qwen4 experimental multimodal MoE. Text-only configurations select [`Qwen4ExpTextQModel`](#qwen4exptextqmodel).

```python
class Qwen4ExpQModel(BaseQModel):
    """Qwen3.8-Flash-Next / Qwen4 experimental multimodal MoE."""
```

## `Qwen4ExpTextQModel`

- **`model_type` key(s):** `qwen4_exp_text`
- **Creator:** Alibaba Qwen
- **Base weights (Hugging Face):** [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)
- **Definition:** [`gptqmodel/models/definitions/qwen4_exp.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen4_exp.py)
- **Summary:** Causal LM for experimental Qwen4 checkpoints. A `qwen4_exp` config that specifies `language_model_only` or an architecture ending in `ForCausalLM` resolves here. The original experimental 35B-A3B structural signature also selects this decoder.

```python
class Qwen4ExpTextQModel(Qwen4ExpQModel):
    """Qwen4-Exp text-only checkpoints with the standalone decoder layout."""
```

From a GPT-QModel source checkout, you can generate a tiny random-weight fixture or print the experimental 35B-A3B preset configuration.

```bash
python tools/qwen4_synth.py --output /tmp/qwen4-tiny
python tools/qwen4_synth.py --preset leaked --dry-run
```

The fixture exercises Gated DeltaNet, Qwen Sparse Attention, and per-layer embeddings (PLE). The repository's CPU test covers 4-bit GPTQ quantization, save, reload, and generation using a synthetic checkpoint. See the [architecture and tooling guide](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/qwen4.md) and the [round-trip test](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/tests/test_qwen4_support.py).

When building a config in Python with `qwen4_35b_text_config()`, use `layers_hidden`, `attention_heads`, `key_value_heads`, `experts`, and `experts_per_token` to override the geometry, as the tiny fixture does. The preset applies overrides before generating the attention schedule. With no explicit `layer_types`, `full_attention_interval` defaults to 4 and places indexed attention at every interval-th layer. The interval must be positive and divide `layers_hidden`. [Preset](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen4.py) · [Tiny fixture](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/tools/qwen4_synth.py)

## `Qwen4MoeQModel`

- **`model_type` keys:** `qwen4_moe`, `qwen4moe`
- **Creator:** Alibaba Qwen
- **Base weights (Hugging Face):** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- **Definition:** [`gptqmodel/models/definitions/qwen4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen4.py)
- **Summary:** Released Qwen4 with routed and shared experts and a vision tower. Quantization targets `model.language_model.layers`. Text-only configurations select [`Qwen4MoeTextQModel`](#qwen4moetextqmodel).

## `Qwen4MoeTextQModel`

- **`model_type` key:** `qwen4_moe_text`. Text-only `qwen4_moe` and `qwen4moe` configs also select this class.
- **Creator:** Alibaba Qwen
- **Definition:** [`gptqmodel/models/definitions/qwen4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen4.py)
- **Summary:** Released Qwen4 MoE causal LM with the decoder at `model.layers`.

## `Qwen4QModel`

- **`model_type` keys:** `qwen4`, `qwen4_dense`, `qwen4dense`
- **Creator:** Alibaba Qwen
- **Definition:** [`gptqmodel/models/definitions/qwen4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen4.py)
- **Summary:** Released Qwen4 with dense feed-forward layers and a vision tower. Quantization targets `model.language_model.layers`. Text-only configurations select [`Qwen4TextQModel`](#qwen4textqmodel).

## `Qwen4TextQModel`

- **`model_type` keys:** `qwen4_text`, `qwen4_dense_text`. Text-only `qwen4`, `qwen4_dense`, and `qwen4dense` configs also select this class.
- **Creator:** Alibaba Qwen
- **Definition:** [`gptqmodel/models/definitions/qwen4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen4.py)
- **Summary:** Released dense Qwen4 causal LM with the decoder at `model.layers`.

For the released dense and MoE families, the loader selects the text definition when the config sets `language_model_only` or declares an architecture ending in `ForCausalLM`. When the checkpoint declares `Qwen4Tokenizer`, the loader reads the serialized bundle in `tokenizer-compat/`. The multimodal processor falls back to the tokenizer's chat template when the processor has none. [Qwen4 port notes](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/qwen4.md)

The released dense text config defaults to `num_experts=0` and an empty `ple_layer_ids` list. The bundled decoder uses dense feed-forward blocks at zero experts and adds per-layer embeddings only at the one-based layer numbers in `ple_layer_ids`. [Dense config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/qwen4/configuration_qwen4.py) · [Decoder layer](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/qwen4/modeling_qwen4.py)

The released and experimental text configs group per-layer embedding and n-gram settings under `config.ple` and gated DeltaNet geometry under `config.delta_net`. Checkpoint JSON keeps flat fields such as `ple_layer_ids`, `engram_bits`, and `linear_num_key_heads`. For a decoder with Engram tables, the default `engram_bits=null` selects dense embeddings and a stored bit width selects packed embeddings. DeltaNet geometry requires positive integer dimensions and head counts, and the value-head count must be a multiple of the key-head count. [Engram embedding selection](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/_qwen4_components.py) · [Released dense config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/qwen4/configuration_qwen4.py) · [Experimental config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/qwen4_exp/configuration_qwen4_exp.py) · [DeltaNet geometry](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/deltanet_config.py)

The released and experimental Qwen4 text configs expose compressed-attention indexer geometry as `config.indexer`. Checkpoint JSON retains flat `indexer_*` fields. An enabled indexer uses one KV head and requires the indexer budget to divide evenly into compression groups. [Indexer fields](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/qwen4_indexer_config.py)

The native Agnes, Lara Mini, OLMo Hybrid, Qwen3-Next, and Qwen3.5 text configs also expose their gated DeltaNet geometry under `config.delta_net`, with family-specific defaults and flat `linear_*` checkpoint fields. The head-count divisibility check runs on the resolved group after the related fields are available. [DeltaNet config and field mapping](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/deltanet_config.py) · [Group resolution](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/config_group.py)

## `QwenDriveQModel`

- **`model_type` key(s):** `qwen_drive`
- **Creator:** Alibaba Qwen
- **Base weights (Hugging Face):** [`Qwen/Qwen-Drive-1.0-4B`](https://huggingface.co/Qwen/Qwen-Drive-1.0-4B/tree/28484089a7cc8c335cf5089fb0745cf7c49b6eaa)
- **Definition:** [`gptqmodel/models/definitions/qwen_drive.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen_drive.py)
- **Summary:** Uses the bundled Qwen-Drive config and model classes and quantizes the `vlm.*` decoder.
- **Standalone inference:** Use [prepared Qwen-Drive image and video inputs](Loading-and-Inference#more-prepared-image-and-video-routes) for VLM generation.

```python
class QwenDriveQModel(Qwen3_5QModel):
    """Quantization definition for the ``vlm.*`` part of Qwen-Drive."""
```

## `QwenQModel`

- **`model_type` key(s):** `qwen`
- **Creator:** Alibaba Qwen
- **Base weights (Hugging Face):** [`Qwen/Qwen1.5-7B-Chat`](https://huggingface.co/Qwen/Qwen1.5-7B-Chat)
- **Definition:** [`gptqmodel/models/definitions/qwen.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen.py)
- **Summary:** Qwen 1.x/1.5 dense decoders.

```text
class QwenQModel(BaseQModel):
```

## `Raon1MiniQModel`

- **`model_type` key(s):** `raon1_mini`
- **Creator:** KRAFTON
- **Base weights (Hugging Face):** [`KRAFTON/Raon-1-mini-preview`](https://huggingface.co/KRAFTON/Raon-1-mini-preview)
- **Traits:** MoE · dynamic experts (`num_experts`)
- **Definition:** [`gptqmodel/models/definitions/raon1_mini.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/raon1_mini.py)
- **Summary:** KRAFTON Raon-1 mini hybrid RDA/MLA model with routed MoE layers.
- **MXFP8 re-quantization** — You can pass the released MXFP8 checkpoint directly to the 4-bit quantization workflow. The loader preserves packed float8 expert weights. Before quantizing each layer, GPT-QModel expands that layer’s routed experts using `weight_scale_inv`, so you can skip a full dense conversion. [Weight loader](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/weight_loader/loader.py)
- **Generation:** The native `generate()` accepts `presence_penalty` and otherwise reads it from the generation config. If that config omits it, no presence penalty is applied. [Generation config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/raon1_mini/configuration_raon1_mini.py) · [Generation method](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/raon1_mini/modeling_raon1_mini.py)
- **Standalone:** [INT4 conversion, calibrated GPTQ, and paged text generation](Loading-and-Inference#dbrx-and-raon1-mini-text) from dense or published MXFP8 weights.

```python
class Raon1MiniQModel(BaseQModel):
    """KRAFTON Raon-1 mini hybrid RDA/MLA model with routed MoE layers."""
```

The native text config accepts `recurrent_attention` for RDA head count and width, decay rank, convolution kernel size, and gate lower bound. Saving retains the checkpoint's `rda_config` mapping and top-level `rda_decay_rank`, including additional entries already present in `rda_config`. [Raon configuration](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/raon1_mini/configuration_raon1_mini.py)

## `RicursiveQModel`

- **`model_type` key(s):** `ricursive`
- **Creator:** Ricursive AI
- **Base weights (Hugging Face):** [`ricursiveAI/Ripple-65B-Preview`](https://huggingface.co/ricursiveAI/Ripple-65B-Preview), [`ricursiveAI/Ripple-65B-Base-Preview`](https://huggingface.co/ricursiveAI/Ripple-65B-Base-Preview)
- **Traits:** hybrid full/sliding attention · gated attention · PeriNorm
- **Definition:** [`gptqmodel/models/definitions/ricursive.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ricursive.py)
- **Summary:** Ricursive Ripple uses a Llama-like decoder tree with an additional attention `g_proj`, per-head Q/K RMSNorm, and pre/post-feedforward norms. Each layer quantizes attention q/k/v/g/o and MLP gate/up/down projections. The bundled Ripple port supplies the config, model, tokenizer and generation behavior. See [Model Definitions](Model-Definitions-and-Module-Tree#ricursive-ripple) for value-residual input-sharing constraints.
- **Standalone runtime:** [INT4 conversion and paged decoding](Loading-and-Inference#standalone-text-model-support) from the BF16 releases.

```text
class RicursiveQModel(BaseQModel):
```

## `RwgQModel`

- **`model_type` key(s):** `refinedWebModel`, `refinedWeb`
- **Creator:** Technology Innovation Institute (TII)
- **Definition:** [`gptqmodel/models/definitions/rw.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/rw.py)
- **Summary:** Legacy RefinedWeb decoder layout with `ln_1` and `ln_2`. The `falcon` key selects [`FalconQModel`](#falconqmodel) instead.

```text
class RwgQModel(BaseQModel):
```

## `SarvamMLAQModel`

- **Model type** `sarvam_mla`
- **Definition** [`gptqmodel/models/definitions/language_variants.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/language_variants.py)
- Sarvam-105B uses the local DeepSeek-V3 decoder and quantization plan with its own config.

## `SarvamMoEQModel`

- **Model type** `sarvam_moe`
- **Definition** [`gptqmodel/models/definitions/language_variants.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/language_variants.py)
- Sarvam-30B uses the local GLM-4-MoE decoder and quantization plan with its own config.

## `SDARQModel`

- **Model type** `sdar`
- **Example checkpoint** [`JetLM/SDAR-1.7B-Chat`](https://huggingface.co/JetLM/SDAR-1.7B-Chat)
- **Definition** [`gptqmodel/models/definitions/sdar.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/sdar.py)
- **Quantization** SDAR targets `self_attn.{q,k,v,out}` and `mlp.{gate,up,down}`. It uses plain AWQ without scale folding and disables projection fusion.
- **Generation** Pass one nonempty, unpadded prompt to `model.generate()`. The [block-diffusion sampler](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/sdar/modeling_sdar.py) defaults to `max_new_tokens=128`, `block_size=8`, `rounds=8` and `strategy="sequential"`. It rounds the prompt length plus the token budget up to a full block. For an exact upper bound on the continuation, slice the result with `output[:, prompt_length:prompt_length + max_new_tokens]`. SDAR does not support `continuous_dispatch()`.

## `SenseNovaLoopQModel`

- **`model_type` key(s):** `sensenova_loop`
- **Base weights (Hugging Face):** [`sensenova/SenseNova-Loop-9B`](https://huggingface.co/sensenova/SenseNova-Loop-9B)
- **Traits:** processor-backed Qwen3.5-style decoder layout
- **Definition:** [`gptqmodel/models/definitions/sensenova_loop.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/sensenova_loop.py)
- **Summary:** Uses the bundled SenseNova-Loop model and processor. [Calibration captures every visit](Quantization-Lifecycle#stageinputscapture) in the native forward, but each physical `model.language_model.layers.#` layer's attention/MLP projections are quantized only once. The `mhc_attn`/`mhc_ffn` residual routers remain dense FP32; auxiliary `mtp.*` tensors are preserved. Projection fusion is withheld (`fusable=None`), not inherited from Qwen3.5. Registry/definition support is not an end-to-end quality claim for every method.
- **Standalone:** Prepare [still images](Loading-and-Inference#prepare-qwen-vl-still-images-locally) or [decoded video frames](Loading-and-Inference#prepare-qwen-vl-video-locally) with the Qwen-VL processors.

```text
class SenseNovaLoopQModel(LoopedLayerCaptureMixin, Qwen3_5QModel):
```

## `SmolVLMQModel`

- **`model_type` key(s):** `smolvlm`
- **Creator:** HuggingFaceTB
- **Base weights (Hugging Face):** [`HuggingFaceTB/SmolVLM-Instruct`](https://huggingface.co/HuggingFaceTB/SmolVLM-Instruct), [`HuggingFaceTB/SmolVLM-256M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct)
- **Definition:** [`gptqmodel/models/definitions/smolvlm.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/smolvlm.py)
- **Summary:** SmolVLM compact multimodal models.

```text
class SmolVLMQModel(BaseQModel):
```

## `SolarOpen2QModel`

- **`model_type` key(s):** `solar_open2`
- **Creator:** Upstage
- **Base weights (Hugging Face):** [`upstage/Solar-Open2-250B`](https://huggingface.co/upstage/Solar-Open2-250B)
- **Traits:** MoE · dynamic experts (`n_routed_experts`)
- **Definition:** [`gptqmodel/models/definitions/solar_open2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/solar_open2.py)
- **Summary:** GPTQ definition for Solar Open 2's hybrid-attention MoE decoder.
- **Native config:** `mlp_bias` defaults to `false`. `hc_rate` defaults to `0`, and positive values enable hyperconnections. [Solar Open 2 config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/solar_open2/configuration_solar_open2.py)
- **Loading precision:** When you load Solar Open 2 with `GPTQModel.load` and `dtype=torch.float16` or `dtype=torch.bfloat16`, the MoE router keeps `mlp.router.weight` and `mlp.router.e_score_correction_bias` in FP32. The gate projections in routed and shared experts use the requested dtype. [Solar Open 2 model](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/solar_open2/modeling_solar_open2.py)

```python
class SolarOpen2QModel(BaseQModel):
    """GPTQ definition for Solar Open 2's hybrid-attention MoE decoder."""
```

## `SolarOpenQModel`

- **`model_type` key(s):** `solar_open`
- **Creator:** Upstage
- **Base weights (Hugging Face):** [`upstage/Solar-Open-100B`](https://huggingface.co/upstage/Solar-Open-100B)
- **Traits:** MoE · dynamic experts (`n_routed_experts`)
- **Definition:** [`gptqmodel/models/definitions/solar_open.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/solar_open.py)
- **Summary:** GPTQ definition for Solar Open's GQA MoE decoder. Solar Open 100B supports [standalone INT4 conversion and text decoding](Loading-and-Inference#afmoe-minimax-m2-solar-open-and-laguna-text).

```python
class SolarOpenQModel(BaseQModel):
    """GPTQ definition for Solar Open's GQA MoE decoder."""
```

## `Spark2_5QModel`

- **`model_type` key(s):** `spark2_5`
- **Creator:** XHToken
- **Base weights (Hugging Face):** [`XHToken/Spark-X2.5-4B`](https://huggingface.co/XHToken/Spark-X2.5-4B)
- **Definition:** [`gptqmodel/models/definitions/spark2_5.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/spark2_5.py)
- **Summary:** GPTQ definition for Spark-X2.5's hybrid-attention decoder.
- **Checkpoint paths:** The module plan and standalone exports use `self_attn.fused_qkv`. Standalone loading accepts the published `self_attn.q_k_v_proj` spelling. [Spark definition and checkpoint aliases](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/spark2_5.py)

```python
class Spark2_5QModel(BaseQModel):
    """GPTQ definition for Spark-X2.5's hybrid-attention decoder."""
```

## `Starcoder2QModel`

- **`model_type` key(s):** `starcoder2`
- **Creator:** BigCode
- **Base weights (Hugging Face):** [`bigcode/starcoder2-15b`](https://huggingface.co/bigcode/starcoder2-15b)
- **Definition:** [`gptqmodel/models/definitions/starcoder2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/starcoder2.py)
- **Summary:** StarCoder2 code models.
- The standalone calibration plan targets `mlp.up` and `mlp.down` after the attention projections. [Standalone calibration plan](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/calibration.py)
- The native StarCoder2 port resolves `head_dim` before building attention and default RoPE. An omitted or `null` value uses `hidden_size // num_attention_heads` after load-time overrides. [StarCoder2 config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/starcoder2/configuration_starcoder2.py)

```text
class Starcoder2QModel(BaseQModel):
```

## `Step3p5QModel`

- **Model type** `step3p5`
- **Example checkpoint** [`stepfun-ai/Step-3.5-Flash`](https://huggingface.co/stepfun-ai/Step-3.5-Flash)
- **Definition** [`gptqmodel/models/definitions/step3p5.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/step3p5.py)
- **Projection coverage** Step-3.5-Flash targets `self_attn.{q,k,v,out}` and dense, routed and shared `gate`, `up` and `down` projections. The attention gate, router and router bias stay at source precision. AWQ uses plain quantization without scale folding.
- **Attention** The decoder supports full and sliding attention with separate head counts and head dimensions. The local port supports SDPA.
- The loader preserves multi-token prediction (MTP) layers as extra checkpoint tensors outside the decoder replay plan.

## `Step3p7QModel`

- **Model type** `step3p7`
- **Example checkpoint** [`stepfun-ai/Step-3.7-Flash`](https://huggingface.co/stepfun-ai/Step-3.7-Flash)
- **Definition** [`gptqmodel/models/definitions/step3p7.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/step3p7.py)
- **Projection coverage** Step-3.7-Flash targets `self_attn.{q,k,v,out}` and the `gate`, `up` and `down` projections in dense MLPs, routed experts and shared experts. The attention gate, router, router bias and vision tower stay dense.
- **Quantization** The decoder uses plain AWQ without scale folding. The plan excludes the extra prediction layers and disables projection fusion.

## `Step5TextQModel`

- **Model type** `step5`
- **Definition** [`gptqmodel/models/definitions/step5.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/step5.py)
- **Projection coverage** The Step-5 Preview text decoder targets `self_attn.{q,k,v,out}` and dense, routed and shared MLP projections. The sparse indexer, attention gate and router stay at source precision. AWQ uses plain quantization without scale folding.
- Both Step-5 variants preserve MTP tensors outside the decoder plan. For image inputs, use [Step5VLQModel](#step5vlqmodel).

## `Step5VLQModel`

- **Model type** `step5_vl`
- **Example checkpoint** [`stepfun-ai/Step-5-Preview-BF16`](https://huggingface.co/stepfun-ai/Step-5-Preview-BF16)
- **Definition** [`gptqmodel/models/definitions/step5.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/step5.py)
- **Projection coverage** Step-5 Preview uses the [text decoder plan](#step5textqmodel) for image-to-text generation. The vision model and modality projector stay outside the quantization plan.
- **Image inputs** Reserve one `image_token_id` slot per projected feature. Pass overview images in `pixel_values` and optional crops in `patch_pixel_values`. For crops, set `num_patches` to one crop count per overview, totaling the number of crops. The model places each image’s crop features before its overview.
- To supply precomputed features, pass `image_embeds` alone with the text hidden size as its last dimension. [Image input handling](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/step5/modeling_step5.py)

## `StepRoboticsQModel`

- **Model type** `step_robotics`
- **Example checkpoint** [`stepfun-ai/Step3-VL-10B`](https://huggingface.co/stepfun-ai/Step3-VL-10B)
- **Definition** [`gptqmodel/models/definitions/step_robotics.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/step_robotics.py)
- **Projection coverage** Step3-VL-10B targets the Qwen3 text decoder’s `self_attn.{q,k,v,out}` and `mlp.{gate,up,down}`. The vision tower and modality projector stay dense. AWQ uses plain quantization without scale folding.
- **Image prompts** Supply one `<im_patch>` per image in prompt order. If truncation would remove image tokens, the processor raises `ValueError`. Increase `max_length` to keep the complete image spans.

## `TeleChat2QModel`

- **`model_type` key(s):** `telechat`
- **Creator:** TeleAI (China Telecom)
- **Base weights (Hugging Face):** [`Tele-AI/TeleChat2-7B-32K`](https://huggingface.co/Tele-AI/TeleChat2-7B-32K), [`Tele-AI/TeleChat2-115B`](https://huggingface.co/Tele-AI/TeleChat2-115B)
- **Definition:** [`gptqmodel/models/definitions/telechat2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/telechat2.py)
- **Summary:** TeleChat2 dense decoders.

```text
class TeleChat2QModel(BaseQModel):
```

## `UnlimitedOCRQModel`

- **`model_type` key(s):** `unlimited_ocr`, `unlimited-ocr`
- **Creator:** Baidu
- **Base weights (Hugging Face):** [`baidu/Unlimited-OCR`](https://huggingface.co/baidu/Unlimited-OCR)
- **Traits:** MoE · dynamic experts (`n_routed_experts`)
- **Definition:** [`gptqmodel/models/definitions/unlimited_ocr.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/unlimited_ocr.py)
- **Summary:** Quantization definition for Baidu Unlimited-OCR checkpoints.

```python
class UnlimitedOCRQModel(BaseQModel):
    """Quantization definition for Baidu Unlimited-OCR checkpoints."""
```

## `VoxtralGPTQ`

- **`model_type` key(s):** `voxtral`
- **Creator:** Mistral AI
- **Base weights (Hugging Face):** [`mistralai/Voxtral-Small-24B-2507`](https://huggingface.co/mistralai/Voxtral-Small-24B-2507), [`mistralai/Voxtral-Mini-3B-2507`](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507)
- **Definition:** [`gptqmodel/models/definitions/voxtral.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/voxtral.py)
- **Summary:** Voxtral audio+text models.

```text
class VoxtralGPTQ(BaseQModel):
```

## `Xing4_0QModel`

- **`model_type` key(s):** `xing4_0`
- **Creator:** XingChen-AGI
- **Base weights (Hugging Face):** [`XingChen-AGI/Xing4.0-29B-A4B`](https://huggingface.co/XingChen-AGI/Xing4.0-29B-A4B)
- **Traits:** MoE · dynamic experts (`n_routed_experts`)
- **Definition:** [`gptqmodel/models/definitions/xing4_0.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/xing4_0.py)
- **Summary:** Quantization layout for XingChen-AGI's Xing4.0 MLA/HC MoE model. The bundled port loads for inference and quantization with its local rotary helper. [Xing4.0 port](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/xing4_0/modeling_xing4_0.py)

```python
class Xing4_0QModel(BaseQModel):
    """Quantization layout for XingChen-AGI's Xing4.0 MLA/HC MoE model."""
```

## `XverseQModel`

- **`model_type` key(s):** `xverse`
- **Creator:** XVERSE
- **Base weights (Hugging Face):** [`xverse/XVERSE-13B-Chat`](https://huggingface.co/xverse/XVERSE-13B-Chat)
- **Definition:** [`gptqmodel/models/definitions/xverse.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/xverse.py)
- **Summary:** XVERSE dense decoder.

```text
class XverseQModel(LlamaQModel):
```

## `Zamba2QModel`

- **`model_type` key(s):** `zamba2`
- **Creator:** Zyphra
- **Base weights (Hugging Face):** [`Zyphra/Zamba2-7B`](https://huggingface.co/Zyphra/Zamba2-7B)
- **Definition:** [`gptqmodel/models/definitions/zamba2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/zamba2.py)
- **Summary:** Zamba2 Mamba/attention hybrid.
- **Native config:** `mamba_inner_size` defaults to `mamba_expand * hidden_size` when omitted or `null`. `hidden_mamba_act` defaults to `"silu"`. [Zamba2 config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/zamba2/configuration_zamba2.py)

```text
class Zamba2QModel(BaseQModel):
```

## `ZambaQModel`

- **`model_type` key(s):** `zamba`
- **Creator:** Zyphra
- **Base weights (Hugging Face):** [`Zyphra/Zamba-7B-v1`](https://huggingface.co/Zyphra/Zamba-7B-v1)
- **Definition:** [`gptqmodel/models/definitions/zamba.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/zamba.py)
- **Summary:** Zamba Mamba/attention hybrid.
- **Native config:** `use_mem_rope` defaults to `false`. `num_mem_blocks` controls memory-block weight sharing and defaults to `1`. [Zamba config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/zamba/configuration_zamba.py)

```text
class ZambaQModel(BaseQModel):
```

Zamba and Zamba2 expose Mamba geometry through `mixer`. In Zamba, `n_mamba_heads` must divide the expanded width. Zamba2 also groups `mamba_ngroups` and `chunk_size` and derives the scan geometry from the group count and state size. Both use flat fields in checkpoint JSON. [Zamba mixer](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/hybrid_mamba_config.py) · [Zamba2 grouped scan](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/ssd_config.py)

## `ZDTaichu5QModel`

- **`model_type` key(s):** `zdtaichu5_0`
- **Creator:** TaichuAI
- **Base weights (Hugging Face):** [`TaichuAI/ZDTaichu5.0-9B`](https://huggingface.co/TaichuAI/ZDTaichu5.0-9B)
- **Definition:** [`gptqmodel/models/definitions/zdtaichu5.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/zdtaichu5.py)
- **Summary:** Quantization definition for ``TaichuAI/ZDTaichu5.0-9B``.
- **Native vision config:** The C-RADIO tower uses `vision_config.args.model="vit_huge_patch16_224"` by default. An omitted `args.model_norm` defaults to `false`, and an omitted or `null` `args.cpe_max_size` falls back to `vision_config.max_resolution`. The default `patch_size` is `16`, `max_resolution` is `2048`, and `preferred_resolution` is `[768, 768]`. [C-RADIO config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/zdtaichu5/cradio_config.py) · [C-RADIO model](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/zdtaichu5/cradio_model.py)
- **Vision compute dtype:** The native C-RADIO tower reads `vision_config.dtype` first, then `vision_config.amp_dtype`. If neither is set, it uses `torch.float32`. [C-RADIO config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/zdtaichu5/cradio_config.py)

```python
class ZDTaichu5QModel(Qwen3_5TextQModel):
    """Quantization definition for ``TaichuAI/ZDTaichu5.0-9B``."""
```
