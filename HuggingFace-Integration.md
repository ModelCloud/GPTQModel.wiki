# Hugging Face integration 🤗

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

<a id="hugging-face-integration"></a>

Use GPT-QModel with Hugging Face model repositories, Transformers, and PEFT while keeping checkpoint and loader responsibilities clear. This page is for people loading, saving, or adapting a quantized model, and for integrators wiring those steps into another library.

## 🧭 Choose and understand

A Hugging Face repository is a distribution location; it does not tell you which quantization algorithm, packed layout, or runtime the weights require. Begin with [Choosing a Method and Dtype](Choosing-a-Method-and-Dtype) if those decisions are still open.

| Entry point | Choose this when | Consider another path when |
| --- | --- | --- |
| `GPTQModel.load()` | You want GPT-QModel’s model support, backend selection, or quantization workflow. | You need an application that owns the model lifecycle through Transformers. |
| Transformers `from_pretrained()` | The artifact is a plain GPTQ or AWQ checkpoint that Transformers' own quantizer can load. | The checkpoint uses per-module `dynamic` overrides, per-expert MoE tensors, structural rewrites, or a GPT-QModel-only `quant_method`. |
| Standalone `hf_` packing helpers | You own individual layers and need explicit feasibility, packing, or repacking. | You expect them to discover the full model architecture or run calibration. |
| PEFT / LoRA | You want an adapter around a compatible packed base model. | You expect adapter training to redefine the base checkpoint’s storage format. |

**Before you begin:** check the model architecture, quantization metadata, required optional backend, and any remote-code requirement. NVIDIA CUDA and AMD ROCm remain separate hardware contracts even when an underlying Torch runtime spells both device namespaces `cuda`.

| Reading level | Start here |
| --- | --- |
| Choose / understand | [Who owns each integration layer](#integration-layers-and-ownership) and [the loader contract](#-loader-contract-and-model-ports) |
| Use it | [Load](#loading-through-gpt-qmodel-and-transformers), [save](#saving-and-uploading-to-the-hub), or [train/interchange adapters](#peft-lora-training-and-adapter-interchange) |
| Go deeper | [Compatibility normalization](#config-dtype-tokenizer-and-remote-code-compatibility), [GGUF discovery](#gguf-artifacts-hosted-on-the-hub), and [layer packing](#stable-hf_-kernel-packing-api) |

For a standalone `.gguf` file, follow [GGUF artifact discovery](#gguf-artifacts-hosted-on-the-hub). GGUF encompasses multiple tensor qtypes; a file extension is not a dtype or a promise of Transformers compatibility.

Guide source: [hf.py](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/hf.py), [hf-interop.md](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/hf-interop.md), [local.py](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/local.py), [auto.py](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/auto.py).

### Overview

GPT-QModel integrates with the Hugging Face ecosystem at several distinct levels: model/configuration/tokenizer loading, Transformers and Optimum quantized-layer selection and packing, checkpoint serialization, PEFT adapter interoperability, and local replacements for optional Hub kernels. These layers should not be confused: a checkpoint being hosted on the Hub does not imply that every Transformers backend can execute its packing format.

This page describes [source revision 814e5240f](https://github.com/ModelCloud/GPTQModel/tree/814e5240f2aa9b5c9015c2681931af5a9670d38d), which targets only the Transformers 5.26 ABI. The base package requires Python 3.11+ and runs without Transformers. The `hf` extra adds `optimum>=2.3.0`. For fine-tuning with PEFT and Transformers' `Trainer`, install:

```bash
pip install 'gptqmodel[hf]' 'transformers[chat-template]>=5.26.0' peft accelerate
```

Backend availability still depends on hardware and optional dependencies. Selecting a CUDA kernel in Transformers does not make it usable on CPU, ROCm, or Apple silicon. See [Loading and Inference](Loading-and-Inference), [Inference Backends](Inference-Backends), and [Packing Formats and Compatibility](Packing-Formats-and-Compatibility).

## 🚀 Use it

### Running both frameworks in one process

Native quantization, checkpoint reload and generation use the bundled runtime even when Transformers is installed. If your application constructs Transformers models concurrently with GPT-QModel loads, enable the shared construction guards **before starting worker threads**.

```python
import transformers
from gptqmodel import hf_compat

hf_compat.enable(transformers)
```

The guards prevent temporary changes to the default dtype or weight tying in one thread from affecting another model under construction. The call also enables scoped Accelerate isolation and lets package tokenizers pass Transformers’ `PreTrainedTokenizerBase` checks. These settings last for the process. Repeated calls are safe. [Implementation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/hf_compat.py)

### Loading through GPT-QModel and Transformers

For a first load, choose **one** loader from the examples below. Use an existing quantized checkpoint whose method, format and architecture are supported by that loader. `BACKEND.AUTO` applies declared compatibility and priority rules; it does not benchmark your model. A portable method-specific backend is a useful diagnostic alternative when an optimized backend rejects the artifact.

After loading, keep the model’s tokenizer or multimodal processor with it. Compare prompts and token IDs against the source model before interpreting poor generation as quantization error.

For a supported quantized checkpoint, GPT-QModel owns backend selection:

```python
from gptqmodel import GPTQModel

model = GPTQModel.load("organization/quantized-model")
```

Transformers can load compatible GPTQ and AWQ checkpoints without a device map through its quantizer integration, which calls the public GPT-QModel bridge. Use `GPTQModel.load(..., placement=...)` when you need placement, sharding, or offload.

```python
from transformers import AutoConfig, AutoModelForCausalLM

model_id = "organization/quantized-model"
config = AutoConfig.from_pretrained(model_id)
config.quantization_config["backend"] = "gptq_torch"  # GPTQ example.
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    config=config,
)
```

The explicit backend above is a GPTQ example, not a backend valid for all methods. For AWQ LoRA training, use `torch_awq`, the Transformers-facing alias for `AWQ_TORCH`. The available method/format/backend combinations are described in [Kernel Backends Reference](Kernel-Backends-Reference).

Some third-party GPTQ exports, such as AutoRound's `auto_gptq` export, omit `g_idx` when `desc_act=False`. If Transformers materializes an unusable group index for one of these layers, the bridge rebuilds the contiguous mapping before kernel initialization. The mapping is `arange(in_features) // group_size` for grouped weights and all zeros for `group_size=-1`. The bridge preserves valid stored mappings, including permutations. With `desc_act=True`, an unusable group index raises `ValueError` naming the layer. Use a checkpoint that includes the original index for activation-order weights. [Bridge post-initialization](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/model.py) · [Group-index layout](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/nn_modules/qlinear/_g_idx.py)

### Saving and uploading to the Hub

#### Save a complete local artifact first

```python
# `model` is a quantized GPTQModel wrapper.
model.save("./quantized-output")
```

`save()` and `save_pretrained()` choose a writer based on model state. On an unquantized wrapper, both delegate to the underlying Transformers model's `save_pretrained()`; save the tokenizer or processor separately if you need a complete dense artifact. For an ordinary quantized model, both use `save_quantized()`. For a weight-only module-replacement checkpoint, both use `save_quantized_embeddings()` so the packed endpoints survive. The replacement writer also saves the live `generation_config.json` when available for a generative model.

`save_quantized()` requires a quantized model and writes packed safetensors with optional sharding/index, model config containing `quantization_config`, standalone `quantize_config.json`, and generation config. It preserves first-match ordering of dynamic rules after Transformers config serialization.

The writer also saves tokenizer files, then the multimodal processor so a processor-aware chat template is not overwritten by a text-only tokenizer template. It restores a source-compatible tokenizer class name instead of leaving an incompatible modern backend name in saved metadata. EoRA adapter output may be in a separate directory selected by adapter path or `eora_path`; include it intentionally when publishing. See [exported model metadata](Packing-Formats-and-Compatibility#writer-behavior-and-container-files) for when the writer preserves `auto_map` and checkpoint Python files.

For GPTQ or AWQ models loaded through the Transformers bridge, `save_pretrained()` collects weights in GPT-QModel's checkpoint serialization scope. It raises `RuntimeError` for private layouts such as Marlin or ExLlamaV2. To save from Transformers, reload with a compatible checkpoint-layout backend such as `torch` for GPTQ or `torch_awq` for AWQ. The guard applies to the bridge-loaded instance and leaves PEFT's direct `state_dict()` reads available. See [checkpoint layout handling](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/checkpoint-interop.md).

#### `push_to_hub` versus GPT-QModel serialization

There is no dedicated `GPTQModel.push_to_hub` implementation or upload-folder pipeline in this tree. `BaseQModel.__getattr__` forwards unknown attributes to the underlying HF model, so an apparent `model.push_to_hub(...)` may be the **Transformers** method. It must not be assumed to run GPT-QModel's quantized writer, preserve all auxiliary artifacts, or serialize the intended checkpoint ABI.

For reliable publication, save with GPT-QModel first, inspect/reload that directory with the intended runtime, and upload the directory using the supported Hugging Face Hub client/CLI. `utils/hub.py` exposes `create_repo` for repository creation, but does not expose `upload_folder` or `upload_file`. Those are Hub-library operations, not extra `model.save` parameters. Upload the quantization configs, safetensors and index, tokenizer/processor files, required trusted code, and intended adapter artifacts together. Avoid uploading unrelated local calibration data or credentials.

The same separation applies to an MLX-native output: save the MLX-LM checkpoint with `GPTQModel.quantize_mlx`, then publish that artifact as MLX-LM output rather than advertising it as a GPTQ safetensors checkpoint.

**Next:** validate a fresh local reload before distributing the directory. See [Packing Formats and Compatibility](Packing-Formats-and-Compatibility) for the difference between the serialization container and the packed tensor ABI.

### PEFT LoRA training and adapter interchange

#### Trainable quantized kernels

The quantized base stays frozen; train only the LoRA parameters. Inference-only kernels do not provide the gradient propagation needed through the quantized layers.

Transformers' `TrainingArguments` and `Trainer` use the installed Accelerate package even after `gptqmodel` is imported. A compatible base loaded with `AutoModelForCausalLM.from_pretrained` can use Transformers' `device_map`. Use `device=` or `placement=` for a base loaded through `GPTQModel.load`. [PEFT training recipe](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/peft.md)

| Checkpoint method | Transformers training backend |
| --- | --- |
| GPTQ | `gptq_torch` |
| AWQ | `torch_awq` |

For FP8 loaded through GPT-QModel's `FP8_TORCH` backend, PEFT can wrap `TorchFP8Linear` with LoRA. The layer exposes `qweight` as an alias of the existing packed `weight` for PEFT's GPTQ dispatcher; FP8 checkpoint tensor names do not change. This does not add training support to FP8 inference-only backends. See the [Torch FP8 layer contract](FP8-and-NVFP4#torchfp8linear-contract).

```python
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM

quant_path = "organization/quantized-model"
config = AutoConfig.from_pretrained(quant_path)
config.quantization_config["backend"] = {
    "gptq": "gptq_torch", "awq": "torch_awq",
}[config.quantization_config["quant_method"]]
base = AutoModelForCausalLM.from_pretrained(quant_path, config=config)
model = get_peft_model(base, LoraConfig(
    r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM",
))
# Train with Trainer or a training loop, then save only adapter files.
model.save_pretrained("./adapter")
```

At inference, keep the adapter separate:

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained(quant_path)
model = PeftModel.from_pretrained(base, "./adapter")
```

This `peft.LoraConfig` is the external training configuration. It is **not** the similarly named serialization dataclass in `gptqmodel.adapter.peft`.

PEFT AdaLoRA adds its adapter output in place. Trainable GPTQ Torch and Triton paths preserve backpropagation by keeping reshape views out of the custom autograd return, including in the wide-bias epilogue. Native and Triton AWQ GEMM return an owned tensor for 2-D and batched activations. See [AdaLoRA regression coverage](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_peft_adalora_training_4974.py) and the [kernel output tests](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_training_kernel_inplace_4974.py).

#### GPT-QModel's PEFT-compatible config dataclass

`gptqmodel.adapter.peft.LoraConfig` serializes adapter config for GPT-QModel/EoRA interchange. It does not create or train a PEFT model.

| Field | Default |
| --- | --- |
| `base_model_name_or_path` | `""` |
| `r`, `lora_alpha`, `lora_dropout` | `8`, `8`, `0.0` |
| `target_modules`, `exclude_modules`, `modules_to_save` | `None` |
| `fan_in_fan_out`, `use_rslora` | `False` |
| `bias` | `"none"`; annotation allows `"none"`, `"all"`, `"lora_only"` |
| `init_lora_weights` | `True`; annotated strings `gaussian`, `eva`, `olora`, `pissa`, `pissa_niter_[number of iters]`, `loftq` are subject to validation below |
| `layers_to_transform`, `layers_pattern` | `None` |
| `rank_pattern`, `alpha_pattern` | New empty dict per instance |
| `megatron_config`, `eva_config` | `None` |
| `megatron_core` | `"megatron.core"` |
| `loftq_config` | New empty dict per instance |
| `use_dora`, `lora_bias` | `False` |
| `layer_replication`, `auto_mapping` | `None` |
| `task_type`, `peft_type` | `"CAUSAL_LM"`, `"LORA"` (`peft_type` forced to `"LORA"` after init) |

GPT-QModel uses PyPcre full matches for a string `target_modules` or `exclude_modules` value and for list entries prefixed with `re:`. [Adapter target matching](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/adapter/targeting.py)

`__post_init__` converts target/exclude lists to sets. Regex `target_modules` cannot be combined with `layers_to_transform` or `layers_pattern`. A nonempty `layers_pattern` requires `layers_to_transform` to be specified; layer index `0` passes validation. It rejects LoftQ selection/config, LoRA bias, DoRA, non-default trained bias, `modules_to_save`, and layer replication. It also rejects EVA selection without an EVA config, an EVA config when not selecting EVA, and the combination of RSLoRA, rank/alpha patterns, and PiSSA/OLoRA initialization. Accepting a metadata field is not evidence that the minimal runtime implements the corresponding PEFT behavior.

`to_dict()` removes `None`, empty dict, and empty list values, converts sets to lists, and retains false/zero values. `save_pretrained(self, save_dir: str)` writes `adapter_config.json`. The loader signature is:

```python
@classmethod
def from_pretrained(
    cls,
    path: str,
    filename: str,
    *,
    allow_remote: bool = False,
    revision: Optional[str] = None,
):
    ...
```

It resolves the file through `adapter.remote.resolve_path` and rejects a declared non-LoRA `peft_type` and enabled QALoRA, aLoRA, `target_parameters`, CORDA, and `trainable_token_indices` features before filtering unknown/empty fields and constructing the dataclass. Other unknown metadata is warned about and ignored. Adapter tensor loading separately rejects recognized non-LoRA tensor layouts, DoRA magnitude vectors, saved extra modules, trained-token deltas, and bias tensors even if JSON flags are missing. This restriction applies to GPT-QModel's file-backed loader, not the external PEFT training API above. See [EoRA feature limits](EoRA#peft-compatible-loraconfig). Remote config resolution is explicitly opt-in and requires an immutable 40-character Hub commit revision. This config-only loader has no weights-digest parameter; it is not the complete adapter-loading security boundary.

#### Explicit adapters and checkpoint-manifest paths

Full adapter loading through GPT-QModel distinguishes a caller's explicit `adapter=` from an adapter path embedded in a checkpoint:

| Input/control | Contract in `adapter/remote.py` and `models/auto.py` |
| --- | --- |
| `allow_remote_adapter` | Defaults to `False`; remote loading requires explicit opt-in and an explicitly selected remote adapter. |
| `adapter_revision` | Requires exactly 40 hexadecimal characters identifying an immutable Hub commit, not a branch or tag. |
| `adapter_sha256` | Requires exactly 64 hexadecimal characters for `adapter_model.safetensors`; downloaded weights are checked against this digest. |
| Explicit local adapter directory | Resolved locally; remote opt-in/revision/hash options are rejected for this input. A nonexistent absolute or explicitly relative local path is not reinterpreted as a remote repository. |
| Explicit remote reference | Supports Hub repository IDs, nested adapter subfolders, and supported HTTPS Hugging Face blob URLs. A URL's revision must match the caller's pinned commit. |
| Checkpoint-manifest adapter path | Must resolve to an existing directory inside the checkpoint. Absolute paths, Windows drive paths, `..`, backslashes, and symlinked directory components are rejected. Adapter-file symlinks are checked separately, with a narrow exception for the checkpoint's Hub-cache blob storage. |

These controls apply to GPT-QModel's adapter resolver, not to the separate external `peft.PeftModel.from_pretrained` API. Do not treat a checkpoint's embedded adapter path as authorization to fetch arbitrary external files. See [EoRA](EoRA) for GPT-QModel adapter use.

The writer's EoRA path saves `adapter_model.safetensors` using PEFT-style `lora_A.weight`/`lora_B.weight` keys and writes a matching config (`lora_alpha` equals adapter rank). Dynamic adapter ranks become `rank_pattern`. See [EoRA](EoRA).

#### FSDP recipe and version-specific saving

`docs/peft.md` records a recipe validated with PEFT `0.21.3.dev0`, Optimum `2.3.0`, Transformers `5.20.2`, and PyTorch `2.14`, using an 8B Llama 3.1 GPTQ checkpoint on four RTX 4090 GPUs. This is a recorded recipe, not a universal compatibility matrix.

Use PEFT's maintained `examples/sft` training script and set `gptq_torch` before constructing the model. The repository's `docs/peft/fsdp_config.yaml` specifies:

| Setting | Value |
| --- | --- |
| `distributed_type`, `num_machines`, `num_processes` | `FSDP`, `1`, `4` |
| `mixed_precision`, `downcast_bf16` | `bf16`, `no` |
| Sharding, state dict | `FULL_SHARD`, `SHARDED_STATE_DICT` |
| Auto-wrap, backward prefetch | `TRANSFORMER_BASED_WRAP`, `BACKWARD_PRE` |
| `fsdp_cpu_ram_efficient_loading`, `fsdp_sync_module_states` | `true`, `true` |
| `fsdp_use_orig_params`, `fsdp_offload_params`, `fsdp_forward_prefetch` | `false`, `false`, `false` |

Before training, install PEFT's FSDP wrapping policy:

```python
from peft.utils.other import fsdp_auto_wrap_policy

if model_args.use_peft_lora and trainer.is_fsdp_enabled:
    trainer.accelerator.state.fsdp_plugin.auto_wrap_policy = fsdp_auto_wrap_policy(trainer.model)
```

With the versions recorded in the recipe, `trainer.save_model()` produced an empty adapter weights file. The documented workaround gathers a full state dict and writes normalized LoRA keys on the main process:

```python
import os
from safetensors.torch import save_file

if trainer.is_fsdp_enabled:
    trainer.accelerator.state.fsdp_plugin.set_state_dict_type("FULL_STATE_DICT")
    state_dict = trainer.accelerator.get_state_dict(trainer.model)
    trainer.save_model()
    if trainer.is_world_process_zero():
        adapter_state_dict = {
            key.replace(".default.weight", ".weight"): value.cpu().contiguous()
            for key, value in state_dict.items()
            if key.endswith((".lora_A.default.weight", ".lora_B.default.weight"))
        }
        if not adapter_state_dict:
            raise RuntimeError("FSDP full state dict contains no GPTQ LoRA tensors")
        save_file(adapter_state_dict, os.path.join(training_args.output_dir, "adapter_model.safetensors"))
else:
    trainer.save_model()
```

The launch recipe uses BF16, max length 2048, batch size 1 per GPU, gradient accumulation 4, gradient checkpointing, and LoRA rank 8/alpha 16/dropout 0.1. Keep `--use_4bit_quantization False` for the already-GPTQ checkpoint: that option would enable a separate bitsandbytes QLoRA path. Reduce sequence length if memory is insufficient. Consult the source recipe for all SFT script arguments; they belong to that external example script, not GPT-QModel's quantization API.

#### Adapter merging

PEFT cannot add dense LoRA deltas directly into packed GPTQ/AWQ weights. The project guide documents `ValueError: Cannot merge LORA layers when the model is gptq quantized` for GPTQ and `NotImplementedError` for AWQ. Keep adapters separate, or load the **original dense base**, merge there, save it, and quantize the merged model again. Do not relabel the original packed checkpoint as merged.

<!-- workflow:start -->
## Workflow at a glance

![Hugging Face integration boundaries. Transformers loading and Hub publication use different entry points.](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/huggingface-integration.svg)

**Reading the diagram:** Independent concerns, not consecutive lanes. Forwarded Transformers push_to_hub is not GPTQModel's quantized writer; Hub hosting does not guarantee runtime compatibility.

<details>
<summary>Text version of the workflow</summary>

- **Transformers loading:** Import gptqmodel → Read checkpoint config → Choose method backend → AutoModel loading.
- **Publish a local artifact:** GPTQModel writer → Check artifact contents → Reload for verification → Upload with Hub client.

</details>

[Open full-size SVG](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/huggingface-integration.svg)
<!-- workflow:end -->

## 🔬 Go deeper

Use the compatibility sections when a load fails before execution; use the packing API only when you own the layer lifecycle. A copied API name does not imply identical kernel implementation or device support.

### 🧩 Loader contract and model ports

When the Optimum GPTQ bridge calls GPT-QModel's v1-to-v2 format hook on a canonical export, the hook can restore packed tensors into the Transformers model's released-name buffers before qzero conversion. This requires a matching `gptqmodel_export_id` in the config and selected safetensors shards. If the canonical publication cannot be verified, use `GPTQModel.load()`. [Canonical GPTQ exports in the Transformers bridge](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/checkpoint-interop.md#canonical-gptq-exports-in-the-transformers-bridge)

<a id="-loader-contract-and-transformers-523-ports"></a>

<a id="native-gptqmodel-load-bridge"></a>
<a id="gptqhfquantizer-compatibility-patches"></a>

The bundled model ports target the Transformers 5.26 ABI. With `hf_compat.enable(transformers)`, Accelerate isolation applies only to GPT-QModel calls into Transformers. Native placement and inference-time CPU or disk offload use `WeightLoader` and `gptqmodel.weight_loader.hooks`. Plain Transformers calls outside that scope see the standard Accelerate availability and bindings, including when called by Optimum, PEFT, or Trainer. [WeightLoader Accelerate scope](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/weight-loader.md#accelerate-scope) · [Isolation bindings](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/_accelerate_isolation.py)

Bundled ports that inherit the shared native hooks expose the token embedding through `get_input_embeddings()` and `set_input_embeddings()`. The hooks resolve `token_embedding` and supported legacy names, including under nested text backbones. Each candidate module can declare its own `_input_embed_layer`, so both hooks can resolve a nested embedding such as Nemotron-H’s `model.embeddings`. Both hooks also recognize a token table named `embeddings` without an explicit declaration. For a composite `embeddings` module, they select the nested token table and preserve the surrounding container. [Native embedding hooks](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/auto/__init__.py)

For bundled ports that inherit the [runtime compilation hook](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/runtime/model_base.py), pass `get_compiled_call(None)` to use the device defaults. TPU and Neuron use their respective backends with `dynamic=False` and `mode="default"`. Other devices use [`CompileConfig()`](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/runtime/generation_config.py) with `backend="inductor"` and `mode="reduce-overhead"`. Repeated calls with the same configuration reuse the compiled callable. Model types containing `llama4` return the eager callable.

`LocalModelLoader.from_pretrained()` defaults to `use_kernels=False` for bundled ports. It forwards an explicitly supplied `use_kernels` value to the model's `from_pretrained()`. [Local loader](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/local.py)

The Transformers 5.23 port (#4620) removed the Optimum/AWQ native load bridge (`gptqmodel/utils/hf_load.py`), the `GptqHfQuantizer` device-map patch, the CPTC and packed-GGUF quantizer registrations, the refusing quantizers for GPT-QModel-only formats, the OpenVINO layer-type patch and the Hub-kernel loader redirect. Per-model fixes go on the loaded instance.

Transformers' and Optimum's GPTQ/AWQ integrations import GPT-QModel and call these public entry points:

| Entry point | Module | Called by |
| --- | --- | --- |
| `hf_select_quant_linear`, `hf_select_quant_linear_v2` | `gptqmodel/utils/importer.py` | Transformers/Optimum layer replacement |
| `hf_gptqmodel_post_init` | `gptqmodel/utils/model.py` | Post-weight-load kernel init |
| `hf_convert_gptq_v1_to_v2_format`, `hf_convert_gptq_v2_to_v1_format` | `gptqmodel/utils/model.py` | GPTQ v1/v2 zero-point conversion |
| `hf_pack_layer`, `hf_repack_layer`, `hf_post_init`, `hf_check_packing_feasibility`, `hf_check_best_packing_format` | `gptqmodel/utils/packing.py` | [Packing APIs](#stable-hf_-kernel-packing-api) |

A plain GPTQ or AWQ checkpoint without GPT-QModel-only features can load through `AutoModelForCausalLM.from_pretrained`. The Transformers AWQ quantizer requires `accelerate` even when you omit `device_map`. The Transformers integrations replace only `nn.Linear` modules, using the *global* quantization config. Use `GPTQModel.load` for checkpoints that rely on any of the following features.

- per-module `dynamic` `bits`/`group_size` overrides;
- per-expert MoE tensors (`experts.<n>.*.qweight`), which Transformers 5 reports as UNEXPECTED while the fused 3-D experts stay randomly initialized;
- structural rewrites (fused or defused blocks);
- GPT-QModel-only `quant_method` names.

Check expert and module coverage after loading a checkpoint through plain Transformers.

```mermaid
flowchart TD
    A["GPT-QModel checkpoint"] --> B{"loader"}
    B -->|"GPTQModel.load"| C["package-owned port, manifest-driven module build"]
    C --> D["dynamic, per-expert, rewrites and GPT-QModel-only formats honoured"]
    B -->|"AutoModelForCausalLM.from_pretrained"| E{"standard gptq/awq, no GPT-QModel-only features?"}
    E -->|"yes"| F["upstream GPTQ/AWQ path calls hf_select_quant_linear* / hf_gptqmodel_post_init"]
    E -->|"no"| G["unsupported: global config, dropped tensors or random init"]
```

#### GPT-QModel-only `quant_method` names

GPT-QModel publishes layouts Transformers does not implement. `REFUSED_HF_QUANT_METHODS` in `gptqmodel/_quant_methods.py` lists `bitsandbytes`, `exl3`, `macaq`, `nvfp4`, `cptc`, `paro` (and legacy `paroquant`), `qqq`, `twla`, `nf12`, `tt-blockfloat`, `tetra`, `gptqmodel_sinq`, and legacy `gptqmodel_fp8`. Packed GGUF safetensors publish the deliberate `gptqmodel_gguf` alias. For an unknown name, Transformers warns `Unknown quantization type ... skip the quantization` and random-initializes the linear layers. Transformers 5 registers `bitsandbytes_4bit` and `bitsandbytes_8bit`. GPT-QModel writes `bitsandbytes`.

[SINQ](SINQ#checkpoint-layout-and-compatibility) publishes `gptqmodel_sinq` because Transformers reserves `sinq` for checkpoints with `W_q` and `meta`. GPT-QModel's SINQ weights use GPTQ-shaped tensors plus `sinq_scale`, with an additional `sinq_zero` tensor for NF3 and NF4. The saved quantization config identifies the supported loader with `"gptqmodel": {"load_with": "GPTQModel.load", "hf_compatible": false}`.

At save time the writer emits an `hf_compat_warnings` entry (`gptqmodel/models/writer.py`) for each of these methods, and for per-expert quantized modules, `dynamic` AWQ, `lm_head=True`, 8-bit AWQ and packed GGUF. Each warning names the loader from `REFUSED_HF_QUANT_METHOD_REMEDIES`: `GPTQModel.load`, or `GPTQModel.load` with the ExLlamaV3 backend for EXL3.

FP8 is load-only in GPT-QModel and has no alias. Production FP8 checkpoints keep the standard `quant_method: "fp8"`, which Transformers implements. Older GPT-QModel FP8 exports (`gptqmodel_fp8`, or `fp8` with `weight_scale_semantics="inverse"`) load through `GPTQModel.load`. See [FP8 loading](FP8-and-NVFP4#load-and-select-a-backend).

| Situation | Behavior |
| --- | --- |
| Checkpoint with a GPT-QModel-only `quant_method` in plain Transformers | Transformers' own warning and random Linear weights |
| Same checkpoint through `GPTQModel.load` | Loads with the GPT-QModel kernel for the layout |
| `quant_method` Transformers already implements | Transformers' own quantizer |
| Save of a GPT-QModel-only layout | `hf_compat_warnings` entry naming the loader |

#### Placement with Transformers and GPT-QModel

With Accelerate installed, `AutoModelForCausalLM.from_pretrained(..., device_map="auto")` can dispatch compatible GPTQ and AWQ checkpoints through Transformers. The bridge accepts Accelerate's hooks and offloaded weight maps during kernel initialization. `hf_select_quant_linear` uses `device_map` for kernel selection. For native loading with `GPTQModel.load`, use `placement=` and `offload_dir=` for explicit placement and disk offload. [Device placement](Loading-and-Inference#device-placement) · [Bridge post-init source](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/model.py)

GPTQ exports record the exact quantized module set in `modules_in_block_to_quantize` when dynamic `-:` rules or the definition's `:!` tags leave decoder linears dense. Optimum uses this list to skip dense linears. [Checkpoint writer](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/writer.py)

LFM3 GPTQ exports use the released names in both the checkpoint and the quantized module list, including `self_attn.q_proj`, `self_attn.k_proj`, `self_attn.v_proj`, `self_attn.o_proj`, and `feed_forward.w1` through `feed_forward.w3`. The embedding saves as `model.embed_tokens.weight`. The attention gate stays dense as `self_attn.g_proj.weight` and is excluded from the list. [LFM3 checkpoint mapping](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/definitions/lfm3.py)

If a saved model has defused dense MLP projections, the writer logs a compatibility warning. A checkpoint with separate `gate_proj` and `up_proj` tensors needs `GPTQModel.load()` when the Transformers model expects a single `gate_up_proj` tensor. [Compatibility warnings](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/writer.py)

When a local dense MoE checkpoint contains the complete set of per-expert projections for a fused runtime bank, the bundled `LocalModelLoader` assembles that bank on reload. It combines gate and up projections where required and assembles matching bias banks when present. This supports reloading dense checkpoints saved with defused experts. [Expert bank conversion](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/runtime/checkpoint_io.py)

The defuser installs a forward method on converted MoE expert instances, using `linear_loop` as its default instance implementation. The model retains its original Transformers `experts_implementation` setting when it is saved or reused. The converted linears use canonical `gate`, `up`, and `down` names even when the fused bank uses legacy `*_proj` names. [Expert defusing](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/defusing/modeling/moe_experts_interface.py) · [MoE module paths](Multimodal-and-MoE-Models#definition-side-expert-metadata)

GPTQ and ADMM-Q saves also write `config.json`'s `quantization_config.block_name_to_quantize` when exactly one decoder-block path declared by the model definition exists in the saved model. Optimum uses that path to find the blocks on architectures such as SmolVLM2 (`model.text_model.layers`). On re-save the writer preserves a nonempty path already present in the checkpoint config. See the [checkpoint writer](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/writer.py).

See the [interop contract](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/hf-interop.md) and the [Transformers model port policy](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/transformers5-model-ports.md).

### Integration layers and ownership

| Layer | Source | Responsibility |
| --- | --- | --- |
| Public factory | `gptqmodel/models/auto.py` | `GPTQModel.load`, `from_pretrained`, `from_quantized`, method/backend dispatch, GGUF input normalization |
| Model loading helpers | `gptqmodel/utils/hf.py` | Config loading and dtype normalization, model implementation selection, tokenizer loading, generation config sanitation, meta-device shells |
| Hub facade | `gptqmodel/utils/hub.py` | Shared download, discovery, and repository helpers |
| Alternative model host | `gptqmodel/utils/modelscope.py`, `models/loader.py` | Explicitly enabled ModelScope download |
| Construction guard | `gptqmodel/hf_compat.py` | Opt-in shared lock around Transformers construction |
| Accelerate isolation | `gptqmodel/_accelerate_isolation.py` | When enabled, routes GPT-QModel calls into Transformers through GPT-QModel's placement helpers and preserves the upstream bindings for plain Transformers calls |
| Package-owned model loaders | `gptqmodel/models/local.py`, `gptqmodel/models/ports/` | `LocalModelLoader` config and modeling code for every `MODEL_MAP` definition on the Transformers 5.26 ABI |
| Stable packing API | `gptqmodel/utils/packing.py`, `utils/importer.py`, `nn_modules/qlinear/__init__.py` | External kernel selection, feasibility, packing, repacking, and initialization |
| Local Hub kernels | `gptqmodel/hf_kernels/` | Causal convolution and Mamba-compatible Torch ports |
| Adapter interchange | `gptqmodel/adapter/peft.py`, `adapter/remote.py`, `models/writer.py` | PEFT-compatible LoRA config and EoRA serialization; explicit remote adapter resolution |
| Checkpoint writer | `gptqmodel/models/writer.py` | Local packed safetensors, model/quantization config, tokenizer, processor, and remote-code files |

### Config, dtype, tokenizer, and remote-code compatibility

Bundled ports merge mapping overrides for declared child configs before constructing the child. For example, a Qwen3.5 config loaded with `text_config={"num_hidden_layers": 2}` derives a two-layer schedule when the saved child omits `layer_types`. If the checkpoint explicitly supplies a schedule, provide a matching `layer_types` override when changing the layer count. [Config merge](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/configuration.py)

#### Dtype migration

These signatures are from `gptqmodel/utils/hf.py`:

```python
def get_hf_config_dtype(config: Any) -> Optional[torch.dtype]:
    ...

def set_hf_config_dtype(config: Any, dtype: torch.dtype) -> None:
    ...

def normalize_torch_dtype_kwarg(
    kwargs: dict[str, Any],
    *,
    api_name: str,
    explicit_dtype: Any = _MISSING,
) -> Any:
    ...
```

`get_hf_config_dtype` reads `config.dtype` first and falls back to `torch_dtype` if the modern attribute is absent. When `dtype` is `None`, it checks for stored legacy metadata in `__dict__`. It accepts `torch.dtype` values and strings such as `"float16"` or `"torch.float16"`, trimming whitespace and the optional `torch.` prefix. The resolved value must be a `torch.dtype`, otherwise the helper raises `ValueError`. If neither field supplies a value, it returns `None`.

`normalize_torch_dtype_kwarg` consumes deprecated `torch_dtype`, warns once, and normalizes to `dtype`. It resolves both arguments before comparing them, so `dtype=torch.float16` and `torch_dtype="torch.float16"` agree. A missing, `None`, or `"auto"` modern dtype can be replaced by the legacy argument. An explicit modern dtype and a different resolved legacy value raise `ValueError`. With `explicit_dtype` supplied, the helper returns the chosen value. Otherwise it writes the chosen value to `kwargs["dtype"]` when a dtype argument was provided.

<a id="native-support-takes-precedence-over-remote-model-code"></a>

#### Native support and remote model layouts

```python
def resolve_trust_remote_code(
        model_id_or_path: Optional[str], *, trust_remote_code: bool, **config_load_kwargs
) -> bool:
    ...

def has_native_transformers_causallm_support(model_id_or_path: Optional[str]) -> bool:
    ...

```

An explicit `False` returns immediately. For a `True` request, the resolver reads the selected config and checks the local model loader first. The causal LM probe also uses GPT-QModel’s bundled config and model registries. Bailing/Ling's MLA layout and Qwen-Drive both use GPT-QModel's bundled implementations. If the package cannot resolve the checkpoint, the request goes through the [checkpoint Python gate](#model-ports-and-checkpoint-python). See the [trust resolver](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/hf.py).

#### Tokenizer normalization

The MiniMax M3 VL, InternS1, Kimi K3, MAGE-VL, OmniASR, and Phi-4 multimodal processor paths use TokeNicer when loading their own tokenizers.

Fuyu, GIT, Inkling2 Loop and MOSS Transcribe Diarize normalize internally loaded tokenizers with `Tokenicer.load` and the model config. Nemotron Omni uses `load_hf_tokenizer` for the same purpose. These paths pass `trust_remote_code=False` and reuse an explicitly supplied tokenizer. [Processor loading tests](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_processor_tokenicer_loading.py)

When Kimi K2.5 loads its own tokenizer, the processor receives the underlying tokenizer after TokeNicer normalization. The OmniASR processor enables native Fuse decoding for eligible saved graphs when available. [Kimi K2.5 processor](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/kimi_k25/processing_kimi_k25.py) · [OmniASR loader](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/omniasr/tokenization_omniasr.py)

Eligible package-owned ByteLevel tokenizers use TokeNicer’s compact decoder when available, then its bounded decoder on supported builds. The provider handles other ID containers and requests outside the native decoder’s limits. Bundled providers include GPT-2, GPT-NeoX, CodeGen (also used by Phi checkpoints), and Qwen3.5. Whisper uses native text reconstruction for eligible transcripts and retains its prompt, timestamp, and normalization handling. The Phi-4 Multimodal tokenizer and its processor can also use the native decoder with the released ByteLevel assets. [ByteLevel decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/owned-tokenizer-lifecycle.md#released-tokenicer-bytelevel-decoding) · [Whisper transcript decode](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/owned-tokenizer-lifecycle.md#whisper-transcript-decode) · [Phi-4 tokenizer](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/phi4/tokenization_phi4.py)

Model definitions that load their tokenizer directly can also use native decoding for BPE graphs with a ByteLevel decoder. Examples include ERGO, Raon1 Mini, Ricursive, ZDTaichu5, MOSS and MiniCPM-o. The loader skips this optimization with `use_fast=False`, a supplied `gguf_file`, or an explicit pipeline such as `tokenizer_file` or `decoder`. [Decoder selection](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/owned_bytelevel.py#L232-L256) · [Model coverage](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_definition_tokenizer_native_decode.py)

On little-endian CPython 3.12, compatible TokeNicer builds use `decode_str` after checking the token IDs. For eligible ByteLevel requests, pass the 2-D PyTorch tensor from `generate()` directly to `batch_decode()`. It converts the tensor once and decodes each row just as it would for nested lists or tuples. Flat inputs, NumPy arrays and requests requiring whitespace cleanup use the standard provider. [Batch decoding](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/owned_bytelevel.py)

GPT-QModel selects bundled GPT ByteLevel, Qwen2 and Qwen3.5 providers by the resolved tokenizer class. For example, `dots3_note_text` can use `Qwen2Tokenizer` and `qwen4_exp_text` can use `Qwen3_5Tokenizer`. The text-only aliases `qwen2_vl_text` and `qwen2_5_vl_text` keep their vendored Qwen2 provider. Qwen2-Audio, InternVL and Ovis2 pass the loaded tokenizer to their processors. [Provider selection](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/auto/__init__.py) · [Alias coverage](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_qwen_owned_alias_routing.py)

When the loader selects the bundled Qwen2 tokenizer, eligible assets also use this path across Qwen2-VL, Qwen2.5-VL, Qwen3-VL (including MoE), Qwen2-Audio, Qwen2.5-Omni, Qwen3-Omni MoE, Qwen1.5-MoE, Qwen3-MoE, Qwen3-Next, LLaVA-OneVision-1.5, and qualifying InternVL and Ovis2.5/Ovis2.6 checkpoints. Package-owned saved BPE graphs with a decoder sequence containing only ByteLevel also qualify, as in released LFM2 and LFM2-VL tokenizers. A warm BPE decoder can reuse the native path when it ignores a cleanup request under the standard BPE cleanup policy. [Provider selection](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/standalone-transformers-coverage.md) · [Serialized graph selection](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/owned_serialized.py) · [BPE cleanup handling](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/owned_bytelevel.py)

The released DeepSeek V2 and V3 ByteLevel graphs with the historical Llama fast tokenizer honor the checkpoint’s saved BOS and EOS settings. Explicit `add_bos_token` and `add_eos_token` options take precedence, and `add_special_tokens=False` omits the inserted tokens. The provider uses TokeNicer’s native ByteLevel decoder for eligible requests when available. [DeepSeek release defaults](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/owned-tokenizer-lifecycle.md#deepseek-bytelevel-release-defaults)

Fuyu and Persimmon can use native ByteFallback decode. GPT-QModel requires TokeNicer 0.1.14 or later for legacy tokenizer support, including Japanese vocabulary and Moses helpers. TokeNicer also handles word splitting for CTRL and BlenderBot Small, legacy BERT text cleanup, RoFormer word spans, Marian and PLBART tokenization helpers, and SentencePiece-to-BPE merge ordering. It supplies the ByteFallback and Fuse decode helpers. Xverse can use native ByteFallback decoding with eligible BPE vocabularies of up to 131,072 entries. The existing decoder handles requests outside the native decoder's limits and preserves malformed-byte replacement behavior. OmniASR LLM's native Fuse decode filters duplicate spellings of special tokens for `skip_special_tokens=True`. [ByteFallback lifecycle](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/owned-tokenizer-lifecycle.md#fuyu-and-persimmon-bytefallback-decode) · [OmniASR tokenizer](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/omniasr/tokenization_omniasr.py) · [Xverse decoder selection](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/xverse/tokenization_xverse.py)

Saved-graph encoding works independently of native decoding. With encoder support alone, eligible Qwen2, Qwen3.5, Qwen4, GPT ByteLevel, OmniASR, and DeepSeek tokenizers can use the bundled provider for encoding and its regular decoder for decoding. [Tokenizer lifecycle](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/owned-tokenizer-lifecycle.md)

With a compatible TokeNicer saved-graph encoder, eligible bundled fast Fuyu, Persimmon, Qwen2, Qwen3.5, and Qwen4 tokenizers can return IDs directly for plain single-string `encode()` calls after building and verifying the graph. MiniCPM-V checkpoints with `tokenizer.json` can use the same route. Persimmon's Unigram graph can use the encoder independently of native decode support. Paired inputs and calls requesting padding, truncation, or tensors use the standard provider. The tokenizer releases the graph and falls back to the provider if the vocabulary size changes, native encoding fails, or the first three graph encodes are no faster on average than the recorded provider encodes. [Fuyu provider](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/fuyu/tokenization_fuyu.py) · [Persimmon routing](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/owned_serialized.py) · [Qwen provider mixin](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/qwen_calibration.py) · [MiniCPM-V provider](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/minicpmv/tokenization_minicpmv.py) · [Saved-graph encoding](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/owned-tokenizer-lifecycle.md#saved-graph-plain-id-encoding)

Tokenizers using the saved-graph mixin retire the graph when you call `add_tokens()` or `add_special_tokens()`. This includes marking a token already in the vocabulary as special. [Added-token handling](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/saved_graph_encode.py)

Eligible serialized graphs also use this path for the bundled TeleChat2, DeepSeek V3, Dory, Nemotron Omni, Ricursive, Unlimited OCR, ZDTaichu5, ERGO, MiniCPM-o, MOSS, and Raon1 Mini tokenizer implementations. [Owned serialized backend](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/owned_serialized.py) · [Plain encode mixin](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/saved_graph_encode.py)

The bundled DeepSeek and OmniASR backends, legacy BERT tokenizer, and ByteLevel Llama tokenizer can also use a verified saved graph for plain single-string `encode()`. [Provider tests](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_saved_graph_more_providers.py)

Eligible CodeGen, GPT-2, GPT-NeoX, and Whisper ByteLevel tokenizers can also use the saved graph for plain single-string `encode()`. The same route is available when the loader selects the bundled Rust-backed CLIP, Cohere, Gemma, Parakeet, RoBERTa, or SigLIP2 tokenizer and verifies its graph. [Owned ByteLevel providers](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/gpt_bytelevel.py) · [Bundled Rust providers](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/owned_serialized_providers.py)

Dream checkpoints with `tokenizer.json` load their fast tokenizer through the package-owned TokeNicer provider path, which can use native decode for eligible graphs. The Dream BPE loader still handles checkpoints without that file. [Dream tokenizer](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/dream/tokenization_dream.py).

Qualifying package-owned saved BPE graphs, including vendored Llama and ERNIE VL graphs, can use native ByteFallback decoding with vocabularies up to 262,144 entries. Above 32,768 entries, the provider waits for cumulative eligible decode traffic to reach twice the vocabulary size before building the native table. The XVERSE route accepts saved BPE graphs with Metaspace (`prepend_scheme="never"`) followed by ByteFallback, with vocabularies up to 131,072 entries. XVERSE uses the saved decoder when the installed TokeNicer build lacks that native profile. [Saved ByteFallback eligibility](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/owned_byte_fallback.py) · [XVERSE ByteFallback](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/owned-tokenizer-lifecycle.md#xverse-metaspace-and-bytefallback-decode)

Eligible package-owned saved BPE graphs with a `BPEDecoder` end-of-word suffix and XGLM Unigram graphs with the saved Metaspace decoder (`replacement="▁"`, `prepend_scheme="always"`) can use TokeNicer on little-endian CPython 3.13 or 3.14 with a compatible build. Explicit pipeline overrides and unsupported token spellings use the saved decoder. [Saved delimiter decoding](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/owned_delimiter_decode.py)

BlenderBot Small uses TokeNicer for word BPE when a compatible `PairBPE` engine is already loaded. Otherwise it uses its bundled encoder, avoiding a native build at first tokenization. Eligible long decode rows can still use TokeNicer. Kimi K3 batches literal spans in its chat formatter. [BlenderBot Small provider](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/legacy_bpe.py) · [Kimi K3 chat tokenizer](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/kimi_k3/tokenization_kimi.py)

The OmniASR LLM tokenizer can use TokeNicer's native decoder for eligible ID sequences when the saved graph uses Unigram with a `Fuse` decoder. The saved decoder handles requests outside those limits and remains available when the installed TokeNicer lacks the native path. [OmniASR tokenizer](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/omniasr/tokenization_omniasr.py)

The bundled BioGPT and original XLM tokenizers keep their language-specific normalization and can use TokeNicer for uncached word BPE and eligible decode lists of at least eight IDs. Marian and PLBART can use native SentencePiece decode for ordinary IDs, with their existing formatter handling retained special tokens and other ineligible pieces. [BioGPT and XLM providers](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/legacy_moses.py) · [Marian and PLBART providers](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/legacy_translation.py)

Kimi K3's chat formatting honors the tokenizer's `truncation_side` and the request's `truncation` strategy and `max_length` when returning token IDs. [Kimi K3 chat tokenizer](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/kimi_k3/tokenization_kimi.py)

The bundled Kimi K2.5, Kimi K3, and DeepSeek V3 Kimi-style tokenizers include added tokens in `get_vocab()` and preserve their literal text on decode. The native decoder uses the same eligibility checks for default decode calls and calls using `skip_special_tokens` or `clean_up_tokenization_spaces`. After skipping special IDs as requested, retained added IDs can use the native decoder when their spelling matches the base vocabulary at the same ID. Other decode options use the tokenizer's standard path. Dream's bundled ByteLevel tokenizer also decodes added literals verbatim, including spaces and non-ASCII characters. [Kimi-style decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/kimi_decode.py) · [Dream tokenizer](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/dream/tokenization_dream.py)

GPT-NeoX-Japanese can use native TokeNicer decode for eligible lists or tuples of IDs. Serialization preserves the tokenizer's saved state without the native decode table. [GPT-NeoX-Japanese provider](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/legacy_japanese.py)

BertGeneration can use native SentencePiece decode for ordinary piece IDs. Sequences with retained special tokens or other unsupported pieces use the bundled formatter. [BertGeneration tokenizer](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/legacy_bert.py)

Released Qwen4 checkpoints declaring `Qwen4Tokenizer` load the serialized tokenizer in `tokenizer-compat/`. Standard Qwen2 and Qwen3 checkpoints that use the bundled `Qwen2Tokenizer` can also use TokeNicer's native ByteLevel BPE decoder on little-endian CPython 3.12 through 3.14 with a compatible TokeNicer build. The fast path requires cleanup to be disabled and builds a decode table on the first eligible request of at least 128 IDs. Shorter requests can reuse that table. Explicit pipeline inputs use the standard loader. Accessing the mutable backend or adding tokens returns subsequent decoding to the standard backend. [Qwen4 tokenizer](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/qwen4/tokenization_qwen4.py) · [Qwen2 provider](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/qwen/tokenization_qwen2.py) · [Shared ByteLevel decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/owned_bytelevel.py)

The same Qwen2 decode route applies to eligible `qwen3_5_text` checkpoints that declare `Qwen2Tokenizer`. Raw calibration text has its own encoding path. [Calibration data ingestion](Quantization-Lifecycle#2-calibration-data-ingestion) · [Qwen3.5 text provider selection](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/auto/__init__.py)

When TokeNicer reaches automatic tokenizer selection, GPT-QModel checks the declared `tokenizer_class` first, then the model type mapping if the declaration is absent. It uses `NativeTokenizer` for classes in the bundled registry. When the registry specifies a generic backend and the checkpoint declares a different class, `NativeTokenizer` prefers the serialized graph in `tokenizer.json` if present. [Native class selection](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/auto/__init__.py#L644-L672) The package’s `AutoTokenizer.from_pretrained()` raises `ValueError` for an unregistered declared or mapped class, extra positional arguments, or a non-`None` value for `tokenizer_type` or `mistral_format`. Use a checkpoint with a bundled tokenizer class and pass initialization options by keyword. [Tokenizer dispatch](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/_framework.py)

GPT-QModel bundles [SentencePiece and tiktoken converters](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/runtime/tokenization_converters.py) and [Mistral Tekken and GGUF tokenizer conversion](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/runtime/tokenization_integrations.py). Tokenizers from Transformers retain their own [backend converters](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/_hf_assets.py).

When a processor loads its components, an explicit `model_type` takes precedence over `config.model_type`. You can pass `config`, `backend` and `model_type` together without triggering a duplicate keyword error. [Processor resolution](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/runtime/processor_mixin.py)

The [legacy tokenizer loader](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/legacy.py) recognizes class names with or without the `Fast` suffix. For example, `T5TokenizerFast` selects the bundled `T5Tokenizer` provider. A custom `AutoTokenizer` mapping in `auto_map` bypasses this loader.

When the checkpoint omits `tokenizer_class`, use its `model_type` to find the provider below. If `tokenizer.json` exists, only providers marked **Yes** accept it through this loader. Otherwise the loader checks for the listed file before calling the provider, which may need additional assets. **None** means the loader skips the file check.

| Checkpoint `model_type` | File checked without `tokenizer.json` | Accepts `tokenizer.json` |
| --- | --- | --- |
| `byt5`, `dia`, `esmc`, `esmfold2`, `perceiver`, `rag` | None | Yes |
| `barthez`, `camembert`, `gte`, `jina_embeddings_v3`, `layoutxlm`, `mbart50`, `mbart`, `metaclip_2`, `mluke`, `nllb-moe`, `nllb`, `seamless_m4t_v2`, `seamless_m4t`, `trocr`, `xlm-roberta`, `xmod` | `sentencepiece.bpe.model` | Yes |
| `rembert` | `sentencepiece.model` | Yes |
| `albert`, `big_bird`, `fnet`, `lasr_ctc`, `lasr_encoder`, `mt5`, `musicgen_melody`, `musicgen`, `pegasus`, `reformer`, `switch_transformers`, `t5`, `udop`, `videoprism`, `xlnet` | `spiece.model` | Yes |
| `deberta-v2` | `spm.model` | Yes |
| `xglm` | Requires `tokenizer.json` | Yes |
| `code_llama`, `tipsv2` | `tokenizer.model` | Yes |
| `blenderbot`, `deberta`, `herbert`, `layoutlmv3`, `led`, `luke`, `markuplm`, `nougat`, `openai-gpt`, `pp_formulanet` | `vocab.json` | Yes |
| `bert`, `dpr`, `electra`, `ernie`, `funnel`, `layoutlmv2`, `lxmert`, `mobilebert`, `mpnet`, `roformer`, `splinter` | `vocab.txt` | Yes |
| `roc_bert` | `word_pronunciation.json` | Yes |
| `canine` | None | No |
| `myt5` | `byte_maps.json` | No |
| `gpt_neox_japanese` | `emoji.json` | No |
| `biogpt`, `blenderbot-small`, `ctrl`, `xlm` | `merges.txt` | No |
| `prophetnet` | `prophetnet.tokenizer` | No |
| `bartpho`, `m2m_100`, `plbart` | `sentencepiece.bpe.model` | No |
| `marian` | `source.spm` | No |
| `bert-generation`, `cpm`, `gpt-sw3` | `spiece.model` | No |
| `speecht5` | `spm_char.model` | No |
| `clvp`, `data2vec-audio`, `flaubert`, `hubert`, `mgp-str`, `mvp`, `speech_to_text`, `unispeech-sat`, `unispeech`, `vits`, `wav2vec2-bert`, `wav2vec2-conformer`, `wav2vec2_phoneme`, `wav2vec2` | `vocab.json` | No |
| `bertweet`, `cpmant`, `esm`, `phobert`, `tapas` | `vocab.txt` | No |
| `bert-japanese` | `vocab.txt` or `spiece.model` | No |
| `fsmt` | `vocab-src.json` | No |

For SentencePiece-only Llama checkpoints declaring `LlamaTokenizer`, `load_hf_tokenizer()` defaults to the fast tokenizer backend, matching `AutoTokenizer` and preserving multi-word pieces. Pass `use_fast=False` to select the declared slow tokenizer. [Tokenizer selection](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/auto/__init__.py)

For an explicit `tokenizer_file`, qualified BART/RoBERTa and SmolLM2 ByteLevel graphs can use TokeNicer when the installed build supports native BPE and native pretokenization for the graph. Other graphs use the standard serialized tokenizer loader. Kimi's `encode(..., allow_special_tokens=False)` preserves literal marker text even when Transformers options such as padding, truncation, or `text_pair` are supplied. [Serialized graph routing](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/local_asset.py) · [Kimi encode options](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/owned-tokenizer-lifecycle.md#kimi-encode-options)

```python
def load_hf_tokenizer(
        tokenizer_or_path,
        *,
        model_config: Any = None,
        trust_remote_code: bool = False,
        return_tokenicer: bool = False,
        **kwargs,
):
    ...

def load_tokenizer(tokenizer_or_path, *, model_config: Any = None, **kwargs):
    ...
```

`load_hf_tokenizer` selects a package-owned tokenizer for ported models and normalizes it with the bundled `gptqmodel_torch.tokenization.Tokenicer`. It returns the underlying tokenizer by default or the Tokenicer wrapper with `return_tokenicer=True`. The deprecated `load_tokenizer` delegates to `Tokenicer.load`, returns the wrapper and emits `DeprecationWarning`.

The bundled serialized loader reads `tokenizer_config.json` directly from the selected local checkpoint or Hub repository. If it lists `fast_tokenizer_files`, the loader selects a compatible `tokenizer.<version>.json` using the Transformers 5.26.0 compatibility target. It defaults to `tokenizer.json` when no listed version qualifies. The same asset resolver honors the requested Hub revision and subfolder. [Tokenizer file selection](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/serialized.py) · [Asset resolver](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/util.py)

Bundled tokenizers for InternLM, Baichuan, ChatGLM2, and ChatGLM3 use Tokenicer's SentencePiece engine. The original Qwen, Moonlight, and Kimi ports use Tokenicer's tiktoken engine. The bundled SigLIP tokenizer reads `spiece.model` directly. The `moses` and `roformer` extras supply legacy text processing. [Tokenizer lifecycle](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/owned-tokenizer-lifecycle.md)

The Kimi rank-file providers pass ordinary in-vocabulary ID sequences directly to Tokenicer's decoder. Sequences that need added-token handling use the provider's existing decode path. The Salesforce CTRL provider uses native TokeNicer for ordinary encoding and decoding when the installed version supports CTRL. Raw BPE pieces from `tokenize()`, custom token rules, and live vocabulary edits use the bundled provider. [Kimi decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/kimi_decode.py) · [CTRL tokenizer lifecycle](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/owned-tokenizer-lifecycle.md#salesforce-ctrl)

For native Llama tokenizers from qualified historical converters, `Tokenicer.load(..., normalize_sentencepiece=True)` can rebuild the BPE merge list from the SentencePiece scores when the checkpoint has no serialized tokenizer and the vocabularies match. The option defaults to `False`. GPT-QModel computes the merge ranking itself. [Tokenizer options](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/tokenicer.py#L162-L189) · [SentencePiece normalization](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/sentencepiece.py#L37)

For ERNIE 4.5 VL, the bundled tokenizer reads missing model config metadata from the selected local directory or Hub snapshot using GPT-QModel's checkpoint reader. It constructs the tokenizer with the bundled `TokenizersBackend`. [ERNIE-VL tokenizer](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel_torch/tokenization/ernie_vl.py#L52-L74)

The shared calibration renderer can compile eligible plain-text prompts with Tokenicer and delegates requests such as assistant-token masks or multimodal inputs to the tokenizer or processor. Loading a checkpoint screens its chat templates before rendering. [Conversation calibration](Quantization-Lifecycle#calibrationconfig-data-and-policy) · [Checkpoint artifact checks](Loading-and-Inference#checkpoint-artifact-checks)

Importing GPT-QModel or loading a bundled tokenizer preserves caller-supplied Hugging Face cache variables and leaves unset variables unset. [Cache environment test](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_import_does_not_redirect_hf_cache_6359.py)

Yi (`yi`) and StableLM Epoch (`stablelm_epoch`) have checkpoint-specific tokenizer code. The tokenizer helper warns when it sees these model types. Executing that tokenizer code requires both tokenizer trust and the safety bypass described below. The model still uses its package-owned implementation.

Released Dream-v0 checkpoints use GPT-QModel's bundled byte-level BPE tokenizer with `vocab.json` and `merges.txt`. Eligible vocab and merges use native TokeNicer BPE. The tokenizer keeps its pre-tokenization, padding, and added-token handling, and can fall back to Python BPE when the native engine cannot represent the assets or the legacy tables have been exposed for mutation. Converted checkpoints that supply `tokenizer.json` use the serialized fast tokenizer. Both paths load with the default `trust_remote_code=False`. [Dream tokenizer](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/dream/tokenization_dream.py)

Moonlight checkpoints that declare `TikTokenTokenizer` and ship `tiktoken.model` use the bundled tokenizer with each checkpoint's own added-token IDs. The package tokenizer registry also resolves the legacy `PreTrainedTokenizer` class name to the serialized tokenizer backend. [Moonlight tokenizer](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/deepseek_v3/tokenization_deepseek_v3.py) · [Package tokenizer registry](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/auto/__init__.py)

#### Model ports and checkpoint Python

<a id="transformers-523-ports-and-checkpoint-python"></a>

<a id="transformers-5x-and-legacy-remote-code-bridges"></a>

The optional parity tests use `transformers[chat-template]>=5.26.0` from `requirements/test.txt`. GPT-QModel maintains the modeling implementations for all 142 families under `gptqmodel/models/ports/native/`. Ported modeling classes retain their existing module paths and class names for checkpoint resolution and downstream imports. Some config, processor, and tokenizer files are generated from Transformers 5.26.0. Supporting another Transformers minor release requires updating the ports, refreshing generated files and fixtures, and running parity tests. [Port policy](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/transformers5-model-ports.md#independent-modeling-in-the-native-package)

Every `MODEL_MAP` definition loads through a `LocalModelLoader` (`gptqmodel/models/local.py`) whose config and modeling code live in `gptqmodel/models/ports/<port>/`, including models Transformers implements natively. Ports import Transformers framework infrastructure only, never `transformers.models.*`, and carry no backward-compatibility code (no `cache_position`, tuple or legacy caches, `rope_scaling` reads or version checks). Released configs with old field names are converted once at config-parse time.

`load_model_config(model_id_or_path, *, trust_remote_code=False, **kwargs)` reads standard local and Hub `config.json` metadata directly before choosing a config class. It reuses the selected revision, subfolder and authentication options for loading. When a package-owned port matches, its typed config class constructs the config from the selected dictionary. For a checkpoint without a matching port, the loader checks for a permitted `auto_map.AutoConfig` entry. If neither route applies, config loading fails even with Transformers installed. The selected GGUF artifact also feeds trust preflight and config construction. [Checkpoint config selection](Loading-and-Inference#nested-checkpoints-and-source-trust) · [GGUF architecture metadata](GGUF#load-a-gguf-file)

Dictionary overrides for declared child configs, such as `text_config`, merge with the saved child metadata before the constructor derives defaults. A schedule explicitly saved in the child config remains in effect. If a geometry override makes that schedule incompatible, supply a matching schedule in the same override. [Typed config construction](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/configuration.py)

Inherited image-token generation constructors normalize a supplied framework config before building the port's decoder and output head. A config instance of the port's native type is used directly. [Image-generation constructor adapter](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/transformers5-model-ports.md#inherited-image-generation-constructors)

| Checkpoint | Implementation used |
| --- | --- |
| Eligible Gemma 4, Qwen2, or Qwen3.5 backbone with legacy JEV decision metadata | GPT-QModel checks the selected revision and subfolder for the decision sidecar before resolving the backbone's definition. See [local task entry points](#local-task-entry-points). |
| Model type with a GPT-QModel definition | The definition's package-owned `LocalModelLoader`. Checkpoint `auto_map`, `trust_remote_code` and the safety bypass cannot replace it, and `resolve_trust_remote_code` returns `False`. |
| No matching port, checkpoint declares `auto_map.AutoConfig` | For a trusted checkpoint, the config helper can load the declared class when the trust resolver permits checkpoint Python. This requires both `trust_remote_code=True` and `GPTQ_BYPASS_SAFETY_CHECKS=1`. By default the helper raises `ValueError`. Loading a config alone does not supply a model implementation. |
| No matching port or checkpoint config class | `load_model_config()` raises an unsupported-port error that callers can catch as `ImportError` or `ValueError`. |

The removed Transformers 5.20–5.22 shims (legacy RoPE/cache adapters, `Cache.get_max_length` restoration, remote generation-hook adapters and post-load rotary-buffer repairs for remote code) no longer exist. Models that needed them are served by their package-owned port instead. See [implementation selection](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/trust-remote-code-isolation.md).

#### Local task entry points

Load supported decoder models for quantization with `GPTQModel.load()`. For Beam, that path selects the causal LM. For task-specific checkpoints such as Beam token classification, call `from_pretrained()` on the corresponding package-owned class. [Decoder checkpoint requirements](Supported-Models#choosing-a-decoder-checkpoint)

| Checkpoint task | Class |
| --- | --- |
| Continuous robot actions | `gptqmodel.models.ports.pi05.PI05ForConditionalGeneration` |
| Waveform encoding and reconstruction | `gptqmodel.models.ports.wavtokenizer.WavTokenizerModel` |
| Beam token classification | `gptqmodel.models.ports.beam.BeamForTokenClassification` |
| CTC transcription | `gptqmodel.models.ports.omniasr.OmniASRForCTC` |
| Standalone speech encoder | `gptqmodel.models.ports.omniasr.OmniASRAudioModel` |

Beam loads separate `gate_proj`, `up_proj`, and `down_proj` weights in expert index order. `save_pretrained()` restores those projection names. [Beam expert conversion](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/beam/modeling.py)

`WavTokenizerModel.from_pretrained()` accepts the released `norm1` and `norm2` keys in `backbone.pos_net` blocks 0, 1, 3, and 4, along with `backbone.final_layer_norm`. [WavTokenizer weight mapping](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/wavtokenizer/modeling_wavtokenizer.py)
| JEV decision scores | `gptqmodel.models.ports.jev.JevForDecision` |

For K2-Horizon task checkpoints, import `K2HorizonForSequenceClassification`, `K2HorizonForTokenClassification`, or `K2HorizonForQuestionAnswering` from `gptqmodel.models.ports.k2_horizon.modeling_k2_horizon` and call the selected class's `from_pretrained()`. These heads construct the bundled `K2HorizonModel`. `GPTQModel.load()` selects the K2-Horizon causal LM. [K2-Horizon task heads](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/k2_horizon/modeling_k2_horizon.py) · [K2-Horizon loader definition](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/definitions/k2_horizon.py)

`PI05Processor.from_pretrained()` can read the released LeRobot `policy_preprocessor.json` recipe. The local checkpoint selector recognizes LeRobot's `"type": "pi05"` when `model_type` is absent. [PI0.5 port](https://github.com/ModelCloud/GPTQModel/tree/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/pi05)

For legacy JEV checkpoints, a `judge_config.json` with `slots`, or a `decision_config.json` with `codes` and `attention_mode`, identifies the decision head. When that metadata is present on a supported backbone, `GPTQModel.load()` selects `JevQModel`. The port uses decision tensors in the main checkpoint first. For missing judge parameters it reads `proj.weight` and `proj.bias` from `head.safetensors`. For a missing readout projection it loads `weight` from `readout.safetensors` as `proj.weight`. A combined checkpoint can also use the legacy `weight` key. [JEV loader](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/jev/__init__.py) · [JEV calibration inputs](Supported-Models#jevqmodel)

See the [release-by-release inventory](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/transformers5-model-ports.md#models-introduced-in-transformers-523-through-5251) for the families introduced upstream in Transformers 5.23 through 5.25.1.

Parakeet RNN-T (`parakeet_rnnt`) and TDT (`parakeet_tdt`) configs both accept `durations`. RNN-T defaults to an empty schedule. TDT defaults to `[0, 1, 2, 3, 4]`. The joint network's output width is `vocab_size + len(durations)`, so keep the schedule consistent with the checkpoint's output weights. [Parakeet config](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/parakeet/configuration_parakeet.py)

##### Native token-classification settings

For the model types below, load the task checkpoint with its package-owned `*ForTokenClassification` class. For example, import `LlamaForTokenClassification` from `gptqmodel.models.ports.native.llama.modeling_llama` and call its `from_pretrained()` method. [Llama token-classification head](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/llama/modeling_llama.py)

The native config resolves `classifier_dropout` before the head is built. An explicit value is used as-is, including `0.0`. When it is omitted or `null`, the config uses the effective `hidden_dropout` value if available and falls back to `0.1` otherwise. The resolved value survives saving and reloading the config. [Config implementation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/classification_config.py) · [Config round-trip tests](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_native_classification_config.py)

| Model types | Classifier bias |
| --- | --- |
| `apertus`, `axk2`, `exaone4`, `gemma`, `gemma2`, `glm`, `glm4`, `gpt_oss`, `helium`, `llama`, `ministral3`, `mistral`, `mixtral`, `seed_oss`, `smollm3`, `stablelm` | `token_classification_bias` defaults to `true`. Set it to `false` for a head without bias. |
| `bloom`, `falcon`, `mpt`, `phi`, `phi3`, `qwen2`, `qwen2_moe`, `qwen3`, `qwen3_moe`, `starcoder2` | The head always uses a bias. |

For GPT-2 (`gpt2`), GPT BigCode (`gpt_bigcode`), Qwen3-Next (`qwen3_next`), and Qwen3.5 text (`qwen3_5_text`), the native config preserves the historical classifier behavior. Missing, `null`, and `0.0` values for `classifier_dropout` resolve to `0.1`. Other explicit values are preserved. All four heads use a bias. [Config implementation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/classification_config.py) · [Checkpoint and override tests](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/tests/test_native_default_classifier_dropout.py)

##### Native checkpoint geometry

Where the native config uses inferred head width, it reads an explicit `head_dim` or derives it as `hidden_size // num_attention_heads` when omitted or `null`, after applying load-time overrides. This covers ports such as Apertus, EXAONE 4, StableLM, Qwen2, Qwen3 MoE, GLM-4 MoE, Phi-3, Phi-4 multimodal, and the Granite decoder family. [Head width resolution](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/decoder_geometry.py)

Qwen3.5 and Qwen3.5 MoE use pooled vision features and can load a vision config that omits `deepstack_visual_indexes`. The shared vision implementation reads the field when DeepStack is enabled, as in Qwen3-VL and Qwen3-VL MoE. [Shared vision model](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/qwen3_vl/modeling_qwen3_vl.py) · [Qwen3.5 vision model](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/qwen3_5/modeling_qwen3_5.py) · [Qwen3.5 MoE vision model](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/qwen3_5_moe/modeling_qwen3_5_moe.py)

When the shared native multimodal text decoder builds attention masks, it creates a sliding-window mask if any of its constructed layers uses `sliding_attention`. Each layer receives the mask for its own attention type. This applies to routes that use the shared decoder, including Qwen2-VL and Qwen2.5-VL. [Multimodal text decoder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/_qwen2_multimodal.py)

DeepSeek V2, V3, V3.2 and GLM MoE DSA resolve a missing or empty `mlp_layer_types` from `first_k_dense_replace`. Layers before that index are dense and the remaining layers are sparse. [MLP schedule](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/mlp_schedule.py)

LFM2, LFM2-MoE, and LFM3 use `num_attention_heads` for every layer when `num_attention_heads_per_layer` is omitted or `null`. With `block_auto_adjust_ff_dim` enabled, the config scales the intermediate width by two thirds, truncates it, applies `block_ffn_dim_multiplier` and truncates again, then rounds up to a multiple of `block_multiple_of`. [Liquid config](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/liquid_config.py)

Nemotron-H Omni uses its Parakeet audio config's `projection_hidden_size` for the audio projector. The default is `4096`. Qwen2.5-Omni selects the spatial audio convolution when the encoder config has `conv_chunksize`. Qwen3-Omni uses spatial convolution. [Nemotron-H Omni model](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/nemotron_h_omni/modeling_nemotron_h_omni.py) · [Parakeet config](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/parakeet/configuration_parakeet.py) · [Qwen Omni audio model](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/_qwen_omni_audio.py)

Gemma 4 and Gemma 4 Unified text configs declare `output_router_logits` with a default of `false`. In Gemma 4 Unified, requesting attentions, hidden states, or router logits disables the optimization that keeps only the final token's hidden state with `logits_to_keep=1`. DiffusionGemma uses each layer's configured `intermediate_size` for the feed-forward projections. [Gemma 4 text config](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/gemma4/configuration_gemma4.py) · [Unified text model](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/gemma4_unified/modeling_gemma4_unified.py) · [DiffusionGemma layers](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/models/ports/native/diffusion_gemma/modeling_diffusion_gemma.py)

#### Meta shells and generation configuration

`build_shell_model(loader, config, trust_remote_code=False, **model_init_kwargs)` creates meta parameters and buffers under GPT-QModel’s `init_empty_weights(include_buffers=True)`. The helper removes `_fast_init` before calling `from_config`. Package-owned loaders use `trust_remote_code=False`. Meta tensors preserve the architecture for later checkpoint materialization. [Shell builder](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/hf.py)

`suspend_hf_weight_init()` temporarily disables selected Torch initializers and HF initialization, restoring global state in `finally`. It is an internal loading context, not a context to leave active during unrelated model creation.

Generic generation-config sanitation preserves the checkpoint's declared `do_sample`: an absent value stays unset, and explicit `True` or consistent `False` values survive loading and saving. The compatibility exception is an explicit `False` combined with contradictory sampling fields; load-time sanitation and the post-save file sanitizer repair that combination to `True`. See [generation defaults](Loading-and-Inference#checkpoint-generation-defaults) for the checked fields. Specialized `GenerationConfig` subclasses are preserved by `autofix_hf_model_config`; rebuilding those as generic configs would lose model-specific fields.

When re-saving a loaded quantized checkpoint through a save-time shell, the writer deep-copies the live model's `generation_config` onto that shell before serializing `generation_config.json`. Sampling settings and generation-only EOS lists therefore survive instead of reverting to `config.json` defaults, while the live object is preserved. Ordinary saves and EXL3 use the live model directly. See the [generation-config round-trip contract](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/generation-config-round-trip.md).

### GGUF artifacts hosted on the Hub

Pass the GGUF artifact as `model_id_or_path`. GPT-QModel resolves the file before selecting a packed or dense loader.

```python
from gptqmodel import GPTQModel

# An explicit local artifact disambiguates a directory with several GGUF files.
model = GPTQModel.load("/models/example/model-q4_0.gguf")

# Also accepted: a directory or Hub repo with one unambiguous GGUF artifact.
model = GPTQModel.load("organization/single-gguf-model")
```

```python
def normalize_model_id_or_path_for_hf_gguf(
    model_id_or_path: Optional[str],
    kwargs: dict[str, Any],
    *,
    api_name: str,
) -> Optional[str]:
    ...

def get_hf_gguf_load_kwargs(kwargs: dict[str, Any]) -> dict[str, str]:
    ...
```

| Input or condition | Behavior |
| --- | --- |
| Local `.gguf` file | Normalizes to its absolute parent directory plus internal GGUF filename. |
| Local directory | Recursively inventories files; infers GGUF only if exactly one exists and no dense model files exist. |
| Hub repo ID | Uses `list_repo_files(repo_id=...)` and the same uniqueness rule. Discovery errors fall back to the original input. |
| Dense model files | Any `.safetensors`, `.bin`, `.pt`, `.pth`, or `.ckpt` prevents automatic single-GGUF inference, even alongside one GGUF file. |
| Multiple GGUF files | No automatic selection; use a local explicit file rather than expecting a quantization variant to be chosen. |
| Public `gguf_file=` | A non-`None` value raises `TypeError` in GPT-QModel's normalizer. Put the artifact in `model_id_or_path` instead. |
| Internal handoff | `_gptqmodel_hf_gguf_file` is translated to `gguf_file` at the internal loading boundary. Do not use this private key in application code. |

Artifact discovery is `lru_cache`-cached. A repository's contents changing within one process is not guaranteed to trigger rediscovery.

GPT-QModel uses its bundled dense loader for the [supported GGUF architectures](GGUF#load-a-gguf-file). The config reader also recognizes `gemma4`, `t5`, `umt5` and `t5encoder`, but the dense quantizer raises `NotImplementedError` for these architectures. An unknown or missing `general.architecture` stops config discovery with `ValueError`. See [GGUF import paths](GGUF#packed-native-import-versus-dense-hf-import) for memory requirements and packed checkpoint eligibility.

| Shared load-policy field (`RuntimeConfig` / `KernelConfig`) | Default and effect |
| --- | --- |
| `gguf_native_quantized_loader` | `True`; permit native packed-checkpoint detection before dense import. |
| `gguf_dequant_device` | `None`; keep the NumPy reference path for GPT-QModel's internal GGUF conversion by default. Accepts Torch `cpu` / `cuda[:INDEX]` execution targets, including Torch's ROCm spelling. Invalid targets are rejected; unavailable accelerators raise when resolved. |
| `gguf_dequant_chunk_bytes` | `268435456`; positive integer byte budget for a sign-only NumPy-facing conversion chunk, with at least one row. |

Pass these through `runtime=RuntimeConfig(...)` or legacy `kernel=KernelConfig(...)`/a field mapping. Typed GGUF backend configurations tune execution and do not expose the load-policy fields. The four former `GPTQMODEL_INTERNAL_GGUF_*` switches are retired: they warn once per present name and have no effect. These controls concern checkpoint loading, not native MLX GGUF packing or inference-kernel selection. See [GGUF load-policy examples](GGUF#runtime-controls-and-edge-cases), the [source contract](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/gguf-load-policy.md), and [MLX (Apple Silicon)](MLX-Apple-Silicon).

### Hub download and ModelScope integration

#### Hub facade

`gptqmodel/utils/hub.py` exposes aliases rather than maintaining a separate cache or authentication implementation:

| Name | Provider |
| --- | --- |
| `cached_file`, `has_file` | `transformers.utils.hub` |
| `create_repo`, `hf_hub_download`, `list_repo_tree`, `snapshot_download` | `huggingface_hub` |
| `disable_progress_bar` | Transformers logging |
| `list_repo_files(*args, **kwargs)`, `model_info(*args, **kwargs)`, `repo_info(*args, **kwargs)` | The existing bound Hub API client obtained from `list_repo_tree.__self__` |

Use the Hub library's supported credentials, access controls, revisions, and cache options at its API boundary. The facade does not add an `upload_folder` wrapper or a GPT-QModel-specific authentication flow.

#### ModelScope

ModelScope is opt-in through `GPTQMODEL_USE_MODELSCOPE`; default is disabled. The shared environment parser accepts `1`, `true`, `yes`, `on`, or `y`, case-insensitively and with surrounding whitespace removed.

```bash
pip install modelscope
GPTQMODEL_USE_MODELSCOPE=1 python quantize.py
```

`ensure_modelscope_available()` returns `False` when not requested, returns `True` after a successful import when requested, and raises an actionable `ModuleNotFoundError` otherwise. `models/loader.py` chooses ModelScope's `snapshot_download` when enabled. Package initialization also calls `modelscope.utils.hf_util.patcher.patch_hub()`. Set the environment before importing GPT-QModel: this changes process-wide Hub integration, not just one model-call parameter. Failure while importing or patching ModelScope is surfaced as an installation error, so check the underlying exception if the package is already present.

### Stable `hf_` kernel packing API

External integrators should use the `hf_` entry points documented in `docs/hf_packing_api.md` and tested in `tests/test_hf_packing_api.py`, not internal `pack_module` or `select_quant_linear` contracts.

#### Selection and feasibility

```python
def hf_check_packing_feasibility(
    bits: int,
    group_size: int = -1,
    desc_act: bool = False,
    sym: bool = True,
    *,
    format: Union[str, FORMAT] = FORMAT.GPTQ,
    quant_method: Union[str, METHOD] = METHOD.GPTQ,
    backend: Optional[Union[str, BACKEND]] = BACKEND.AUTO,
    device=None,
    dtype: Optional[torch.dtype] = None,
    pack_dtype: Optional[torch.dtype] = None,
    dynamic: Optional[Dict[str, Dict[str, Any]]] = None,
    in_features: Optional[int] = None,
    out_features: Optional[int] = None,
    allow_marlin: bool = True,
    is_sharded: bool = False,
    repack: bool = False,
) -> bool:
    ...

def hf_check_best_packing_format(
    bits: int,
    group_size: int = -1,
    desc_act: bool = False,
    sym: bool = True,
    *,
    quant_method: Union[str, METHOD] = METHOD.GPTQ,
    device=None,
    dtype: Optional[torch.dtype] = None,
    pack_dtype: Optional[torch.dtype] = None,
    dynamic: Optional[Dict[str, Dict[str, Any]]] = None,
    in_features: Optional[int] = None,
    out_features: Optional[int] = None,
    formats: Optional[Sequence[Union[str, FORMAT]]] = None,
    allow_marlin: bool = True,
) -> FORMAT:
    ...
```

Feasibility returns `False` for unsupported contracts, but argument normalization happens before that probe: unknown format/method/backend names raise `ValueError`, and a backend argument with an unsupported type raises `TypeError`. Supply shape arguments to check actual layer divisibility. Use `repack=True` for kernels that accept an already-packed checkpoint and convert in `post_init()` rather than implementing raw-weight packing; Marlin and ExllamaV2 are examples. Best-format selection ranks available kernels by declared priority and deterministically breaks format-name ties; it is not a runtime microbenchmark of your model.

The packing probes and `hf_select_quant_linear_v2()` recognize the same legacy format and method strings as `QuantizeConfig`. For example, `"paroquant"` normalizes to `"paro"` when supplied as a format or method. The legacy method strings `"marlin"` and `"bitblas"` normalize to `"gptq"`. The separate `format` argument still selects the requested checkpoint layout. [Format and method normalization](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/quantization/config.py)

The Transformers-facing selector also has an explicit stable signature:

```python
def hf_select_quant_linear_v2(
        bits: int,
        group_size: int,
        desc_act: bool,
        sym: bool,
        format: Union[str, FORMAT],
        quant_method: Union[str, METHOD],
        zero_point: Optional[bool] = None,
        dtype: Optional[Union[str, torch.dtype]] = None,
        meta: Optional[Dict[str, any]] = None,
        pack: Optional[bool] = True,
        device_map: Optional[Union[str, dict]] = None,
        backend: Optional[Union[str, BACKEND]] = None,
        in_features: Optional[int] = None,
        out_features: Optional[int] = None,
) -> Type[BaseQuantLinear]:
    ...
```

It normalizes backend aliases and method/format strings, accepts dtype strings with or without `torch.`, and uses `meta["pack_dtype"]` when supplied. Packing storage otherwise defaults to int32, except AWQ `GEMV_FAST` defaults to int16. A format that normalizes to `FORMAT.LLM_AWQ` (for example, `"llm-awq"` or `"LLM-AWQ"`) forces `torch.int16` even if `meta["pack_dtype"]` requests a different dtype. With no `device_map`, selection starts from CPU. AWQ version names must already be mapped to GPT-QModel's `format`/`quant_method` concepts by the caller.

The selector's optional `zero_point` argument still overrides `sym` as `not bool(zero_point)`. To use the canonical `sym` from a GPT-QModel AWQ export, pass it as `sym` and leave the selector's `zero_point` argument unset. The [AWQ checkpoint field](AWQ#saved-formats-and-packing) advertises stored zero points.

Both selectors accept `in_features` and `out_features` for per-layer validation. With a supplied width, AUTO can skip a kernel whose grouping rules reject that layer. GPTQ Marlin can accept `sym=False, desc_act=True` when the dimensions establish that `group_size == in_features`, which makes activation order a no-op.

When `in_features` is omitted for grouped GPTQ and AUTO selects a kernel that requires complete groups without padding, the selectors defer the choice to layer construction. A layer that meets the kernel's group and width requirements keeps the AUTO kernel. A layer with a partial group or an unsupported width can fall back to `GPTQ_TORCH` if its packed dimensions are valid. For example, Torch can pad the partial input group in SmolLM2's 576-wide layers with `group_size=128`. Per-channel GPTQ (`group_size=-1`) keeps normal AUTO selection. An explicit backend keeps its own layer validation rules. The separate `hf_check_packing_feasibility()` probe needs a width to verify layer divisibility. [Selector implementation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/importer.py)

For 3-bit GPTQ and planar 5-, 6-, and 7-bit GPTQ, both `in_features` and `out_features` must be multiples of 32. AUTO checks each known dimension before selecting either kernel. If the padding fallback also fails this check, selection raises `NotImplementedError` naming the misaligned dimension and its value. [Packed dimension checks](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/nn_modules/qlinear/__init__.py)

With `pack=True` and a valid inference-only backend such as Marlin or ExLlamaV2, the bridge validates the requested backend for inference and uses the method's default packer. The saved Transformers or Optimum config keeps the requested inference backend. Portable GPTQ classes that accept Optimum's positional constructor use `bits, group_size, desc_act, sym, in_features, out_features` for the first six arguments. [Packing selection](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/importer.py) · [Torch GPTQ constructor](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/nn_modules/qlinear/torch.py)

For CPU AUTO inference (`pack=False`), both selectors can use the current Torch default dtype when it is FP16 or BF16. This is the model dtype while Transformers is constructing the model, so an FP16 load can skip a BF16-only candidate. Explicit `dtype` on the v2 selector takes precedence. Explicit backends, packing calls, and non-CPU targets skip this inference step. See the [selector implementation](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/importer.py).

For a symmetric GPTQ v2 model, Optimum's `hf_convert_gptq_v2_to_v1_format` export writes v1 zero points through the state-dict hook and updates the format fields present on the Hugging Face quantization config. The live kernel keeps its runtime `qzeros`, so it can still decode the model after export. See the [Optimum export helper](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/model.py).

For symmetric GPTQ checkpoints flagged by legacy producer metadata, a layer whose output width is divisible by 32 loads its checkpoint `qzeros` normally before kernel post-initialization. For these aligned layers, the legacy and current packed widths agree, which permits mixed GPU/CPU/disk placement without leaving `qzeros` on meta. A layer with a truncated legacy width defers its constant zero points until bridge post-init, which regenerates them on a resident layer. This includes 3-bit layers with int32 packing, whose zero points span three words per group of 32 output channels. If repair fails on a meta or offloaded layer, reload through `GPTQModel.load(..., placement=...)` with the affected layer resident. Truncated asymmetric zero points require re-quantization. [Layer construction](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/nn_modules/qlinear/__init__.py) · [Legacy detection](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/importer.py) · [Loader and post-init](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/model.py)

Bridge post-init normalizes a consistently incorrect packed zero-point pattern to the symmetric midpoint for continuous 2-, 4-, and 8-bit GPTQ layers with a resolved layout. The check ignores unused padding lanes in the final packed word of each row, so a partial word can still be checked and repaired. It leaves kernel-private layouts and tables with inconsistent packed patterns unchanged. During v1-to-v2 conversion, if a symmetric buffer already contains the uniform v2 midpoint, the converter keeps the bytes, records the v2 layout, and reports the mislabeled checkpoint. For a confirmed mislabel, correct `checkpoint_format` to `gptq_v2` in the source `quantize_config.json`. [Zero-point handling](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/model.py)

The bridge also handles [pre-7.0 GPT-QModel INT3 v1 zero-point encoding](Packing-Formats-and-Compatibility#producer-filters-and-loaded-checkpoint-safety). When a kernel needs v2 words, the converter repairs the legacy INT3 words using the checkpoint's producer metadata before applying the ordinary v1-to-v2 conversion. It updates the model's GPT-QModel producer tag so a subsequent `save_pretrained()` and reload do not apply the correction twice. [Bridge conversion](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/gptqmodel/utils/model.py)

Bridge post-init checks the resolved layer placement. It can reselect a resident CPU Marlin layer to a Torch kernel and rebuild its deferred symmetric `qzeros`. A CPU-offloaded Marlin layer can stay on Marlin if its writable in-memory snapshot can be repacked. Disk-backed layers can switch to an offload-compatible Triton or Torch kernel based on the execution device. [Post-dispatch reselection](https://github.com/ModelCloud/GPTQModel/blob/814e5240f2aa9b5c9015c2681931af5a9670d38d/docs/hf-interop.md#post-dispatch-reselection-for-cpudisk-offload)

#### Pack, initialize, and repack

```python
def hf_pack_layer(
    module: BaseQuantLinear,
    linear: nn.Module,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor] = None,
    g_idx: Optional[torch.Tensor] = None,
    *,
    pack_impl: Optional[str] = None,
    device=None,
    block_in: int = 8192,
    workers: int = 1,
    scales_extra: Optional[torch.Tensor] = None,
    post_init: bool = False,
    post_init_kwargs: Optional[Dict[str, Any]] = None,
    checkpoint_format: Optional[Union[str, FORMAT]] = None,
) -> BaseQuantLinear:
    ...

def hf_post_init(module: nn.Module, **post_init_kwargs) -> nn.Module:
    ...

def hf_repack_layer(
    module: BaseQuantLinear,
    backend: Optional[Union[str, BACKEND]] = None,
    *,
    device=None,
    dtype: Optional[torch.dtype] = None,
    post_init: bool = True,
    post_init_kwargs: Optional[Dict[str, Any]] = None,
) -> BaseQuantLinear:
    ...
```

| Contract | Details |
| --- | --- |
| Quantizer scale/zero layout | `[out_features, num_groups]`, not the transposed runtime-kernel layout |
| Missing zero points | Symmetric modules synthesize `2 ** (bits - 1)`; asymmetric modules require explicit `zeros` |
| Activation ordering | `g_idx` has length `in_features` |
| Packing implementation | `None` resolves to original packing; explicit values include `original`, `auto`, `block`/`cpu`, and `gpu`. Unavailable accelerated/block paths fall back to original packing; a selected GPU/block packer raising `ValueError` or `NotImplementedError` also falls back. Other exceptions are not caught by this fallback. Unknown implementation names warn and select original packing. |
| [AWQ](AWQ#saved-formats-and-packing) | `auto` and `gpu` can stage the layer and affine tables on CUDA/HIP. Other selections call `pack()` directly. |
| QQQ | Always uses `pack()` and consumes `scales_extra`. |
| Storage device | Packed buffers are registered on CPU even when GPU accelerates the packing math; move to the runtime device afterward |
| Return | Packing modifies and returns the same module; `module.hf_pack(...)` delegates to this function |
| GPTQ zero-point versions | Raw packers always write logical (v2) zero points; the module's format flag is reset to 2 before deciding whether a conversion applies. A `checkpoint_format="gptq"` (v1) request converts to the zp-1 convention only for kernels declaring `REQUIRES_FORMAT_V2` — other kernels keep the raw packer words for both checkpoint flavors, matching `pack_module`. When `post_init` runs, such a v1-requested module is converted back to v2 so the live module stays usable; the saved tensors still carry the requested v1 flavor |
| Post-initialization | `hf_post_init` handles a single layer or quantized children of an `nn.Module`; it is not a replacement for all model-level scratch/activation-order initialization |
| Repacking | Uses native `repack_from_gptq`/`repack_from_awq` hooks where present, otherwise copies compatible checkpoint tensors and calls target `post_init()` |
| Same target | Returns source unchanged when the requested backend is already in use |
| Private runtime ABI | Marlin/Machete/Swordfish/BitBLAS-style ABI-transforming sources are rejected for copy repacking; repack from a checkpoint-layout kernel instead |
| Errors | Invalid source type raises `TypeError`; unsupported layout conversion raises `NotImplementedError`; unresolved target/backend raises `ValueError` |

Example with an existing dense `linear`, quantizer-native `scales`, and optional `g_idx`:

```python
from gptqmodel.utils.importer import hf_select_quant_linear_v2
from gptqmodel.utils.packing import hf_pack_layer

kernel_cls = hf_select_quant_linear_v2(
    bits=4, group_size=128, desc_act=False, sym=True,
    format="gptq_v2", quant_method="gptq", backend="auto", device_map="cpu",
)
module = kernel_cls(
    bits=4, group_size=128, desc_act=False, sym=True,
    in_features=linear.in_features, out_features=linear.out_features,
    bias=linear.bias is not None,
)
hf_pack_layer(
    module, linear, scales, zeros=None, g_idx=g_idx,
    pack_impl="original", checkpoint_format="gptq_v2",
)
```

For ExllamaV2 repacking, defer initialization until scratch is available:

```python
from gptqmodel.utils.exllamav2 import ScratchSpace
from gptqmodel.utils.packing import hf_post_init, hf_repack_layer

target = hf_repack_layer(source, backend="gptq_exllama_v2", device="cuda:1", post_init=False)
hf_post_init(target, scratch_space=ScratchSpace(target.temp_dq_size(), dev="cuda:1"))
```

### Local Hugging Face kernel ports

`gptqmodel/hf_kernels/` still ships local Torch implementations of the causal-conv1d and Mamba interfaces. GPT-QModel no longer wraps Transformers' `lazy_load_kernel` or installs a `sys.modules["causal_conv1d"]` alias, so Transformers resolves Hub kernels exactly as it ships.

These are local Torch implementations. The `ops/triton/` directory name in the Mamba port does **not** mean these files contain Triton JIT kernels.

| Package/API | Behavior and limitations |
| --- | --- |
| `causal_conv1d` (`__version__="0.0.local"`) | Exports `causal_conv1d_fn`, `causal_conv1d_update`, `causal_conv1d_varlen_states`; supports activation `None`, `silu`, `swish` only. |
| `causal_conv1d_fn` | Input `[batch, dim, seqlen]`, weights `[dim, width]`; casts compute input to weight dtype and returns input dtype. Supports initial/final states; sequence-index masking cannot be combined with initial states or returning final states. |
| `causal_conv1d_update` | Accepts a token or sequence, mutates the supplied convolution state, supports selected state rows and circular-buffer `cache_seqlens`. |
| `causal_conv1d_varlen_states` | Extracts right-aligned sequence tails from `[total_tokens, dim]` and cumulative lengths into `[batch, dim, state_len]`; documented forward-only. |
| `mamba_ssm` (`__version__="2.2.4-local"`) | Exports selective scan, inner function, `falcon_mamba_inner_fn` alias, state update, chunk scan, and split convolution/scan interfaces. Uses Torch and einops. |
| `selective_scan_fn` | Delegates to a reference recurrence; supports variable/grouped B/C, optional D, gate z, delta bias/softplus, complex A, and optional last state. |
| `selective_state_update` | Mutates selected state rows; checks grouped-head and tensor-shape contracts and returns activation dtype. |
| `mamba_chunk_scan_combined` | Reference per-token recurrence, optional sequence-index state resets, FP32 state for FP16/BF16 activations, optional final state. Accepts but discards `chunk_size`, `cu_seqlens`, and `return_varlen_states`; do not assume optimized chunking or a returned varlen-state structure. |
| `mamba_split_conv1d_scan_combined` | Splits projection payloads, runs local convolution and scan, optional gated/grouped RMS normalization and output projection. |

These ports prioritize compatible interfaces. Their sequential Torch loops do not promise the throughput or full specialized-kernel behavior of external fused packages.

MiniMax M2 config and modeling code moved from `gptqmodel/hf_minimax_m2/` to the package-owned port `gptqmodel/models/ports/minimax_m2/`; the old package was removed.

### Pitfalls and edge cases

* Importing GPT-QModel does not change how plain Transformers loads a checkpoint. Use `GPTQModel.load` for `dynamic`, per-expert, structurally rewritten or GPT-QModel-only formats.
* Do not equate method (`gptq`, `awq`, `paro`), checkpoint format, and execution backend. These are separate contracts.
* Prefer modern `dtype=` and avoid conflicting legacy `torch_dtype=` arguments.
* Tokenicer wrappers and native HF tokenizers have different return contracts.
* GGUF auto-discovery will not choose among quantization variants or mixed dense/GGUF artifacts.
* A local Mamba compatibility port may intentionally ignore optimized-kernel options. Check its implementation before depending on varlen-state return behavior or throughput.
* Do not train through inference-only quantized kernels or merge LoRA directly into packed weights.
* Check nonempty adapter weights after FSDP saving, and record the actual library versions used.
* Do not use forwarded HF `push_to_hub` as a substitute for GPT-QModel's checkpoint writer.

### Source files

* `gptqmodel/utils/hf.py`
* `gptqmodel/utils/model.py` — `hf_gptqmodel_post_init` and GPTQ v1/v2 conversion entry points.
* `gptqmodel/models/local.py`, `gptqmodel/models/ports/` — package-owned loaders.
* `gptqmodel/_quant_methods.py` — GPT-QModel-only `quant_method` table and remedies.
* `docs/hf-interop.md`, `docs/transformers5-model-ports.md`, `docs/trust-remote-code-isolation.md`
* `tests/test_transformers_unpatched.py`, `tests/test_model_port_policy.py` — no-patching and port-policy enforcement.
* `gptqmodel/utils/hub.py`
* `gptqmodel/utils/modelscope.py`, `gptqmodel/utils/env.py`
* `gptqmodel/__init__.py`
* `gptqmodel/models/auto.py`, `gptqmodel/models/loader.py`, `gptqmodel/models/base.py`, `gptqmodel/models/writer.py`
* `gptqmodel/utils/importer.py`, `gptqmodel/utils/packing.py`, `gptqmodel/nn_modules/qlinear/__init__.py`
* `gptqmodel/hf_kernels/causal_conv1d/__init__.py`, `causal_conv1d_interface.py`, `causal_conv1d_varlen.py`
* `gptqmodel/hf_kernels/mamba_ssm/__init__.py`, `ops/selective_scan_interface.py`, `ops/triton/selective_state_update.py`, `ops/triton/ssd_combined.py`
* `gptqmodel/adapter/peft.py`, `gptqmodel/adapter/remote.py`
* `docs/hf_packing_api.md`
* `docs/peft.md`, `docs/peft/fsdp_config.yaml`
* `tests/test_hf_packing_api.py`
* `pyproject.toml`, `requirements.txt`

### See also

* [Installation and Quickstart](Installation-and-Quickstart)
* [Loading and Inference](Loading-and-Inference)
* [Packing Formats and Compatibility](Packing-Formats-and-Compatibility)
* [Kernel Backends Reference](Kernel-Backends-Reference)
* [EoRA](EoRA)
* [Paro](ParoQuant)
* [GGUF](GGUF)
* [MLX (Apple Silicon)](MLX-Apple-Silicon)
* [Multimodal and MoE Models](Multimodal-and-MoE-Models)
* [Developer Guide](Developer-Guide)
