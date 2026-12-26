# 🌳 Model Definitions and Module Tree

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [🧭 Start with the plan, then the implementation](#-start-with-the-plan-then-the-implementation)
- [Current module-plan guide](#current-module-plan-guide)
- [Overview](#overview)
- [Workflow at a glance](#workflow-at-a-glance)
- [Concepts](#concepts)
- [Traversal and derived plans](#traversal-and-derived-plans)
- [Shared-input metadata and Hessian reuse](#shared-input-metadata-and-hessian-reuse)
- [Loading and dispatch](#loading-and-dispatch)
- [Device and module constants](#device-and-module-constants)
- [Saving and checkpoint preservation](#saving-and-checkpoint-preservation)
- [Usage and adding an architecture](#usage-and-adding-an-architecture)
- [Granite SWA definitions](#granite-swa-definitions)
- [OLMo Hybrid definition](#olmo-hybrid-definition)
- [Registry reference](#registry-reference)
- [Pitfalls and edge cases](#pitfalls-and-edge-cases)
- [Source files](#source-files)
- [See also](#see-also)

</details>
<!-- navigation:end -->

<a id="model-definitions-and-module-tree"></a>

Learn how GPT-QModel maps checkpoint architectures to explicit weight-owning module declarations. This page is for contributors adding an architecture and readers debugging a missing, incorrectly grouped, or wrongly quantized module.

## 🧭 Start with the plan, then the implementation

| Reading depth | Read | Use it to… |
| --- | --- | --- |
| Choose / understand | [Current module-plan guide](#current-module-plan-guide) and [Overview](#overview) | Separate wrapper, tree, plan, and live modules |
| Practical usage | [Inspect a plan](Module-Plan-Guide#inspect-a-loaded-model) and [adding an architecture](#usage-and-adding-an-architecture) | Find the owning declaration and its required tests |
| Theory / advanced | [Traversal and derived plans](#traversal-and-derived-plans), [loading](#loading-and-dispatch), and [saving](#saving-and-checkpoint-preservation) | Understand consumers and lifecycle boundaries |

**Before you start:** obtain the GPT-QModel wrapper, not just the underlying Transformers model, and identify the checkpoint's `model_type`. Registry membership is not whole-checkpoint coverage. Decoder declarations include checkpoint-owned non-quantized weights; embeddings, vision towers, and auxiliary modules outside decoder regions need separate auditing.

The retained reference cites the implementation it was written against. Compare version-sensitive behavior with the [target source](https://github.com/ModelCloud/GPTQModel/tree/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models) and [module-plan tests](https://github.com/ModelCloud/GPTQModel/tree/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/tests/module_tree).

**Next:** use [Module Plans](Module-Plan-Guide) for API recipes and tags, or [Supported Models](Supported-Models) for registry lookup.

## Current module-plan guide

[Module Plans: API, Tags, and New Models](Module-Plan-Guide) documents the explicit module-plan implementation merged in [PR #3565](https://github.com/ModelCloud/GPTQModel/pull/3565), including `model.module_plan()`, terminal/JSON output, all tags, checkpoint-owned weight coverage, and the required registry plus real-model tests. [DeepSeek V4.1 Flash](DeepSeek-V4.1-Flash-Module-Inventory) provides a verified checkpoint inventory and its support limits.

The reference below includes the merged module-plan implementation: normal loading requires an explicit definition or injected tree, and `model.module_plan()` exposes the selected instance's decoder-relative inventory. Declarations include non-quantized checkpoint-owned decoder weights, while runtime-created caches are outside that obligation.

Use the runtime paths from `model.module_plan()` when inspecting targets or updating per-module `dynamic` rules. Migrated decoder plans use `self_attn` for self-attention, `cross_attn` for cross-attention, and `mlp` for feed-forward blocks. LFM2 and LFM2-VL declare `self_attn.{q,k,v,out}`, MPT uses `self_attn.{fused_qkv,out}` and `mlp.{up,down}`, and GPT-Neo keeps its nested wrapper at `self_attn.attention`. MusicGen declares `q`, `k`, `v`, and `out` under both `self_attn` and `cross_attn`. MusicGen Melody’s plan uses `self_attn`. ERNIE 4.5 MoE declares routed expert linears as `gate`, `up`, and `down`. [Model definitions](https://github.com/ModelCloud/GPTQModel/tree/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions)

Standalone Phi-3 and the Dots3 Note audio tower register the fused gate/up projection under `mlp.fused_gate_up`. Standalone Phi-3 keeps the gate/up projection fused when a packed checkpoint has either `mlp.gate_up_proj.qweight` or `mlp.fused_gate_up.qweight`. Exports use the released `mlp.gate_up_proj` spelling. The Dots3 Note checkpoint loader maps the audio tower's `fc1` key to `mlp.fused_gate_up`. [Standalone Phi-3](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/phi3.py) · [Dots3 Note checkpoint mapping](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/dots3_note.py)

Use `mlp.experts` in module plans for GRIN-MoE and Kimi K3. Both expose `gate`, `up`, and `down` on each routed expert. Their checkpoint adapters translate the released `w1`, `w3`, and `w2` names on load and write those names on save. Standalone GRIN-MoE also reads the released keys into the canonical runtime paths. [GRIN-MoE definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/grinmoe.py) · [Kimi K3 definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/kimi_k3.py) · [Standalone GRIN-MoE](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/phimoe.py)

The bundled GRIN-MoE and Kimi K3 ports use `mlp.router` in the live module tree. Checkpoint loading maps the released `block_sparse_moe.gate` path to it, and saving restores the released spelling. The GRIN-MoE router keeps its checkpoint dtype. [GRIN-MoE definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/grinmoe.py)

The bundled and standalone LFM2 and LFM3 families, including LFM2-MoE, LFM2-VL, LFM3-VL, and LFM3-Omni, use `mlp.gate`, `mlp.up`, and `mlp.down` in the runtime tree. The checkpoint adapters accept the released leaves `mlp.w1`, `mlp.w3`, and `mlp.w2`, respectively, and write those names on export. Use the runtime leaves in module plans and per-module rules. [LFM checkpoint mapping](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/lfm2.py) · [LFM3 definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/lfm3.py)

[Projection Fusion](Projection-Fusion), introduced in [PR #3567](https://github.com/ModelCloud/GPTQModel/pull/3567), consumes the same plan for opt-in post-quantization QKV and gate/up execution. `BaseQModel.fusable` defaults to `None`: a matching, validated `FusableConfig` is required. `plan = model.fuse()` applies execution and returns an inspectable planner; `model.fuse(False)` restores separate execution. The qualification matrix, native backend contracts, dynamic-setting checks, and runtime skip reasons are separate from ordinary model support.

## Overview

A model definition tells GPT-QModel how a Hugging Face model is organized, which modules may be quantized, the order in which their activations must be collected, and which model-specific loading and replay hooks are necessary. Definitions are Python subclasses of `BaseQModel` in `gptqmodel/models/definitions/`; `MODEL_MAP` in `gptqmodel/models/auto.py` selects one using the checkpoint configuration's `model_type`.

This page describes the source at revision `5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5`. Architecture names and Transformers layouts change between releases; inspect the definition shipped with the installed GPT-QModel version, not just a checkpoint's marketing name.

**The current declaration is named `module_tree`.** There is no `BaseQModel.layers_modules_tree` declaration in this revision. Similarly, “base modules” and “layer modules” describe computed plans: use `get_base_modules()`, `build_layer_modules()`, `simple_layer_modules()`, and `full_layer_modules()`, rather than assigning old `base_modules` or `layer_modules` lists.

<!-- workflow:start -->
## Workflow at a glance

![From definition to execution plans. A selected model definition supplies both target and capture views.](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/model-definitions-and-module-tree.svg)

**Reading the diagram:** The lanes are separate views of one definition. A full-plan entry is not automatically a quantization target; skipped weights remain dense.

<details>
<summary>Text version of the workflow</summary>

- **Quantization target view:** Select definition → Resolve effective tree → Build simple plan → Process target subsets.
- **Capture and planning view:** Use the same tree → Build full plan → Prepare capture.

</details>

[Open full-size SVG](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/model-definitions-and-module-tree.svg)
<!-- workflow:end -->

## Concepts

### The wrapper and its contract

`BaseQModel` subclasses `torch.nn.Module`, holds the loaded model as `self.model`, and delegates unresolved attributes to it through `__getattr__`. `forward()` delegates to the wrapped model unless a definition overrides it. Bundled ports inherit GPT-QModel's own `PreTrainedModel` and use the package’s checkpoint loader and writer for `from_pretrained()` and `save_pretrained()`. [Port model base](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/runtime/model_base.py) · [Checkpoint I/O](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/runtime/checkpoint_io.py)

The factory decorators in `base.py` install the wrapper's loading and saving methods.

```python
BaseQModel = ModelLoader(ModelWriter(BaseQModel))
```

`ModelLoader` installs `from_pretrained()` and `from_quantized()`; `ModelWriter` installs saving methods. `GPTQModel` itself is a dispatch facade: `GPTQModel()` raises an error. Load a model using its class methods.

```python
def __init__(
    self,
    model: PreTrainedModel,
    quantized: bool,
    quantize_config: Optional[BaseQuantizeConfig],
    tokenizer: Optional[PreTrainedTokenizerBase] = None,
    qlinear_kernel: nn.Module = None,
    load_quantized_model: bool = False,
    trust_remote_code: bool = False,
    model_local_path: str = None,
    checkpoint_source: Optional[CheckpointSource] = None,
    effective_module_tree: Optional[Any] = None,
):
```

Source: [`gptqmodel/models/base.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/base.py).

Important definition attributes and their **base-class** defaults:

| Attribute | Base default | Contract |
|---|---|---|
| `module_tree` | `None` | Root path, layer-container delimiter, and layer-relative module mapping; may contain multiple complete variants. |
| `module_tree_overrides` | `None` | Mapping from `METHOD` to a tree override applied for that quantization method. |
| `lm_head` | `"lm_head"` | Output-head path. Quantizing the head is separately controlled by the quantization configuration. |
| `pre_lm_head_norm_module` | `None` | Final normalization applied to cached inputs before head quantization; a path string or ordered list of alternative paths. A nonempty declaration that cannot be resolved raises `ValueError`. |
| `rotary_embedding` | `None` | Optional architecture-specific rotary embedding path. |
| `layer_modules_strict` | `True` | Require planned modules to exist; heterogeneous/optional-layer definitions may set `False`. Unresolved quantization specs are tracked across layers and reported at run exit. |
| `awq_scale_optimize_shape_dependent_modules` | `None` | Optional module names whose AWQ scale search needs architecture-specific shape handling. |
| `awq_preserve_explicit_position_embeddings` | `False` | Opt-in preservation of explicit position embeddings for AWQ. |
| `shared_input_verified_model_types` | empty `frozenset` | Model types whose explicit input-sharing declarations are verified; not inherited for verification purposes. |
| `loader` | `AutoModelForCausalLM` | HF auto-loader used to construct/load the architecture. |
| `defuser_generic_experts` | `False` | Native Kimi-Linear and MiMo-V2-Flash opt into generic expert defusion when no Defuser registry entry expands their fused 3-D expert weights. |
| `require_pkgs` | `None` | Package/version requirements checked by `check_versions()`. |
| `require_fast_init` | `True` | Passed as `_fast_init` during source-model loading. |
| `require_load_processor` | `False` | Load the required processor through the definition’s `LocalModelLoader.load_processor()` and retain it on the wrapper. |
| `conversation_calibration` | `False` | Route calibration conversations through the shared VLM helper when enabled. Pre-tokenized text rows still go through text preparation. |
| `chat_template_kwargs` | Empty mapping | Override keyword arguments in the base `prepare_inputs_for_conversations()` call to the processor. |
| `attention_sink_exclusion_methods` | Empty tuple when undeclared | Methods that enable BOS exclusion for the default `CalibrationConfig.attention_sink=(SinkTokenPolicy(),)`. The resolver reads the definition's own class body. |
| `attention_sink_exclusion_applies(model_config)` | Optional predicate | Narrows the default to specific checkpoints when declared in the same class body. `LlamaQModel` opts in for `METHOD.GPTQ` and accepts `rope_type == "llama3"` in `rope_parameters` or `rope_scaling`. See [GPTQ calibration](GPTQ#exclude-bos-attention-sinks-during-calibration). |
| `require_load_tokenizer` | `True` | Load the tokenizer on source and quantized loads; definitions without the attribute also take the text path. Decision Transformer sets `False` and retains `tokenizer=None`. |
| `calibration_inputs` | `"token_ids"` | Shared preparation input contract: token/text normalization by default, or `"tensor_kwargs"` for already-batched named tensors. Unknown values raise `ValueError`. |
| `CAPTURE_DERIVE_POSITION_IDS` | `None` | Auto-detect whether capture should supply 2-D text positions from a compatible mask. Use `False` to leave positions to the model or `True` to allow derivation when automatic detection cannot see the capability. Explicit input positions are preserved. |
| `require_monkeypatch` | `False` | Invoke the definition's `monkey_patch()` during wrapper initialization. |
| `dynamic_expert_index` | `None` | Config attribute containing the fallback expert count. |
| `dynamic_expert_indices` | `None` | Layer-relative expert-prefix to config-field mapping for multiple expert families. |
| `zero_route_recovery` | `False` | Opt into the shared EXL3 learned-router recovery path when the coverage policy requests a top-up. For layouts outside `model.layers` or `mtp`, define `zero_route_recovery_block_identity(layer_module)` to return the replay namespace, zero-based block index, and expert module prefix. See [EXL3 route coverage](EXL3#durable-capture-recovery-and-projection-checkpoints). |
| `supported_dense_vram_strategies`, `supported_moe_vram_strategies` | `[VramStrategy.EXCLUSIVE, VramStrategy.BALANCED]` | Supported placement strategies. |
| `support_batch_quantize` | `True` | Setting `False` makes quantization force `batch_size=1`. |
| `write_shared_kv_cache` | `False` | Let a layer publish KV state needed by later replay layers. |
| `supports_desc_act` | `[True, False]` | Allowed activation-order settings; a definition can restrict them. |
| `info` | `{}` | Definition notes; the loader prints an optional `"notes"` entry. |
| `modality` | `[MODALITY.TEXT]` | Metadata, not the quantization target selector. |
| `ATTENTION_MASKS_DTYPE` | `torch.bool` | Calibration mask dtype; e.g. Omni adapters use integer masks. |
| `ATTENTION_MASKS_REQUIRED_FOR_INPUT` | `False` | Require masks during input capture. |
| `INPUT_EMBEDDING_EXTRA_ARGS` | `None` | When truthy, the base capture hook calls `model.generate()` with these extra arguments instead of `model(..., use_cache=...)`. |
| `modules_with_direct_meta_tensors` | `[]` | Paths owning direct meta parameters/buffers, materialized outside normal traversal. |
| `HF_CONVERSION_MAP_REVERSED` | `None` | Runtime-to-checkpoint renaming/conversion rules for lazy materialization. |
| `hf_conversion_model_type_alias` | `None` | Reuse another model type's inferred HF conversion rules. |
| `lazy_checkpoint_aliases` | `()` | Additional `(regex, replacement)` pairs for CheckpointSource to try when resolving runtime names against checkpoint keys. |
| `lazy_zero_pad_row_suffixes` | `()` | Tensor-name suffixes for checkpoint tables with fewer rows than the model shell. CheckpointSource fills the missing rows with zeros. |
| `defuser_module_paths` | `None` | Explicit nested roots to defuse when experts do not live at the top-level model root. |
| `checkpoint_source_tie_weights` | `True` | Whether CheckpointSource re-ties weights during materialization. |
| `out_of_model_tensors` | `None` | Extra checkpoint files or tensor prefixes to preserve on save. |
| `checkpoint_auxiliary_files` | `()` | Relative paths for non-weight files the writer copies from the selected source checkpoint after path and symlink validation. |
| `warn_missing_checkpoint_auxiliary_files` | `True` | Warn when a declared auxiliary file is missing. Set to `False` for optional files that some source checkpoints omit. |

### A tree is an execution plan, not a dump of every module

This is the actual Llama declaration from `definitions/llama.py`:

```python
module_tree = [
    "model",
    "layers",
    "#",
    {
        "input_layernorm": ("input_layernorm:!:norm",),
        "self_attn": ("q:0:q:in=x", "k:0:k:in=x", "v:0:v:in=x", "out:1:o"),
        "post_attention_layernorm": ("post_attention_layernorm:!:norm",),
        "mlp": ("gate:0:gate:in=x", "up:0:up:in=x", "down:1:down"),
    }
]
```

The prefix before the top-level `"#"` identifies the repeated decoder layer container, here `model.layers`. The mapping after it contains **paths relative to one decoder layer**. Insertion order and subset markers describe forward execution/calibration ordering. Do not alphabetically sort a definition.

| Syntax | Meaning | Example / caution |
|---|---|---|
| Top-level `"#"` | Separates root/layer-container path from the layer mapping. | `["model", "layers", "#", {...}]`. |
| Nested dictionaries | Extend a relative module path. | `{"mlp": {"experts": {...}}}`. |
| Leaf tuple/list | Ordered child module specifications. | `"self_attn": ("q:0:q", "out:1:o")`. |
| `:<integer>` | Subset/group identifier; first flag satisfying `str.isdigit()` is used, default `0`. | The `q:0:q`, `k:0:k`, and `v:0:v` entries share a calculation block. The `out:1:o` entry follows. Nesting scopes and offsets group numbers. |
| `:!` | Keep a non-quantized entry in the full plan. | Norms, routers, selected convolutions. It is filtered from the simple quantization plan. |
| `:?` | Capture-only entry; not a quantized weight target. | `mlp:moe:?` lets capture/scaling inspect a parent MoE input. Parent inclusion is opt-in via `include_capture_only=True`. |
| `:moe` | Mark a MoE root/family for lifecycle discovery. | `mlp:moe`. It does not itself enumerate or quantize experts. |
| `:norm` | Identify a norm eligible for the separate norm-tuning path. | `input_layernorm:!:norm`; linear quantization still excludes it. |
| `:postnorm` | A norm that executes after a linear and must not become its AWQ predecessor. | Post-projection Q/K norms remain plan-owned but are excluded as scale sources. |
| `:nosrc` | A norm or projection that must not supply an AWQ scale source. | Keep its declared weight ownership and quantization policy while disabling unsafe folds across residual, activation, convolution, or mixed-state computation. |
| `:q`, `:k`, `:v`, `:o`, `:gate`, `:up`, `:down` | Explicit projection roles for module-plan consumers. | `query:0:q` assigns the query role to a leaf named `query`; `kv_b_proj:0:k:v` has two roles. Explicit roles override conventional leaf-name roles. |
| `:in=<tag>` | Assert sibling modules consume identical activations. | `gate:0:gate:in=x` and `up:0:up:in=x` explicitly declare a shared input. |
| `runtime\|checkpoint` | Ordered aliases. The first name is the runtime shell path. | `gate\|w1` declares `gate` as the target and `w1` as an alias for checkpoint lookup. |
| Nested `"#"` | Expert-index placeholder. | `"experts": {"#": (...)}` becomes `experts.{expert_index}.*`, then concrete expert paths. |
| Empty nested key `""` | Use the current parent path without adding a segment. | Supports dense and sparse MLP alternatives in the same tree. |

The module plan owns AWQ's quantization order and target coverage. By default, AWQ builds scaling groups from role-derived folds plus a definition's `awq_folds` entries. A definition can override `awq_fold_declarations(layer)` for specific layer variants. Definitions that still require the tree-order planner set `awq_groups_from_tree_order = True`. [Default folds and tree-order exceptions](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/awq-scaling-groups.md#role-derived-default-folds)

AWQ source declarations must follow native producer/consumer relationships. Matching widths or observing every declared target during replay does not establish that the source produced those inputs or that all consumers were declared. Current definitions use `:nosrc` for unsafe sources in Falcon Mamba, MOSS, Qwen, Gemma3n, AXK2/GLM DSA, LongCat Flash, and Inkling, while preserving supported plain quantization. Shared consumers in CohereCompass and GraniteMoE SWA are grouped together; a replay boundary that covers only part of that group uses configured fallback, or raises with `fallback=None`. Intentional no-group policies remain plain quantization even when fallback is disabled. Bloom also checks its live residual mode before enabling norm folds. See [AWQ scaling and architecture policies](AWQ#scaling-groups-follow-actual-data-flow) and the [source relationship guide](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/awq-scaling-groups.md).

Leaf names that repeat the parent's final component refer to the parent itself; e.g. `"input_layernorm": ("input_layernorm:!",)` does not produce `input_layernorm.input_layernorm`. Subset offsets advance past the largest resolved nested group rather than summing nested widths; producer-before-consumer ordering is preserved across shallow nested dictionaries. See [ordering contract](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/module-tree-ordering.md).

Flags on a dictionary parent describe that parent entry; they are not recursive exclusions of all descendants. For example, `"mlp:moe:?"` can capture the MoE input while its explicitly declared expert projections remain quantizable. Mark individual router/norm leaves `:!` when those weights must stay dense.

### Variants and per-instance trees

`module_tree` can be a list of complete trees, as in Mllama's current `model.language_model.layers` and legacy `language_model.model.layers` layouts. `extract_layers_node()` returns each distinct layer-container path in first-seen order. `build_layer_modules()` combines variants and deduplicates identical blocks without changing their order.

`_resolve_effective_module_tree()` first deep-copies an explicitly injected `model.gptqmodel_effective_module_tree`, falling back to the class declaration, then applies a method override when present. It does not invoke autodetection. `apply_module_tree_override()` merges on a copy, never the class-owned tree. Initialization freezes the result recursively into `effective_module_tree`, keeps `self.module_tree` as its compatibility alias, and compiles one `ModulePlan`. Mutating the effective mapping raises `TypeError`; repeated `model.module_plan()` calls return the same plan.

`ModulePlan.find()` accepts only declared decoder-relative paths or concrete numeric indices at declared expert placeholders, not arbitrary prefix/suffix matches or tensor names. Explicit projection flags take precedence; otherwise conventional declared leaf names such as `q`, `out`, `gate`, `w1`, `w3`, and `w2` provide roles. A live module's name alone does not add it to the plan. See the [tag reference](Module-Plan-Guide#tag-and-path-reference) for the complete role vocabulary and matching rules.

Class-level planning calls use the static declaration; calls through an instance use its selected tree. `__getattribute__` wraps the tree-sensitive class methods in a `ContextVar` binding, and the quantized loader uses `_module_tree_context()` while planning before wrapper construction. One instance's method override must not affect another model instance.

### Decoder leaf coverage and layout repairs

The current definitions repair decoder coverage without adding new `MODEL_MAP` aliases:

| Model/layout | Corrected declaration or conversion |
| --- | --- |
| Voxtral | Decoder layers resolve under `model.language_model.layers`, not `language_model.model.layers`. |
| Ling/Bailing | The bundled port declares all hybrid attention variants under `self_attn`. Ling-2.6-flash's MLA layers use low-rank Q and KV projections, while other attention variants declare split or fused QKV projections. |
| Llama 4 | Interleaved dense MLP gate/up/down projections are covered alongside routed/shared experts; the text wrapper uses top-level `lm_head`. |
| Gemma 4 text/composite MoE | Generic expert conversion expands fused experts; routed projections are declared, while router/scales and MoE norms stay explicitly unquantized. Dense variants treat absent expert counts as zero. |
| Beam | The bundled port loads the released `mlp.experts.<expert>.gate_proj.weight` and `mlp.experts.<expert>.up_proj.weight` tensors into the dense model's `mlp.experts.fused_gate_up` bank. For quantization, expert conversion exposes separate `mlp.experts.<expert>.gate`, `mlp.experts.<expert>.up`, and `mlp.experts.<expert>.down` linears. [Beam loader](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/beam/modeling.py) · [Beam definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/beam.py) |
| Ergo and ZAYA1 | Both module plans use the registered `mlp.router` path and keep router weights dense. Ergo’s loader maps `feed_forward.gate_kernel` and `feed_forward.router_bias` to `mlp.router.linear.weight` and `mlp.router.e_score_correction_bias`. The bundled Ergo port also maps released embedding, fused QKV, and expert tensor names into its registered paths, including `token_embedding`, `fused_qkv`, `up_scale`, and `down_scale`. [Ergo port mapping](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/ergo/checkpoint.py) · [Ergo checkpoint mapping](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/ergo_checkpoint.py) · [Ergo definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ergo.py) · [ZAYA1 definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/zaya.py) |
| Hy4 (`hy_v4`, `hy_v4_vl`) | The bundled loaders reload dense checkpoints with per-expert `gate`, `up`, and `down` weights by assembling the fused `gate_up_proj` and `down_proj` banks in expert order. The conversion reads the selected checkpoint `subfolder` when supplied. Incomplete expert groups are reported as missing fused weights. [Hy4 checkpoint reload](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/weight-loader.md#hyv4-split-expert-checkpoint-reload) |
| GPT-OSS (`gpt_oss`) | The loader and quantization path split alternating gate and up channels from the released fused expert weights and biases. The split experts interleave their outputs before applying the GPT-OSS gate. When reloading split tensors into a dense fused bank, the loader restores the same alternating layout. An expert's `down_proj_bias` is retained when defusing a canonical `down` projection, so it survives quantization and reload. [Expert bias aliases](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/checkpoint_keys.py) · [Checkpoint translation](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/weight_loader/translate.py) · [Expert conversion](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/defusing/modeling/moe_experts_interface.py) · [Fused bank reload](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/runtime/checkpoint_io.py) |
| Nemotron-H / Nemotron Omni MoE | Both definitions share `NEMOTRON_H_LAYER_MODULES`, mounted at `model.layers` and `language_model.model.layers` respectively. `n_routed_experts` drives expert expansion; shared and routed up/down projections are declared, with latent-MoE `fc1_latent_proj` before the experts and `fc2_latent_proj` afterward. The top-k router and SSM convolution remain explicitly non-quantized. |
| DeepSeek-V2 | When top-k probability normalization is enabled for multiple experts, the router normalizes the selected probabilities before applying `routed_scaling_factor`. See the [router implementation](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/deepseek_v2/modeling_deepseek_v2.py). |
| DeepSeek-VL2 | Non-MLA (`use_mla=False`, including tiny) attention declares `q`, `k`, `v`, and `out`. MLA retains its low-rank projection path. |
| EXAONE (`exaone`) | The `self_attn.attention` plan processes `q`, `k`, and `v` in one subset and `out` in the next. [EXAONE definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/exaone.py) |
| BioGPT and BART-style decoders | The `self_attn` plan groups `q`, `k`, and `v` first, then processes `out` in a separate subset. This applies to the decoder definitions that inherit BART's tree, including Whisper. BART and Whisper leave `cross_attn` and `cross_attn_layer_norm` unquantized. [BioGPT definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/biogpt.py) · [Sequence decoder definitions](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/seq_decoders.py) |
| Converted DBRX (`dbrx_converted`) | The `norm_attn_norm.self_attn` plan groups `q`, `k`, and `v` first, then processes `out` in a separate subset. [Converted DBRX definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/dbrx_converted.py) |
| Spark-X2.5 (`spark2_5`) | The `self_attn` plan processes `fused_qkv` before `out`. The attention gate at `self_attn.g_proj` is explicitly excluded from quantization. [Spark-X2.5 definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/spark2_5.py) |
| Qwen4-Exp and released Qwen4 | The `attn_hyper_connection` and `mlp_hyper_connection` subtrees carry explicit `:!` exclusions. The experimental and released MoE plans also exclude optional per-layer embeddings (`ple`). |
| Remote-code Phi-3 longrope | `after_defuser_conversion()` splits a remaining `Phi3MLP.gate_up_proj` into gate/up linears when native Defuser class matching did not apply. |
| Native GLM-4V | `after_defuser_conversion()` also splits a remaining `Glm4vTextMLP.gate_up_proj`. It preserves weight/bias dtype and device, binds the split gate/up/down forward, and removes the fused linear before strict plan resolution. Already-split modules are unchanged; malformed widths are not guessed into a valid plan. This is a layout repair, not a new AWQ qualification claim. |
| Zamba / Zamba2 | Shared transformer subtrees remain explicitly excluded (`shared_transf:!` / `shared_transformer:!`), not silently omitted from coverage. |

In the OPT, BioGPT, XGLM, MusicGen, and BART-family decoder plans (including Whisper), the feed-forward pair is declared as `up` and `down` directly on the decoder layer. Published `fc1` and `fc2` keys resolve to those paths, respectively. [Modeling vocabulary](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/MODELING_VOCABULARY.md) · [BART definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/seq_decoders.py) · [OPT standalone loader](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/opt.py)

The bundled loaders can also reassemble split expert checkpoints for Kimi K2.5, Qwen3 MoE, and Aria text. [Split expert reload tests](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/tests/test_local_loader_defused_moe_reload_8113.py)

Moshi’s temporal decoder maps the released `mlp.fc1` and `mlp.fc2` to `mlp.fused_gate_up` and `mlp.down`. The GPT-QModel definition and standalone loader also accept the older `mlp.up` spelling for the fused projection. CPM-Ant maps the released `self_att` and `ffn` containers to `self_attn` and `mlp`. In CPM-Ant module plans, use `self_attn.attention.q`, `.k`, `.v`, and `.out` for the released `self_att.self_attention` projections `project_q`, `project_k`, `project_v`, and `attention_out`, respectively. Direct `from_pretrained()` on the bundled Moshi and CPM-Ant classes accepts the released layouts. GPT-QModel’s checkpoint writers use the published keys. [Moshi definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/moshi.py) · [CPM-Ant definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/cpmant.py)

Use `mlp` for the feed-forward module in runtime paths. Released checkpoints use `mlp_block` for RecurrentGemma, `ff` for XLNet and Qwen2.5-Omni’s Token2Wav DiT, and `feed_forward` for Pixtral vision blocks and Zamba/Zamba2. For per-module rules, target `mlp.gate`, `mlp.up` and `mlp.down` in RecurrentGemma and `mlp.up` and `mlp.down` in XLNet. [RecurrentGemma plan](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/recurrent_gemma.py) · [XLNet plan](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/xlnet_decoder.py)

Qwen2.5-Omni’s Token2Wav DiT exposes `self_attn.q`, `self_attn.k`, `self_attn.v` and `self_attn.out.0` at runtime. Loading and saving translate these to and from the released `attn.to_q`, `attn.to_k`, `attn.to_v` and `attn.to_out.0` paths. These `attn.to_*` names apply only to Token2Wav. [Token2Wav attention](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/qwen2_5_omni/token2wav.py) · [Export mapping](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/base_qwen2_5_omni.py)

Saving Qwen2.5-Omni restores the thinker’s source layout. For example, `thinker.model.language_model.layers.0.self_attn.q` becomes `thinker.model.layers.0.self_attn.q_proj`. The audio and vision towers save under `thinker.audio_tower` and `thinker.visual`. Audio layers use `self_attn.q_proj`, `fc1` and `fc2`, while vision blocks use `attn.q`, `norm1` and `norm2`. [Saved checkpoint examples](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/tests/test_qwen2_5_omni_lm_head.py)

ChatGLM accepts both the published `mlp.dense_h_to_4h` and the older `mlp.up` spelling for `mlp.fused_gate_up` across eager, lazy, packed, and standalone loading. Exports use `mlp.dense_h_to_4h`. Standalone Zamba2 loads and exports the released `feed_forward.gate_up_proj` key for its runtime `mlp.fused_gate_up` projection. [ChatGLM alias handling](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/lazy-checkpoint-materialization.md) · [Standalone Zamba2](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/zamba2.py)

Checkpoint-owned short convolutions are explicitly retained for hybrid Bailing, Falcon-H1, Jamba, native Kimi-Linear, Nemotron-H, and Zamba-family layouts. The plans also retain Jamba's `dt_proj` and GRIN-MoE's `mlp.router`. Final norm paths are declared for Falcon-H1, HRM-Text, Nemotron-H, PhiMoE, and Zamba/Zamba2. Check the [AWQ policies](AWQ#scaling-groups-follow-actual-data-flow) for model-specific qualification.

The bundled Ling-2.6-flash plan uses `self_attn` for `model_type="bailing_hybrid"`. It places `fused_qkv`, `q_a_proj`, `kv_a_proj_with_mqa`, and `g_proj` in subset 0, `q_b_proj` and `kv_b_proj` in subset 1, and `out` in subset 2. The checkpoint-owned `query_layernorm`, `key_layernorm`, `g_norm`, `q_a_layernorm`, and `kv_a_layernorm` remain explicitly unquantized (`:!`). `layer_modules_strict=False` resolves the projections each layer actually owns. The bundled port uses the checkpoint config to select the layout. See the [Bailing definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/bailing_moe.py), and [MLA coverage tests](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/tests/module_tree/test_bailing_moe_remote_mla_4373.py).

Nemotron Omni previously had a mixer-only declaration that omitted routed/shared experts, the router, and the SSM convolution; quantization could report success while undeclared expert weights stayed in BF16. The shared declaration covers those leaves in both wrappers. Dense, shared-expert, and routed-expert `up` entries carry `:nosrc` because `down(relu2(up(x)))` cannot fold an output scale through squared ReLU. Nemotron-H's native MoE mixer skips scale folding. Its other mixer types can use the generic planner. See the [AWQ policies](AWQ#scaling-groups-follow-actual-data-flow). See the [shared declaration](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/nemotron_h.py) and [Nemotron plan/fold tests](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/tests/module_tree/test_nemotron_h_model_tree.py).

When Nemotron Omni materializes a layer lazily, its checkpoint mapping resolves the bundled model's `language_model.model.*` paths to the original `language_model.backbone.*` tensor names. See the [checkpoint mapping](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/nemotron_omni/checkpoint.py).

Sequential quantization follows producer/consumer order. DeepSeek-VL2 and each LongCat Flash MLA block place `q_a`/`kv_a` before `q_b`/`kv_b`, then `out`. LongCat's two sub-blocks run in `self_attn.0` → `mlps.0` → `self_attn.1` → `mlps.1` order. Bailing and native Kimi-Linear put `out` after their latent/gated attention producers. LFM2-MoE convolution separates `in_proj` from the later `out_proj`, and Nemotron-H/Omni separates SSM `in_proj` from `out_proj`. These ordering and leaf-coverage fixes do not establish new AWQ scale-fold relationships. See the [subset-order regressions](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/tests/module_tree/test_definition_subset_ordering.py) and [additional leaf coverage](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/tests/module_tree/test_untagged_decoder_linears_4374.py).

The registry leaf-coverage test inventories supported module leaves and direct 2-D/3-D expert owners in actual meta-model layouts after conversion, rather than checking only paths already declared in the tree. Exact plan hits or explicit `:!`/`:?` ancestor exclusions satisfy this test; uncovered leaves or zero resolved decoder layers fail. Remote-only configs may skip with a reason, so a skipped registry case is not real-checkpoint validation. See [leaf coverage and Phi-3 conversion](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/module-tree-leaf-coverage.md) and its [model-specific regression cases](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/tests/module_tree/test_issue_4174_model_trees.py).

### Final norm path resolution

The shared resolver normalizes `pre_lm_head_norm_module` to an ordered, deduplicated list of nonempty strings (tuples are accepted too). Exact `get_submodule()` matches take precedence across all candidates; prefix matching is attempted only if no exact candidate resolves. The head-input hook uses the first resolved module, and norm-tuning discovery uses the same resolver. `None` leaves the final norm unset; invalid declarations raise `TypeError`, and an unresolved nonempty declaration raises rather than silently skipping the norm or passing `None` into `pre_quantize()`.

Definitions accommodate these text-decoder layouts:

| Definition | Ordered final-norm candidates |
| --- | --- |
| Qwen3-VL base | `model.language_model.norm`, `language_model.norm`, `model.norm`, `norm` |
| Mistral3, GLM4V, Voxtral | `model.language_model.norm`, `model.norm` |
| Ovis2 | `model.language_model.norm`, `model.language_model.model.norm` |
| GLM-ASR | `language_model.norm`, `language_model.model.norm` |
| Ernie 4.5 VL MoE | `model.language_model.norm`, `language_model.norm`, `model.norm` |

See `tests/test_pre_lm_head_norm_resolution.py` for layout regressions. These candidates do not change which vision/audio towers are quantized.

## Traversal and derived plans

```python
@classmethod
def full_layer_modules(cls, model_config=None, is_awq_quantize: bool = False, include_capture_only: bool = False):
```

Source: [`gptqmodel/models/base.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/base.py).

```python
@classmethod
def simple_layer_modules(cls, model_config, quantize_config, is_awq_quantize: bool = False, include_capture_only: bool = False):
```

Source: [`gptqmodel/models/base.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/base.py).

```python
@classmethod
def shared_input_plan(
    cls,
    model_config=None,
    quantize_config=None,
    is_awq_quantize: bool = False,
) -> SharedInputPlan:
```

Source: [`gptqmodel/models/base.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/base.py).

| API | Result and purpose |
|---|---|
| `module_plan()` | Inspect the instance's compiled `ModulePlan`: declared owners, projection roles, MoE/expert membership, terminal rendering, and JSON export. This is distinct from the expanded subset and shared-input plans below. |
| `extract_layers_node()` | List of candidate repeated-layer paths. Definitions may override it for HF layout alternatives. |
| `build_layer_modules(tree, include_capture_only=False)` | Ordered layer-relative blocks with non-quantized markers preserved; expert templates are not expanded here. |
| `full_layer_modules(model_config=None, is_awq_quantize=False, include_capture_only=False)` | Build blocks and expand expert indices if config/cardinality are available; retain non-quantized entries. MoE expansion handles capture-only blocks specially, as described below. Used by scaling/capture/planning. |
| `simple_layer_modules(model_config, quantize_config, is_awq_quantize=False, include_capture_only=False)` | Build/expand, remove `:!`/`:?` entries and empty blocks, then remove modules excluded by dynamic matching. This is the quantizable plan. |
| `get_base_modules(model)` | Walk ancestor roots before the layer container, collecting sibling child modules while excluding every declared continuation path. Returns module paths, not module objects. |
| `get_modules_with_direct_meta_tensors(model)` | Return configured module paths and automatically detect module-tree prefixes that directly own meta parameters or buffers. |
| `get_moe_module_name()` | Return layer-relative MoE-root names from the compiled plan's `moe_roots()`, including dotted paths such as `mixer.experts`. |
| `get_norm_modules()` / `get_post_norm_modules()` | Return declared `:norm` / `:postnorm` paths through `ModulePlan.flagged()`. |

For Llama, `simple_layer_modules()` yields these relative calculation blocks:

```python
[
    ["self_attn.q", "self_attn.k", "self_attn.v"],
    ["self_attn.out"],
    ["mlp.gate", "mlp.up"],
    ["mlp.down"],
]
```

The full plan additionally retains `input_layernorm:!` and `post_attention_layernorm:!` blocks. `get_base_modules()` returns non-layer siblings needed for execution and materialization. Multimodal definitions can set `multimodal_core_required` to name the children that identify a wrapper under `model` or at the root. The helper adds that wrapper's children except `language_model`. With `multimodal_core_replaces_base_modules=True`, those children replace the tree-derived list and the decoder's own base modules are staged through `calibration_device_module_paths`. Definitions that need all root children except `language_model` can set `base_modules_include_root_siblings=True`.

### `generate_layers_modules_tree_simple()` precisely

This recursive helper removes parsed flags from strings and keys, choosing the first alias. For a dictionary value that is a tuple/list of strings, it drops that parent entry if **every** child has `!` or `?`. If only some children are flagged, it keeps the block and strips flags from **all** its children; it does not selectively remove the skipped child. It does not expand experts, resolve dynamic rules, check a live model, or construct execution subsets. Its top-level list recursion tests `list`, whereas the effective runtime tree is frozen to tuples: use a mutable tree copy when requesting this presentation form. Do not use its output to decide which weights to replace.

### Expert expansion

`build_moe_modules_if_need()` expands `{expert_index}` when a definition supplies `dynamic_expert_index` and a model config is present. The fallback count comes from `text_config`, otherwise `thinker_config.text_config`, otherwise `ffn_config` when it declares the requested count field, otherwise the root config. This covers converted DBRX's nested `ffn_config.moe_num_experts` without shadowing another architecture's top-level count. `dynamic_expert_indices` can select a count by the **longest matching expert prefix**; absent/malformed mapped fields fall back to the legacy count.

A present non-scalar count, such as a per-modality list, resolves to `None`: unresolved expert placeholders remain in the plan and produce a warning/coverage miss, rather than crashing `range()` or guessing one family's count. The looper leaves routing override disabled when the model-wide count is unresolved. A missing legacy count attribute still raises `AttributeError`.

ERNIE 4.5 VL MoE declares `dynamic_expert_index="moe_num_experts"`, expanding both `mlp.text_moe.experts` and `mlp.vision_moe.experts`. Its non-strict tree permits dense and sparse layer variants. Under each sparse modality branch, `router:!` and its child `moe_statics:!` preserve the routing module and its score-correction bias. Converted DBRX expands `ffn.experts.mlp` and explicitly excludes `norm_attn_norm.norm_1`, `norm_attn_norm.norm_2`, and `ffn.router.layer`. See [model-specific expert coverage](Multimodal-and-MoE-Models#definition-side-expert-metadata).

Non-AWQ expansion is projection-major within a block: for example, all expert `gate` paths followed by all `up` paths. Entries without `{expert_index}` are emitted once, even in a mixed expert/shared/dense block, not repeated per routed expert. AWQ expansion preserves non-expert segments in forward order and expands expert segments expert-major where family cardinalities match. During MoE expansion, an all-capture-only block is removed from its original position (leaving an empty block); AWQ may attach its entries to a qualifying expert input block. Therefore, `include_capture_only=True` does not guarantee that a MoE parent remains in its own block in the full plan. Do not independently reorder shared experts and routed experts: replay depends on the declared order.

[`LayerModuleCoverageTracker`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/looper/module_coverage.py) records per-spec hit/miss layer sets in both the calibration and weight-only loopers. Quantization and EoRA-generation entry points report coverage in `finally`, including exceptional exits. A spec with zero matches produces a `Quantization coverage` warning that it was **NOT quantized**; numeric path segments normalize to `.#` so expanded experts share one report entry. Specs present in only some layers produce an informational hybrid/optional summary, with per-spec counts at DEBUG level. This is a module-resolution diagnostic, not proof that every routed expert received calibration tokens or that an interrupted run completed. Strict definitions still raise on a missing module; intentionally excluded/capture-only entries belong in `:!`/`:?` declarations rather than stale quantization specs.

## Shared-input metadata and Hessian reuse

`gptqmodel/models/shared_input.py` derives immutable `LeafSpec`, `SharedInputGroup`, and `SharedInputPlan` objects. GPTQ Hessian collection depends on input activations, so verified modules consuming the same input can avoid duplicate collection.

* The default is **one group per quantizable module**. A common numeric subset is not proof of shared input.
* `:in=x` shares only among leaves with the same immediate parent and tag. `self_attn:in=x` and `mlp:in=x` remain independent; each expanded expert has its own parent.
* Non-quantized and capture-only leaves do not join groups.
* A leaf repeated across tree variants must have identical subset/input/skip metadata; conflicts raise `ValueError`.
* The concrete definition must list the checkpoint's `model_type` in **its own** `shared_input_verified_model_types`. Inheriting a Llama tree or mapping another alias to Llama does not automatically enable reuse for that alias.
* Metadata may span subsets, but runtime deduplication is within a subset: each subset elects its own leader. `dedup_followers`/`dedup_count` reflect only same-subset reuse.

The verified `deepseek_v4`, `dots3_note`, `glm5_next`, and `glm_moe_dsa` definitions tag `gate` and `up` with `:in=x` inside each numbered routed expert. The pair consumes the same input. `down` consumes the gated activation and keeps a separate capture. [Real-forward tests for the routed-expert pairs](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/tests/module_tree/test_shared_input_cpu_forward.py)

`probe_shared_inputs(layer, plan, forward)` installs pre-hooks, copies captured tensors to CPU, runs the supplied forward under inference mode, removes hooks, and checks call counts, shape, dtype, and exact tensor equality. Its report distinguishes `mismatches`, `unverified` groups, `undeclared` sharing, and `missing_modules`. `ok` is a strict alias of `fully_verified`, not “no mismatch among the experts that happened to run.” Cover unrouted experts deliberately before declaring a model type verified. See `tests/module_tree/test_shared_input_cpu_forward.py` for the real-forward verification gate.

### Ricursive Ripple

`RicursiveQModel` registers `model_type="ricursive"` for Ripple and uses package-owned config, modeling and tokenizer classes. Its `model.layers.#` tree includes attention q/k/v/g/o projections, per-head Q/K norms, four decoder norms (input, post-attention, pre-feedforward, post-feedforward), and MLP gate/up/down projections. Norm leaves remain non-quantized full-plan entries tagged for separate norm tuning (`:!:norm`), not packed linear targets. Full versus sliding attention does not change the quantization target set.

Attention q/k/g declare `in=x`; **v does not**. With value residuals enabled, `self_attn.v` consumes a blend of the first-layer and current hidden states, so sharing its Hessian with q/k/g would be incorrect. As for any definition, declarations alone do not enable shared-input reuse without the verification allowlist.

The port uses the Transformers 5.26 cache and mask APIs for full and sliding attention. `output_attentions=True` computes diagnostic attention probabilities separately and keeps SDPA's output for the forward pass. See the [Ripple implementation](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/ricursive/modeling_ricursive.py).

The bundled model class initializes the tensor-parallel plan before loading weights. For a distributed dense checkpoint load, its `from_pretrained()` accepts `tp_plan="auto"` with a tensor-parallel `device_mesh`. [Parallel plan initialization](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/runtime/model_base.py) · [Ripple distributed load example](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/tests/ricursive_tp_worker.py)

`mlp_chunk_size` is a Ripple model config field with a default of 2048 rows. Set it to zero to disable MLP row chunking. For unlabeled calls, a positive `logits_to_keep` limits how many trailing hidden states reach the LM head. Labeled calls compute the full causal-LM loss and trim only the returned logits. See the [Ripple config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/ricursive/configuration_ricursive.py) and [local-port tests](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/tests/test_ricursive_local_port.py).

## Loading and dispatch

### Public factory methods

```python
@classmethod
def load(
        cls,
        model_id_or_path: Optional[str],
        quantize_config: Optional[QuantizeConfig | Dict] = None,
        placement=None,
        device: Optional[Union[str, torch.device]] = None,
        backend: Union[str, BACKEND] = BACKEND.AUTO,
        profile: Union[str, int, PROFILE] = PROFILE.AUTO,
        trust_remote_code: bool = False,
        allow_remote_adapter: bool = False,
        adapter_revision: Optional[str] = None,
        adapter_sha256: Optional[str] = None,
        fuse: bool = False,
        p2p: Optional[Union[P2PConfig, Dict]] = None,
        **kwargs,
):
```

Source: [`gptqmodel/models/auto.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/auto.py).

`load()` normalizes model IDs/GGUF references, config dictionaries, backend/profile values, and trust settings. It checks supported embedded quantization metadata or quantization config files to choose source-model versus quantized loading. With a new quantization config, recognized native FP8/NVFP4 sources are treated as inputs for new quantization rather than automatically as finished inference checkpoints. Remote-adapter options are rejected on the source-model branch.

| Entry point | Use |
|---|---|
| `GPTQModel.load(...)` | Automatic source/quantized dispatch. A dictionary `quantize_config` is converted to `QuantizeConfig`. |
| `GPTQModel.from_pretrained(model_id_or_path, quantize_config, backend=BACKEND.AUTO, profile=PROFILE.AUTO, trust_remote_code=False, p2p=None, **model_init_kwargs)` | Select a definition and prepare a source model; already-supported quantized configurations may redirect to `from_quantized()`. |
| `GPTQModel.from_quantized(model_id_or_path, placement=None, device=None, backend=BACKEND.AUTO, adapter=None, trust_remote_code=False, allow_remote_adapter=False, adapter_revision=None, adapter_sha256=None, p2p=None, **kwargs)` | Select a definition and load a quantized checkpoint/runtime. |
| `check_and_get_model_definition(model_dir, trust_remote_code=False, **config_load_kwargs)` | Use `load_model_config` to select the config class, then resolve `model_type` case-insensitively. Unknown types fall back to `BaseQModel`. |

The table abbreviates type annotations; the copied `load()` declaration above is the complete public dispatch signature. Do not confuse its `device` and `placement` arguments with quantization worker pools.

### Source-model loader and CheckpointSource

`gptqmodel/models/loader.py` resolves/downloads the local model path, loads and normalizes HF config, registers bundled fused-block replacements, chooses dtype/device, loads the tokenizer through the HF/Tokenicer integration, and checks definition requirements. Its source-loader entry point calls `torch._dynamo.disable()` because quantization is not intended to run through Dynamo/compiled graph capture. A user `attn_implementation` other than `"auto"` is propagated to nested configs by the attention override helper.

With a quantization config, the source model is prepared on CPU (or as a meta shell), not eagerly placed on the quantization accelerator. Set `QuantizeConfig.device` for quantization; passing a separate loader `device` or `placement` while that field is set raises `AttributeError`.

`offload_to_disk=True` is the config default. The lazy path builds a meta shell, converts fused structures through `gptqmodel_torch.defusing`, and constructs a `CheckpointSource` for the selected checkpoint. The source session validates shard paths and headers, and materializes a tensor plan when the looper first needs the matching weights. See [checkpoint-backed materialization](Memory-Offload-and-Multi-GPU#checkpoint-backed-source-materialization).

`shell_module_materialize()` serializes access with the wrapper's lock, supports an explicit `module_path`, and delegates to the checkpoint source. The translator resolves aliases, tied weights and encoded expert layouts. To trace a runtime name back to a checkpoint key, check the model’s conversion rules and GPT-QModel’s [bundled conversion table](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/runtime/conversion_mapping.py). The translator applies scoped submodule renames before the root rules. Direct meta parameters and buffers have a separate materialization entry point.

A recognized meta-shell construction failure can use direct CPU loading. MiMo mixed sources require their checkpoint-backed shell. For ordinary dense inference the loader builds on CPU, then applies the explicit placement or its dense default. See [dense inference and evaluation](Loading-and-Inference#dense-inference-and-evaluation-without-quantization).

### Quantized loader

Before assigning tensors, `WeightLoader` resolves runtime owners and checks for duplicate sources and shape mismatches. Strict loading also checks missing and unexpected names before assigning any tensors. [Assignment planning](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/weight_loader/loader.py)

The quantized path restores the checkpoint quantization config, validates backend/format/device compatibility, creates an HF architecture, defuses where needed, and resolves the effective tree **before** planning replacements. It finds all candidate modules, excludes base modules and ordinary heads, matches declared layer-relative simple-plan paths rather than arbitrary suffixes, and consults `should_quantize_module()`. Quantized embedding endpoints and explicitly quantized heads have separate handling. The checkpoint is then loaded into the appropriate runtime modules and wrapped with `quantized=True`.

External runtimes and specialized formats branch within this loader; the tree does not guarantee a particular inference kernel. See [Loading and Inference](Loading-and-Inference), [Inference Backends](Inference-Backends), and [Kernel Backends Reference](Kernel-Backends-Reference).

### Explicit definitions, not autodetection

An unregistered `model_type` selects `BaseQModel`, but no longer gains a tree inferred from live module names. If neither a class declaration nor an explicitly injected `gptqmodel_effective_module_tree` supplies a tree, normal loading raises `ValueError` stating that no explicit `module_tree` is registered. Add and test a definition rather than relying on the old AutoCompat behavior.

`BaseQModel._auto_detect_module_tree()` remains a diagnostic helper, not a fallback called by `_resolve_effective_module_tree()`. It cannot establish checkpoint ownership, heterogeneous-layer coverage, safe sharing, router exclusions, replay kwargs, or modality boundaries. Follow [Add and validate a new model](Module-Plan-Guide#add-and-validate-a-new-model).

Path lookup is also boundary-aware: `get_module_by_name_prefix()` and `get_module_by_name_suffix()` prefer exact paths, then accept only dotted descendants/suffixes. More than one fallback match raises `ValueError`, rather than selecting whichever module was registered first; `mlp_extra` is not a match for the prefix `mlp`.

## Device and module constants

`gptqmodel/models/_const.py` supplies shared device-family identifiers, not a per-kernel compatibility matrix:

| Enum | Members and serialized values |
|---|---|
| `DEVICE` | `ALL="all"`, `CPU="cpu"`, `CUDA="cuda"`, `XPU="xpu"`, `NPU="npu"`, `MPS="mps"`, `ROCM="rocm"`. |
| `PLATFORM` | `ALL="all"`, `LINUX="linux"`, `WIN32="win32"`, `DARWIN="darwin"`. |

| Constant / helper | Contract |
|---|---|
| `CPU`, `META` | `torch.device("cpu")`, `torch.device("meta")`. Meta represents a shell without materialized tensor storage. |
| `CUDA`, `CUDA_0`, `XPU`, `XPU_0`, `MPS` | Devices `cuda`, `cuda:0`, `xpu`, `xpu:0`, and `mps`. |
| `NPU`, `NPU_0` | Try `npu`/`npu:0`; fall back to `CPU` if Torch cannot construct the device. This does not make CPU an actual NPU. |
| `ROCM` | `torch.device("cuda:0")`; PyTorch HIP shares the CUDA device namespace. |
| `SUPPORTS_MODULE_TYPES` | `[nn.Embedding, nn.Linear, nn.Conv1d, nn.Conv2d, transformers.Conv1D]`; individual algorithms/kernels apply further restrictions. |
| `EXPERT_INDEX_PLACEHOLDER` | `"{expert_index}"`. |
| `DEFAULT_MAX_SHARD_SIZE` | `"4GB"`. |
| `DEVICE.type`, `DEVICE.index` | ROCm reports type `"cuda"`; CUDA/ROCm/XPU/NPU have default index `0`, other enum members return `None`. |
| `DEVICE.to_torch_device()` | Make a concrete device using that type/default index. `ALL` is a selector, not a concrete Torch device to materialize. |
| `normalize_device(type_value)` | Normalize a string, enum, integer, or `torch.device` to a device **family**, discarding a string's explicit index. Integer input selects the available family in CUDA/XPU/NPU/MPS/CPU order; it is not a preserved device ordinal. |
| `get_best_device(backend=BACKEND.AUTO)` | Choose CUDA_0, XPU_0, NPU_0, MPS, then CPU by availability. The function does not choose an inference kernel. |

For backend-specific CUDA architecture, ROCm, operating-system, and dtype limitations, use [Kernel Backends Reference](Kernel-Backends-Reference). The ordinary architecture/loader path here is Torch-based. The Apple Silicon `GPTQModel.quantize_mlx()` entry point in `auto.py` instead lazily delegates to `gptqmodel.quantization.mlx_native.quantize_mlx`; that implementation loads/saves through `mlx_lm.utils` and selects native MLX GPTQ or MLX-LM AWQ without constructing this Torch wrapper.

## Saving and checkpoint preservation

```python
def save(
        self,
        save_dir: str,
        safetensors_metadata: Optional[Dict[str, str]] = None,
        max_shard_size: Optional[Union[int, str]] = DEFAULT_MAX_SHARD_SIZE,
        meta_quantizer: Optional[str] = None,
        eora_path: Optional[str] = None,
        split_by: Optional[str] = None,
        **kwargs,
):
```

Source: [`gptqmodel/models/base.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/base.py).

`save()` dispatches on `self.quantized`. Ordinary quantized models use `save_quantized()`; a model flagged `_model_free_weight_only_replacements_only` uses `save_quantized_embeddings()`. Unquantized wrappers delegate to the underlying Transformers model's `save_pretrained()`.

See [safe repeated export and authenticated shard reuse](Packing-Formats-and-Compatibility#safe-repeated-export-and-authenticated-shard-reuse) for publication and recovery behavior.

| `save()` parameter | Default | Behavior |
|---|---|---|
| `save_dir` | Required | Output directory, created by the quantized writer. |
| `safetensors_metadata` | `None` | Dictionary whose keys/values are normalized to strings; writer sets `format="pt"`. |
| `max_shard_size` | `"4GB"` | Integer bytes or size string; KB/MB/GB/TB/PB are decimal, KiB/MiB/GiB/TiB/PiB and bare K/M/G/T/P are binary. `None` disables the size limit. |
| `meta_quantizer` | `None` | Optional additional `name:version` quantizer fingerprint; invalid formats are warned about. |
| `eora_path` | `None` | Optional adapter output override; otherwise the configured adapter path is used. |
| `split_by` | `None` | `None`, an empty string, or `"none"` keeps shards at the checkpoint root. `"layer"` uses a directory per decoder layer. Unsupported mode strings raise `ValueError`. |

The default maximum shard size is `DEFAULT_MAX_SHARD_SIZE = "4GB"`. Size-based sharding can split a layer group into several files. The specialized weight-only module-replacement writer accepts a narrower set of options and rejects a non-`None` `split_by`.

See the [checkpoint writer and SGLang compatibility](Packing-Formats-and-Compatibility#writer-behavior-and-container-files) for the files produced by `split_by="layer"`. For an existing safetensors checkpoint, the [`reshard()` API](Memory-Offload-and-Multi-GPU#resharding-existing-checkpoints) can create a per-layer layout without loading the model.

The quantized save flow in `writer.py`:

1. Require `self.quantized`, normalize `out_of_model_tensors`, and collect extra prefix tensors as sources.
2. Save `quant_log.csv` when logs are present, record quantizer/config metadata, and derive the export configuration. Already-loaded quantized models can be reconstructed into a save-compatible representation; EXL3 has dedicated tensor-storage handling.
3. Attach `config.quantization_config`, serialize model and generation configuration directly, and save `quantize_config.json`. Runtime attention implementation fields are temporarily stripped and restored. Dynamic rule order is preserved in the serialized model config.
4. For checkpoint-backed shells, restore remaining meta layers/parameters from the source while avoiding overwriting quantized modules with their original dense weights. Gather a state dictionary that can read offloaded storage.
5. Stream ordinary safetensors shards, write an index when multiple files are produced, and clean stale ordinary weight files. Layer-grouped output is currently disabled by the split-mode parser. Kernels without shard support disable the requested sharding. Metadata values are normalized to strings and `format="pt"` is set.
6. Save configured EoRA adapters and copy requested passthrough tensor files. Follow the [checkpoint Python export policy](Packing-Formats-and-Compatibility#writer-behavior-and-container-files) when copying source Python files. Save the tokenizer and then the processor, followed by definition-declared auxiliary files.

The processor is intentionally saved **after** the tokenizer, because its multimodal chat template must not be overwritten by a text-only tokenizer template. Extra tensor prefixes are merged into the main weight stream/index; explicitly copied safetensors files are copied without modifying that index. Use prefixes when tensors must participate in the indexed model weights.

The wrapper's `save_pretrained()` makes the same writer selection and warns when it redirects a quantized model. The module-replacement writer preserves packed endpoints and writes live generation settings for generative models rather than only copying the source checkpoint's generation configuration.

Inkling 2 Mini rebuilds a skipped layer's packed expert container from its original payload. Every leaf must have the same quantization signature, including format, bit width, block size, and storage dtypes. Re-quantized layers stay per projection. A mixed layer is rejected before any re-fusion tensor is created. See the [checkpoint re-fusion contract](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/contracts/model/refusion.md).

<a id="native-exl3-passthrough-and-save-overlays"></a>

### Native EXL3 passthrough

For eligible lazy EXL3 sources, the writer can publish packed replacements alongside untouched native checkpoint entries under their original names, without materializing the rest of the shell. It validates a unique authoritative source mapping, removes the complete replaced native module prefix including obsolete scales, and checks packed tensor census and native/packed collisions. Ambiguous conversion mappings do not silently opt into passthrough. Source shards must remain readable through export.

The writer scopes native passthrough to the loaded model. It keeps entries whose owning module exists or whose source key resolves from a runtime parameter or persistent buffer through checkpoint aliases. This can omit layers above a reduced `num_hidden_layers` and uninstantiated next-token heads from the source index. Retained entries keep their original bytes and dtype. If ownership cannot be determined, all passthrough candidates are kept. See [passthrough ownership scope](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/native-checkpoint-export.md#passthrough-ownership-scope).

`out_of_model_tensors` selectors support prefixes, suffixes, and exact tensor names. Every selected tensor declared by the source safetensors index must be readable. A missing or corrupt shard raises an error. Absent optional prefixes remain optional.

The GLM-5.3 (`Glm5NextQModel`) checkpoint-only MTP layer also declares `enorm`, `hnorm`, `eh_proj`, and `shared_head.norm` as non-quantized owners. These source-representation envelope tensors must survive export even though they are absent from target layers; the non-strict tree permits that difference. See [GLM MTP ownership](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/glm-integrated-mtp.md).

Source: [`gptqmodel/models/writer.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/writer.py). See [native model replay boundaries](Multimodal-and-MoE-Models#bounded-native-source-calibration-and-mtp-replay).

## Usage and adding an architecture

### Inspect an existing definition without loading weights

```python
from types import SimpleNamespace
from gptqmodel import QuantizeConfig
from gptqmodel.models.auto import MODEL_MAP

definition = MODEL_MAP["llama"]
print(definition.extract_layers_node())
print(definition.simple_layer_modules(
    SimpleNamespace(model_type="llama"), QuantizeConfig(bits=4, group_size=128)
))
```

### Add a definition

1. Inspect the actual HF configuration, runtime module names, checkpoint keys, and forward implementation. Identify every repeated layer type, dense/sparse alternative, embedding/output endpoint, and special nonpersistent buffer.
2. Add a class under `gptqmodel/models/definitions/`, inheriting the nearest compatible definition or `BaseQModel`. Supply the correct loader and explicit `module_tree`, in forward order. Set non-strict matching only when optional/heterogeneous paths justify it.
3. Mark routers/norms/skipped projections with `:!`; declare capture-only parents only where replay/scaling needs them. For MoE supply expert counts, expert placeholders, `:moe`, appropriate lifecycle hooks, and nested Defuser roots if necessary.
4. Add the import/export in `definitions/__init__.py` and import the class in `auto.py`; add each exact supported `model_type` to `MODEL_MAP` in `auto.py`. `SUPPORTED_MODELS` is derived from this map, not a second manually maintained list. Version-dependent definitions use explicit import/registration gates.
5. Handle HF/checkpoint naming differences through aliases or `HF_CONVERSION_MAP_REVERSED`; prefer declarative reversed renamings over ad hoc materialization patches. Account for direct-meta buffers, tied weights, and out-of-model tensor prefixes.
6. Implement only the hooks needed for capture and replay. The default `should_quantize_layer()` and `should_quantize_module()` return `True`; override **both** when a layer subclass must remain dense during calibration and checkpoint reconstruction.
7. Validate the tree with tiny real forwards and the existing module-tree tests, then test loading, first-layer capture, quantization, saving, and reloading. Include omitted/dense modules in save/reload checks, not just successfully quantized linears.
8. Add `:in=` metadata only after actual-forward validation and list every verified `model_type` on the concrete class. Update project model documentation when registering support.

For a new model that is genuinely forward/layout compatible with Llama, a minimal starting point is inheritance rather than copying its parser logic. The following names are placeholders, not existing registry entries:

```python
# gptqmodel/models/definitions/new_architecture.py
from .llama import LlamaQModel


class NewArchitectureQModel(LlamaQModel):
    shared_input_verified_model_types = frozenset()
```

```python
# gptqmodel/models/definitions/__init__.py
from .new_architecture import NewArchitectureQModel

# gptqmodel/models/auto.py (after importing the definition)
MODEL_MAP["actual_config_model_type"] = NewArchitectureQModel
```

Replace the inherited tree/loader/hooks when the actual architecture differs. Empty verification keeps sharing disabled until real-forward tests establish its safety; it does not prevent ordinary quantization.

Useful hook points:

| Hook | Default / intended customization |
|---|---|
| `before_model_load(self, model_local_path, load_quantized_model)` | No-op; invoked before HF source construction. |
| `after_model_load(self, model, load_quantized_model)` | Return the model; model-specific structural/config adjustments. |
| `calibration_device_modules` / `calibration_device_module_paths()` | Declare the ordered tuple of dotted paths under `self.model` to stage for initial capture. The tuple defaults to `()`. Override `calibration_device_module_paths()` when the paths depend on the loaded layout. |
| `pre_quantize_generate_hook_start()` / `pre_quantize_generate_hook_end()` | The base hooks materialize the declared modules on `quantize_config.device`, install and remove the outer replay pre-hook when declared, and release staged modules to disk or CPU. Call the base hooks from overrides that use these declarations. |
| `prepare_dataset(...)` | Normalize text rows or, for definitions that set `conversation_calibration = True`, dispatch through `prepare_vlm_calibration_dataset()`. |
| `preprocess_dataset(sample)` | Return the normalized conversation unchanged by default. Override to transform one conversation before batching. |
| `load_processor()` | Return the wrapper's existing processor if available. Otherwise call the definition's loader with the checkpoint path, model config, and underlying tokenizer. |
| `prepare_inputs_for_conversations(cls, processor, conversations)` | Build one batch with Tokenicer's `render_chat()`, which delegates to `processor.apply_chat_template()` on this path. The base call passes `tokenize=True`, `add_generation_prompt=True`, `return_dict=True`, and `return_tensors="pt"`, then applies overrides from `chat_template_kwargs`. |
| `move_input_capture_example(...)`, `finalize_input_capture_example(...)` | Move and normalize examples before initial capture. The base move calls `finalize_input_capture_example(...)` before applying the declared vision cast. |
| `calibration_vision_module` / `calibration_vision_input_keys` | Declare a vision tower path under `self.model` (default `None`) and the tensor keys to cast (default `("pixel_values",)`). The base move uses the tower's dtype, with the first parameter's dtype as fallback, and its first parameter's device when available. Tower lookup only runs for rows that contain a matching tensor. |
| `run_input_capture(...)` | Base calls `model(...)`, or `model.generate(...)` when `INPUT_EMBEDDING_EXTRA_ARGS` is truthy. Overrides can prepare embeddings and call the first language layer directly; capture still stops at its pre-hook. |
| `capture_first_layer_positional_inputs(...)` | Base captures `hidden_states` kwarg or first positional argument. |
| `replay_outer_kwargs` | Declare a tuple of keyword names to capture from the decoder stack that owns the first resolvable layer list returned by `extract_layers_node()`. Defaults to `()`. A declaration makes the first-layer capture model-specific for processor reuse. |
| `capture_first_layer_input_kwargs(...)` | The base hook stores each declared outer kwarg, including `None`, under its private `outer_replay_key(name)` in the batch cache. Call the base hook before adding or adapting definition-specific replay inputs. |
| `prepare_layer_replay_kwargs(...)` | Base returns additional inputs unchanged; override for layer-specific masks/rotary/state. |
| `update_layer_replay_kwargs_from_output(...)` | Base returns layer-input kwargs unchanged; override for cross-layer replay state. |
| `_model_module_tree(model, quantize_config, detector=None)` | Class hook that selects a declared tree for the model's configuration before method-specific overrides apply. Defaults to the class's `module_tree`. |
| `pre_quantize(module, module_path=None)` / `post_quantize(module)` | Materialization/device handling around layer processing. The looper passes the dotted `module_path` when known so lazy loading can look up the layer without scanning the model. Overrides of `pre_quantize` should accept and forward this keyword. |
| `lm_head_pre_quantize_generate_hook(inputs)` | Apply the configured final norm before head quantization. |

For definitions using the base conversation hook, declare processor options in `chat_template_kwargs`. For example, Hunyuan-VL sets `{"processor_kwargs": {"padding": True}}`. The base hook deep-copies the mapping for each batch so mutations by a processor stay local to that call. Override `prepare_inputs_for_conversations()` for custom batch encoding, such as rendering a text prompt and passing media separately with `prepare_text_template_batch()`. [Base hooks](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/base.py) · [VLM calibration flow](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/vlm-calibration-input-normalization.md)

When a definition needs raw model inputs during first-layer capture, it can read the current example from `_layer_type_replay_source` in `capture_first_layer_input_kwargs()`. The base `begin_input_capture_example()` keeps the moved example available until `end_input_capture_example()` clears it. Solar Open 2 and ZDTaichu5 use the base layer-type replay path to prepare attention masks for their declared layer types. [Calibration replay](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/calibration-replay.md#raw-example-inputs-in-definitions)

Initial input capture calls the model-specific release hook and removes its first-layer pre-hook on every exit, including a failing start hook or calibration forward. A cleanup failure is reported without replacing the original capture error; if capture succeeded, a release failure propagates. ERNIE VL releases embeddings, rotary state, the vision tower, and the resampler by attribute name: CPU when disk offload is disabled, disk offload when enabled. For partially materialized meta shells, it moves only real leaves to CPU and leaves meta leaves untouched. All four independent releases are attempted even if one fails. See the [capture cleanup lifecycle](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/input-capture-cleanup-lifecycle.md) and [base capture hooks](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/base.py).

## Granite SWA definitions

`granite_swa` selects `GraniteSWAQModel`, a Llama-derived class with an explicit module tree. Its `model.layers.#` attention projections and `mlp.{gate,up,down}` are quantizable; `self_attn:!` declares ownership of the direct `self_attn.sinks` parameter without quantizing it. Final norm is `model.norm`. The sparse sibling uses the same explicit non-quantized attention-container ownership, so sinks resolve through `ModulePlan.find()` rather than remaining undeclared checkpoint state.

For `granitemoe`, `granitemoeshared`, `granitemoe_swa`, and `granitemoehybrid`, target `mlp` for routed experts and `shared_experts` for the separate shared branch where present. The checkpoint adapters translate `block_sparse_moe` and `shared_mlp` to these names on load and restore the released names on save.

`granitemoe_swa` selects `GraniteMoeSWAQModel`. Bundled expert defusing exposes packed routed experts as `mlp.experts.{expert_index}.{gate,up,down}` before module-plan resolution. The definition uses `dynamic_expert_index="num_local_experts"` and `layer_modules_strict=False`. `shared_experts.input_linear` and `shared_experts.output_linear` are also quantizable. `mlp.router`, layer norms, and attention sinks stay in the source dtype.

Both definitions set `fusable=None`: ordinary quantization support does not admit opt-in projection fusion, whose current executor does not model their per-layer full/sliding-window dispatch and post-attention sink scaling. See [Supported Models](Supported-Models#graniteswaqmodel), the [sparse definition](Supported-Models#granitemoeswaqmodel), and the [real-model module-plan tests](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/tests/module_tree/test_granite_swa_model_tree.py).

## OLMo Hybrid definition

`olmo_hybrid` selects `OlmoHybridQModel`. Its `model.layers.#` stack alternates gated-DeltaNet `linear_attn` and full `self_attn` blocks; `layer_modules_strict=False` skips paths absent from each block shape. Both shapes quantize Q/K/V/O projections and `mlp.{gate,up,down}_proj`; DeltaNet additionally quantizes `g_proj`.

Released OLMo Hybrid checkpoints with a null `rope_parameters.rope_theta` load as published. The native model leaves the rotary embedding unset and full attention skips RoPE. [OLMo Hybrid port](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/olmo_hybrid/modeling_olmo_hybrid.py) · [Attention implementation](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/olmo2/modeling_olmo2.py)

The `linear_attn:!` container owns dense `A_log` and `dt_bias`. Its `a_proj`, `b_proj`, `conv1d`, and `o_norm` remain unquantized, as do full-attention Q/K norms and decoder norms. `pre_lm_head_norm_module="model.norm"` names the final norm. The fusion contract qualifies full-attention QKV and MLP gate/up; the DeltaNet parent is excluded by its native forward semantics. See [Supported Models](Supported-Models#olmohybridqmodel) and the [real-model plan test](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/tests/module_tree/test_olmo_hybrid_model_tree.py).

## Registry reference

`decision_transformer` selects `DecisionTransformerQModel` with a bundled model loader, `require_load_tokenizer=False`, and `calibration_inputs="tensor_kwargs"`. Its `encoder.h.#` GPT-2 decoder attention/MLP projections are quantizable; native root `embed_*`/`predict_*` heads are explicitly materialized for lazy loading. See [tensor-input calibration](Quantization-Lifecycle#tensor-input-models-decision-transformer). The support addition qualifies GPTQ, not AWQ or projection fusion.

In both [SenseNova Loop](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/sensenova_loop.py) and [Qwen-Drive](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen_drive.py), the linear-attention output projection is `linear_attn.out_proj`. Its module-tree entry is `out_proj:2`.

`sensenova_loop` selects `SenseNovaLoopQModel`, with a bundled Qwen3.5-derived model, processor loading, and physical decoder path `model.language_model.layers.#`. `LoopedLayerCaptureMixin` [captures every native forward visit for calibration](Quantization-Lifecycle#stageinputscapture), while the saved model reuses one quantized copy per physical layer. `mhc_attn`/`mhc_ffn` routers are excluded from quantization and must remain FP32; inherited out-of-model preservation retains `mtp.*` tensors. Its explicit `fusable=None` withholds projection fusion pending native-forward qualification. See [the model entry](Supported-Models#sensenovaloopqmodel).

For `llama4` and `llama4_text`, the effective module tree checks the decoder config (including nested `text_config`). When `moe_layers` covers every decoder layer, as in Scout, it removes the absent dense `feed_forward` fallback. Interleaved dense/MoE layouts retain it, and strict module validation remains enabled. This avoids requiring nonexistent dense projections on an all-MoE checkpoint. See the [Llama-4 definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/llama4.py).

Use the [Supported Models index](Supported-Models#index) for current `MODEL_MAP` registrations, including the standalone causal, text-backbone, and audio decoders. The table below records definition and dispatch details. Several model types intentionally share a definition. Consult the method and backend pages for supported combinations.

Task-specific classes are listed in [Hugging Face Integration](HuggingFace-Integration#local-task-entry-points). A legacy JEV checkpoint can select `JevQModel` through its decision sidecar even when `config.json` names its backbone.

The checkpoint translator uses destination projection widths when a conversion splits a fused tensor into unequal-width Q, K and V projections. Lazy materialization also applies declared matrix transposes when the source and destination are square. [Checkpoint translator](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/weight_loader/translate.py)

Checkpoint conversion resolves generated destination names against the bundled model's registered tensor paths. Fused routed experts, including released Qwen3 Omni expert weights, load into the corresponding canonical slots. For Unlimited OCR, this also handles scoped vision-attention Q/K/V destinations specified as projection suffixes. For Idefics2, the released connector weights `model.connector.modality_projection.{gate_proj,up_proj,down_proj}.weight` map to `{gate,up,down}.weight` under the same connector. [Native conversion destinations](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/auto/checkpoint.py) · [Idefics2 coverage](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/tests/test_native_idefics2_checkpoint.py)

The bundled [Apertus 1.5 models](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/apertus/modeling_apertus1p5.py) declare separate config classes for the full model (`Apertus1p5Config`), text decoder (`Apertus1p5TextConfig`) and vision tokenizer (`Apertus1p5VisionTokenizerConfig`).

For BioGPT and GPT-NeoX Japanese, use `set_output_embeddings(new_head)` to replace the projection behind the read-only `lm_head` property. The registered paths are `output_projection` and `embed_out`, respectively.

Direct native checkpoint loading also applies registered conversions within nested port models. This handles the released Qwen2.5-Omni audio tower prefix and fuses Qwen4's released n-gram embedding shards. [CodeGen](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/codegen/modeling_codegen.py) maps `attn.qkv_proj` to `self_attn.fused_qkv` and `attn.out_proj` to `self_attn.out`. Feed-forward key normalization maps CodeGen's `fc_in` and `fc_out` to `up` and `down`, and recognizes projections inside DiffusionGemma's `self_conditioning` and Phi-4-multimodal's `feed_forward_in` and `feed_forward_out`. [Nested checkpoint conversion](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/auto/checkpoint.py) · [Feed-forward key aliases](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/checkpoint_keys.py)

After splitting a fused gate/up projection, the Defuser forward accepts both the bundled `down` leaf and the released Transformers spelling `down_proj`. This covers released Phi-3, Phi-4 audio, and Zamba2 blocks. [Split gate/up forwards](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel_torch/defusing/modeling/runtime_defusion.py)

The bundled Ergo MXFP4 experts decode the stored E8M0 scales on the weight's device, including when the active accelerator context belongs to a different device. [Ergo routed experts](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/ergo/modeling_ergo.py)

The bundled Nanbeige model uses each layer's configured residual-stream count when converting hidden states between layers. [Nanbeige stream handling](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/nanbeige/modeling_nanbeige.py)

`check_and_get_model_definition()` uses exact/case-folded lookup, so historical `RefinedWeb`/`RefinedWebModel` capitalization now resolves. Both `unlimited_ocr` (the real configuration spelling) and legacy `unlimited-ocr` map to `UnlimitedOCRQModel`. The standard `kimi_linear` layout selects `KimiLinearNativeQModel` for ordinary calibration. Configurations with `use_attn_residuals=True` or non-None `attn_res_block_size` select the legacy K3/Linear definition, whose `quantize()` raises `NotImplementedError` because it requires explicit `prefix_sum` and `block_residual` continuation. `kimi_k3` inherits that rejection. See [supported Kimi layouts](Supported-Models#kimilinearnativeqmodel) and [native-source calibration boundaries](Multimodal-and-MoE-Models#bounded-native-source-calibration-and-mtp-replay).

Every `MODEL_MAP` definition now declares a `loader`: a `LocalModelLoader` (`gptqmodel/models/local.py`) naming package-owned `config_class`, `model_class` and optional `processor_class`/`tokenizer_class` under `gptqmodel/models/ports/`, including models Transformers implements natively (for example `Qwen3QModel.loader = Qwen3Loader()`). The loader never reads checkpoint `auto_map`. Ports target the Transformers 5.26 ABI, import no `transformers.models.*` and carry no backward-compatibility code; `tests/test_model_port_policy.py` enforces this. See the [port policy](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/docs/transformers5-model-ports.md).

Other load-time handling includes class-name/`config.architectures` checkpoint-conversion lookup after model-type lookup, Nemotron-H's `model.layers` root, and reconstruction of non-persistent buffers after lazy loading. GLM-ASR uses `AutoModelForMultimodalLM`, `model.language_model.layers` and a top-level `lm_head`. DeepSeek-V4 materializes target layers eagerly for GPTQ/AWQ/RTN while preserving EXL3's packed boundary. HRM-Text captures real recurrent invocations rather than replaying a flattened stack once. See [calibration lifecycle](Quantization-Lifecycle#stageinputscapture).

LFM2-MoE declares `self_attn.out`, the defused `mlp.experts.{expert_index}.{gate,up,down}` projections, and the dense `mlp.{gate,up,down}` fallback. Its norm before the language head is `model.embedding_norm`. The bundled Jamba and LFM2-MoE configs both use `layers.*.mlp.experts` for expert-parallel dispatch, with grouped GEMM entries at `layers.*.mlp.experts.gate_up_proj` and `layers.*.mlp.experts.down` for the fused expert tensors. [LFM2-MoE definition](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/lfm2_moe.py) · [Jamba config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/jamba/configuration_jamba.py) · [LFM2-MoE config](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/ports/native/lfm2_moe/configuration_lfm2_moe.py)

[SDAR](Supported-Models#sdarqmodel) uses `model.layers.#` and maps the checkpoint’s `model.norm` to `model.final_layernorm`. During calibration, `run_input_capture()` counts nonpadding tokens in the 2-D attention mask to form eight-token blocks. Each token can attend to its entire block and all earlier blocks, so left padding preserves the block boundaries.

OLMo (`olmo`) and Helium (`helium`) reuse `LlamaQModel`: `model.layers.#` contains `self_attn.{q,k,v,out}` and `mlp.{gate,up,down}`, with final norm `model.norm`. Neither alias is in that class's `shared_input_verified_model_types` allowlist in this revision; registration does not opt them into shared-input Hessian reuse. Original OLMo has parameter-free norms, so selecting them for norm tuning fails the trainable-gain requirement. See `tests/test_olmo_helium_support.py` for the registry, layout, and norm contracts.

Gemma 2, Gemma 3 text/multimodal, and OLMo 2 have explicit decoder trees so checkpoint-owned normalization weights resolve through `ModulePlan.find()` while staying unquantized. Gemma 2 declares its pre/post-feed-forward norms; Gemma 3 additionally declares per-head Q/K norms, and its multimodal definition reuses the text decoder leaves. `olmo2` now maps to `Olmo2QModel`, with Q/K norms and post-attention/post-feed-forward norms but no pre-attention `input_layernorm`. It declares shared-input verification for `olmo2` and final norm `model.norm`. Attention and MLP projection groups remain quantizable. The [Gemma/OLMo family coverage test](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/tests/module_tree/test_gemma_olmo_family_plan_coverage.py) checks real meta-model weight owners and plan consumers.

| `model_type` | Definition | Implementation | Registration |
|---|---|---|---|
| `afmoe` | `AfMoeQModel` | [`gptqmodel/models/definitions/afmoe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/afmoe.py) | Static |
| `agnes` | `AgnesQModel` | [`gptqmodel/models/definitions/agnes.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/agnes.py) | Static |
| `apertus` | `ApertusQModel` | [`gptqmodel/models/definitions/apertus.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/apertus.py) | Static |
| `apertus1p5` | `Apertus1p5QModel` | [`gptqmodel/models/definitions/apertus.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/apertus.py) | Static |
| `apertus1p5_text` | `Apertus1p5TextQModel` | [`gptqmodel/models/definitions/apertus.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/apertus.py) | Static |
| `axk2` | `AXK2QModel` | [`gptqmodel/models/definitions/axk2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/axk2.py) | Static |
| `baichuan` | `BaiChuanQModel` | [`gptqmodel/models/definitions/baichuan.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/baichuan.py) | Static |
| `bailing_hybrid` | `BailingMoeQModel` | [`gptqmodel/models/definitions/bailing_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/bailing_moe.py) | Static |
| `bailing_moe` | `BailingMoeQModel` | [`gptqmodel/models/definitions/bailing_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/bailing_moe.py) | Static |
| `bloom` | `BloomQModel` | [`gptqmodel/models/definitions/bloom.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/bloom.py) | Static |
| `brumby` | `BrumbyQModel` | [`gptqmodel/models/definitions/brumby.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/brumby.py) | Static |
| `chatglm` | `ChatGLMQModel` | [`gptqmodel/models/definitions/chatglm.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/chatglm.py) | Static |
| `clover_moe` | `CloverMoeQModel` | [`gptqmodel/models/definitions/clover_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/clover_moe.py) | Static |
| `codegen` | `CodeGenQModel` | [`gptqmodel/models/definitions/codegen.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/codegen.py) | Static |
| `cohere` | `LlamaQModel` | [`gptqmodel/models/definitions/llama.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/llama.py) | Static |
| `cohere2` | `LlamaQModel` | [`gptqmodel/models/definitions/llama.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/llama.py) | Static |
| `cohere2_moe` | `Cohere2MoeQModel` | [`gptqmodel/models/definitions/cohere2_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/cohere2_moe.py) | Static |
| `cohere_asr_v2` | `CohereAsrV2QModel` | [`gptqmodel/models/definitions/cohere_asr_v2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/cohere_asr_v2.py) | Static |
| `cohere_compass` | `CohereCompassQModel` | [`gptqmodel/models/definitions/cohere_compass.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/cohere_compass.py) | Static |
| `dbrx` | `DbrxQModel` | [`gptqmodel/models/definitions/dbrx.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/dbrx.py) | Static |
| `dbrx_converted` | `DbrxConvertedQModel` | [`gptqmodel/models/definitions/dbrx_converted.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/dbrx_converted.py) | Static |
| `deci` | `DeciLMQModel` | [`gptqmodel/models/definitions/decilm.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/decilm.py) | Static |
| `decision_transformer` | `DecisionTransformerQModel` | [`gptqmodel/models/definitions/decision_transformer.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/decision_transformer.py) | Static; tensor calibration |
| `deepseek_ocr2` | `DeepSeekOCR2QModel` | [`gptqmodel/models/definitions/deepseek_ocr2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/deepseek_ocr2.py) | Static |
| `deepseek_v2` | `DeepSeekV2QModel` | [`gptqmodel/models/definitions/deepseek_v2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/deepseek_v2.py) | Static |
| `deepseek_v3` | `DeepSeekV3QModel` | [`gptqmodel/models/definitions/deepseek_v3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/deepseek_v3.py) | Static |
| `deepseek_v32` | `DeepSeekV32QModel` | [`gptqmodel/models/definitions/deepseek_v32.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/deepseek_v32.py) | Static |
| `deepseek_v4` | `DeepSeekV4QModel` | [`gptqmodel/models/definitions/deepseek_v4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/deepseek_v4.py) | Static |
| `deepseek_v41` | `DeepSeekV41FlashQModel` | [`gptqmodel/models/definitions/deepseek_v41_flash.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/deepseek_v41_flash.py) | Dedicated loader, selected-projection GPTQ, and routed-expert EXL3 (`q4nx`, `3inst`, `mcg`, `mul1`). See [checkpoint ownership](DeepSeek-V4.1-Flash-Module-Inventory#translating-evidence-into-definition-tags). |
| `deepseek_vl` | `DeepSeekVLQModel` | [`gptqmodel/models/definitions/deepseek_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/deepseek_vl.py) | Static |
| `deepseek_vl_v2` | `DeepSeekVLV2QModel` | [`gptqmodel/models/definitions/deepseek_vl_v2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/deepseek_vl_v2.py) | Static |
| `diffusion_gemma` | `DiffusionGemmaQModel` | [`gptqmodel/models/definitions/diffusion_gemma.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/diffusion_gemma.py) | Static |
| `dory` | `DoryQModel` | [`gptqmodel/models/definitions/dory.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/dory.py) | Static |
| `dots1` | `Dots1QModel` | [`gptqmodel/models/definitions/dots1.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/dots1.py) | Static |
| `dots3_note` | `Dots3NoteQModel` | [`gptqmodel/models/definitions/dots3_note.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/dots3_note.py) | Static |
| `dots_ocr` | `DotsOCRQModel` | [`gptqmodel/models/definitions/dots_ocr.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/dots_ocr.py) | Static |
| `dream` | `DreamQModel` | [`gptqmodel/models/definitions/dream.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/dream.py) | Static |
| `ergo` | `ErgoQModel` | [`gptqmodel/models/definitions/ergo.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ergo.py) | Static |
| `ernie4_5` | `Ernie4_5QModel` | [`gptqmodel/models/definitions/ernie4_5.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ernie4_5.py) | Static |
| `ernie4_5_moe` | `Ernie4_5_MoeQModel` | [`gptqmodel/models/definitions/ernie4_5_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ernie4_5_moe.py) | Static |
| `ernie4_5_moe_vl` | `Ernie4_5_VLMoeQModel` | [`gptqmodel/models/definitions/ernie4_5_vl_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ernie4_5_vl_moe.py) | Static |
| `ernie4_5_vl_moe` | `Ernie4_5_VLMoeQModel` | [`gptqmodel/models/definitions/ernie4_5_vl_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ernie4_5_vl_moe.py) | Static |
| `ernie5_5_moe` | `Ernie5_5QModel` | [`gptqmodel/models/definitions/ernie5_5.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ernie5_5.py) | Static |
| `exaone` | `ExaOneQModel` | [`gptqmodel/models/definitions/exaone.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/exaone.py) | Static |
| `exaone4` | `Exaone4QModel` | [`gptqmodel/models/definitions/exaone4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/exaone4.py) | Static |
| `exaone4_5` | `Exaone4_5QModel` | [`gptqmodel/models/definitions/exaone4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/exaone4.py) | Static |
| `exaone4_5_text` | `Exaone4QModel` | [`gptqmodel/models/definitions/exaone4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/exaone4.py) | Static |
| `falcon` | `FalconQModel` | [`gptqmodel/models/definitions/rw.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/rw.py) | [Config-selected norm layout](Supported-Models#falconqmodel) |
| `falcon_h1` | `FalconH1QModel` | [`gptqmodel/models/definitions/falcon_h1.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/falcon_h1.py) | Static |
| `falcon_mamba` | `FalconMambaQModel` | [`gptqmodel/models/definitions/falcon_mamba.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/falcon_mamba.py) | Static |
| `flint` | `FlintQModel` | [`gptqmodel/models/definitions/flint.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/flint.py) | Static |
| `gemma` | `LlamaQModel` | [`gptqmodel/models/definitions/llama.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/llama.py) | Static |
| `gemma2` | `Gemma2QModel` | [`gptqmodel/models/definitions/gemma2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gemma2.py) | Static |
| `gemma3` | `Gemma3ForConditionalGenerationGPTQ` | [`gptqmodel/models/definitions/gemma3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gemma3.py) | Static |
| `gemma3_text` | `Gemma3QModel` | [`gptqmodel/models/definitions/gemma3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gemma3.py) | Static |
| `gemma3n` | `Gemma3nForConditionalGenerationGPTQ` | [`gptqmodel/models/definitions/gemma3n.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gemma3n.py) | Static |
| `gemma3n_text` | `Gemma3nTextQModel` | [`gptqmodel/models/definitions/gemma3n.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gemma3n.py) | Static |
| `gemma4` | `Gemma4ForConditionalGenerationGPTQ` | [`gptqmodel/models/definitions/gemma4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gemma4.py) | Static |
| `gemma4_assistant` | `Gemma4AssistantQModel` | [`gptqmodel/models/definitions/gemma4_assistant.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gemma4_assistant.py) | Static |
| `gemma4_text` | `Gemma4TextQModel` | [`gptqmodel/models/definitions/gemma4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gemma4.py) | Static |
| `gemma4_unified` | `Gemma4UnifiedForConditionalGenerationGPTQ` | [`gptqmodel/models/definitions/gemma4_unified.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gemma4_unified.py) | Static |
| `gemma4_unified_assistant` | `Gemma4UnifiedAssistantQModel` | [`gptqmodel/models/definitions/gemma4_assistant.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gemma4_assistant.py) | Static |
| `gemma4_unified_text` | `Gemma4UnifiedTextQModel` | [`gptqmodel/models/definitions/gemma4_unified.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gemma4_unified.py) | Static |
| `gigachat3_5` | `GigaChat35QModel` | [`gptqmodel/models/definitions/gigachat35.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gigachat35.py) | Static |
| `gigachat4` | `GigaChat4QModel` | [`gptqmodel/models/definitions/gigachat4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gigachat4.py) | Static |
| `glm` | `GlmQModel` | [`gptqmodel/models/definitions/glm.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/glm.py) | Static |
| `glm4` | `GlmQModel` | [`gptqmodel/models/definitions/glm.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/glm.py) | Static |
| `glm4_moe` | `GLM4MoEGPTQ` | [`gptqmodel/models/definitions/glm4_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/glm4_moe.py) | Static |
| `glm4_moe_lite` | `Glm4MoeLiteQModel` | [`gptqmodel/models/definitions/glm4_moe_lite.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/glm4_moe_lite.py) | Static |
| `glm4v` | `Glm4vGPTQ` | [`gptqmodel/models/definitions/glm4v.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/glm4v.py) | Static |
| `glm4v_moe` | `Glm4vMoeQModel` | [`gptqmodel/models/definitions/glm4v_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/glm4v_moe.py) | Static |
| `glm4v_moe_text` | `Glm4vMoeTextQModel` | [`gptqmodel/models/definitions/glm4v_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/glm4v_moe.py) | Static |
| `glm5_next` | `Glm5NextQModel` | [`gptqmodel/models/definitions/glm5_next.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/glm5_next.py) | Static |
| `glm_moe_dsa` | `GlmMoeDsaQModel` | [`gptqmodel/models/definitions/glm_moe_dsa.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/glm_moe_dsa.py) | Static |
| `glm_ocr` | `GlmOCRGPTQ` | [`gptqmodel/models/definitions/glm_ocr.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/glm_ocr.py) | Static |
| `glmasr` | `GlmASRGPTQ` | [`gptqmodel/models/definitions/glmasr.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/glmasr.py) | Static |
| `gpt2` | `GPT2QModel` | [`gptqmodel/models/definitions/gpt2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gpt2.py) | Static |
| `gpt_bigcode` | `GptBigCodeQModel` | [`gptqmodel/models/definitions/gpt_bigcode.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gpt_bigcode.py) | Static |
| `gpt_neo` | `GptNeoQModel` | [`gptqmodel/models/definitions/gpt_neo.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gpt_neo.py) | Static |
| `gpt_neox` | `GPTNeoXQModel` | [`gptqmodel/models/definitions/gpt_neox.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gpt_neox.py) | Static |
| `gpt_oss` | `GPTOSSGPTQ` | [`gptqmodel/models/definitions/gpt_oss.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gpt_oss.py) | Static |
| `gpt_pangu` | `PanguAlphaQModel` | [`gptqmodel/models/definitions/pangu_alpha.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/pangu_alpha.py) | Static |
| `gptj` | `GptJQModel` | [`gptqmodel/models/definitions/gptj.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/gptj.py) | Static |
| `granite` | `LlamaQModel` | [`gptqmodel/models/definitions/llama.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/llama.py) | Static |
| `granite_docling` | `GraniteDoclingQModel` | [`gptqmodel/models/definitions/granite_docling.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/granite_docling.py) | Static |
| `granite_swa` | `GraniteSWAQModel` | [`gptqmodel/models/definitions/granite_swa.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/granite_swa.py) | Static |
| `granitemoe` | `GraniteMoeQModel` | [`gptqmodel/models/definitions/granitemoe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/granitemoe.py) | Static |
| `granitemoehybrid` | `GraniteMoeHybridQModel` | [`gptqmodel/models/definitions/granitemoehybrid.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/granitemoehybrid.py) | Static |
| `granitemoe_swa` | `GraniteMoeSWAQModel` | [`gptqmodel/models/definitions/granitemoe_swa.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/granitemoe_swa.py) | Static |
| `grinmoe` | `GrinMoeQModel` | [`gptqmodel/models/definitions/grinmoe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/grinmoe.py) | Static |
| `helium` | `LlamaQModel` | [`gptqmodel/models/definitions/llama.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/llama.py) | Static |
| `hrm_text` | `HrmTextQModel` | [`gptqmodel/models/definitions/hrm_text.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/hrm_text.py) | Static |
| `hunyuan_v1_dense` | `HunYuanDenseV1QModel` | [`gptqmodel/models/definitions/hunyuan_v1_dense.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/hunyuan_v1_dense.py) | Static |
| `hunyuan_v1_moe` | `HunYuanMoEV1QModel` | [`gptqmodel/models/definitions/hunyuan_v1_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/hunyuan_v1_moe.py) | Static |
| `hunyuan_vl` | `HunYuanVLQModel` | [`gptqmodel/models/definitions/hunyuan_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/hunyuan_vl.py) | Static |
| `hy_v3` | `HYV3QModel` | [`gptqmodel/models/definitions/hy_v3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/hy_v3.py) | Static |
| `hy_v4_vl` | `HYV4VLQModel` | [`gptqmodel/models/definitions/hy_v4_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/hy_v4_vl.py) | Static |
| `hymba` | `HymbaQModel` | [`gptqmodel/models/definitions/hymba.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/hymba.py) | Static |
| `inkling2` | `Inkling2QModel` | [`gptqmodel/models/definitions/inkling2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/inkling2.py) | Static |
| `inkling2_loop` | `Inkling2LoopQModel` | [`gptqmodel/models/definitions/inkling2_loop.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/inkling2_loop.py) | Static |
| `inkling_mm_model` | `InklingMMQModel` | [`gptqmodel/models/definitions/inkling.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/inkling.py) | Static |
| `instella` | `InstellaQModel` | [`gptqmodel/models/definitions/instella.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/instella.py) | Static |
| `intern_s2_preview` | `InternS2PreviewQModel` | [`gptqmodel/models/definitions/intern_s2_preview.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/intern_s2_preview.py) | Static |
| `internlm` | `InternLMQModel` | [`gptqmodel/models/definitions/internlm.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/internlm.py) | Static |
| `internlm2` | `InternLM2QModel` | [`gptqmodel/models/definitions/internlm2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/internlm2.py) | Static |
| `internlm3` | `InternLM3QModel` | [`gptqmodel/models/definitions/language_variants.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/language_variants.py) | Static |
| `interns1` | `InternS1QModel` | [`gptqmodel/models/definitions/interns1.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/interns1.py) | Static |
| `interns2_mobius` | `InternS2MobiusQModel` | [`gptqmodel/models/definitions/interns2_mobius.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/interns2_mobius.py) | Static |
| `internvl` | `InternVLQModel` | [`gptqmodel/models/definitions/internvl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/internvl.py) | Static |
| `internvl_chat` | `InternVLChatQModel` | [`gptqmodel/models/definitions/internvl_chat.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/internvl_chat.py) | Static |
| `iquestcoder` | `IQuestCoderQModel` | [`gptqmodel/models/definitions/language_variants.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/language_variants.py) | Static |
| `iquestloopcoder` | `IQuestLoopCoderQModel` | [`gptqmodel/models/definitions/iquestloopcoder.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/iquestloopcoder.py) | Static |
| `jamba` | `JambaQModel` | [`gptqmodel/models/definitions/jamba.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/jamba.py) | Static |
| `jev` | `JevQModel` | [`gptqmodel/models/definitions/jev.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/jev.py) | Static |
| `k2_horizon` | `K2HorizonQModel` | [`gptqmodel/models/definitions/k2_horizon.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/k2_horizon.py) | Static |
| `kimi_k2` | `DeepSeekV3QModel` | [`gptqmodel/models/definitions/deepseek_v3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/deepseek_v3.py) | Static |
| `kimi_k25` | `KimiK25QModel` | [`gptqmodel/models/definitions/kimi_k25.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/kimi_k25.py) | Static |
| `kimi_k3` | `KimiK3QModel` | [`gptqmodel/models/definitions/kimi_k3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/kimi_k3.py) | Static. `quantize()` raises `NotImplementedError`. |
| `kimi_linear` | `KimiLinearNativeQModel` / legacy `KimiLinearQModel` | [`gptqmodel/models/definitions/kimi_linear.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/kimi_linear.py), [`kimi_k3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/kimi_k3.py) | Native Transformers layout uses ordinary looper. AttnRes config raises `NotImplementedError` on `quantize()`. |
| `kimi_vl` | `KimiVLQModel` | [`gptqmodel/models/definitions/kimi_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/kimi_vl.py) | Static |
| `klear` | `KlearQModel` | [`gptqmodel/models/definitions/klear.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/klear.py) | Static |
| `kolibri1_1` | `Kolibri1_1QModel` | [`gptqmodel/models/definitions/kolibri1_1.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/kolibri1_1.py) | Static |
| `laguna` | `LagunaQModel` | [`gptqmodel/models/definitions/laguna.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/laguna.py) | Static |
| `lara_mini` | `LaraMiniQModel` | [`gptqmodel/models/definitions/lara_mini.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/lara_mini.py) | Static |
| `lfm2` | `LFM2QModel` | [`gptqmodel/models/definitions/lfm2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/lfm2.py) | Static |
| `lfm2_moe` | `LFM2MoeQModel` | [`gptqmodel/models/definitions/lfm2_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/lfm2_moe.py) | Static |
| `lfm2_vl` | `LFM2VLQModel` | [`gptqmodel/models/definitions/lfm2_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/lfm2_vl.py) | Static |
| `lfm3` | `LFM3QModel` | [`gptqmodel/models/definitions/lfm3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/lfm3.py) | Static |
| `lfm3_omni` | `LFM3OmniQModel` | [`gptqmodel/models/definitions/lfm3_omni.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/lfm3_omni.py) | Static |
| `lfm3_vl` | `LFM3VLQModel` | [`gptqmodel/models/definitions/lfm3_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/lfm3_vl.py) | Static |
| `llada2_moe` | `LLaDA2MoeQModel` | [`gptqmodel/models/definitions/llada2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/llada2.py) | Static |
| `llama` | `LlamaQModel` | [`gptqmodel/models/definitions/llama.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/llama.py) | Static |
| `llama4` | `Llama4QModel` | [`gptqmodel/models/definitions/llama4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/llama4.py) | Static |
| `llama4_text` | `Llama4TextQModel` | [`gptqmodel/models/definitions/llama4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/llama4.py) | Static |
| `llava` | `LlavaQModel` | [`gptqmodel/models/definitions/llava.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/llava.py) | Static |
| `llava_onevision1_5` | `LlavaOnevision15QModel` | [`gptqmodel/models/definitions/llava_onevision1_5.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/llava_onevision1_5.py) | Static |
| `llava_qwen2` | `LlavaQwen2QModel` | [`gptqmodel/models/definitions/llava_qwen2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/llava_qwen2.py) | Static |
| `locateanything` | `LocateAnythingQModel` | [`gptqmodel/models/definitions/locateanything.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/locateanything.py) | Static |
| `longcat_flash` | `LongCatFlashQModel` | [`gptqmodel/models/definitions/longcat_flash.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/longcat_flash.py) | Static |
| `longllama` | `LlamaQModel` | [`gptqmodel/models/definitions/llama.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/llama.py) | Static |
| `mage_vl` | `MageVLQModel` | [`gptqmodel/models/definitions/mage_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mage_vl.py) | Static |
| `marin` | `Qwen3QModel` | [`gptqmodel/models/definitions/qwen3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3.py) | Static |
| `mimo` | `MimoQModel` | [`gptqmodel/models/definitions/mimo.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mimo.py) | Static |
| `mimo_v2` | `MimoV2QModel` | [`gptqmodel/models/definitions/mimo_v2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mimo_v2.py) | Static |
| `mimo_v2_flash` | `MimoV2FlashQModel` | [`gptqmodel/models/definitions/mimo_v2_flash.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mimo_v2_flash.py) | Native Transformers text decoder; generic expert defusion |
| `minicpm` | `MiniCPMGPTQ` | [`gptqmodel/models/definitions/minicpm.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/minicpm.py) | Static |
| `minicpm3` | `MiniCpm3QModel` | [`gptqmodel/models/definitions/minicpm3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/minicpm3.py) | Static |
| `minicpm5_moe` | `MiniCPM5MoeQModel` | [`gptqmodel/models/definitions/minicpm5_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/minicpm5_moe.py) | Static |
| `minicpm_sala` | `MiniCPMSALAQModel` | [`gptqmodel/models/definitions/minicpm_sala.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/minicpm_sala.py) | Static |
| `minicpmo` | `MiniCPMOQModel` | [`gptqmodel/models/definitions/minicpm_o.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/minicpm_o.py) | Static |
| `minicpmv` | `MiniCPMVQModel` | [`gptqmodel/models/definitions/minicpmv.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/minicpmv.py) | Static |
| `minicpmv4_6` | `MiniCPMV4_6QModel` | [`gptqmodel/models/definitions/minicpmv_4_6.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/minicpmv_4_6.py) | Static |
| `minimax` | `MiniMaxQModel` | [`gptqmodel/models/definitions/minimax_m2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/minimax_m2.py) | Static |
| `minimax_m2` | `MiniMaxM2GPTQ` | [`gptqmodel/models/definitions/minimax_m2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/minimax_m2.py) | Static |
| `minimax_m3_vl` | `MiniMaxM3VLGPTQ` | [`gptqmodel/models/definitions/minimax_m3_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/minimax_m3_vl.py) | Static |
| `ministral3` | `Ministral3GPTQ` | [`gptqmodel/models/definitions/ministral3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ministral3.py) | Static |
| `mistral` | `LlamaQModel` | [`gptqmodel/models/definitions/llama.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/llama.py) | Static |
| `mistral3` | `Mistral3GPTQ` | [`gptqmodel/models/definitions/mistral3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mistral3.py) | Static |
| `mistral_large4` | `MistralLarge4QModel` | [`gptqmodel/models/definitions/mistral_large4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mistral_large4.py) | Static |
| `mixtral` | `MixtralQModel` | [`gptqmodel/models/definitions/mixtral.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mixtral.py) | Static |
| `mllama` | `MLlamaQModel` | [`gptqmodel/models/definitions/mllama.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mllama.py) | Static |
| `mllama_text_model` | `MLlamaTextQModel` | [`gptqmodel/models/definitions/mllama.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mllama.py) | Static |
| `mobilellm` | `MobileLLMQModel` | [`gptqmodel/models/definitions/mobilellm.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mobilellm.py) | Static |
| `molmo3` | `Molmo3QModel` | [`gptqmodel/models/definitions/molmo3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/molmo3.py) | Static |
| `moss` | `MossQModel` | [`gptqmodel/models/definitions/moss.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/moss.py) | Static |
| `mpt` | `MptQModel` | [`gptqmodel/models/definitions/mpt.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/mpt.py) | Static |
| `muse_glimmer` | `MuseGlimmerQModel` | [`gptqmodel/models/definitions/muse_glimmer.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/muse_glimmer.py) | Static |
| `musicgen` | `MusicgenCompositeQModel` | [`gptqmodel/models/definitions/musicgen.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/musicgen.py) | Static |
| `musicgen_melody` | `MusicgenMelodyCompositeQModel` | [`gptqmodel/models/definitions/musicgen.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/musicgen.py) | Static |
| `nanbeige` | `NanbeigeQModel` | [`gptqmodel/models/definitions/nanbeige.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/nanbeige.py) | Static |
| `nemotron-nas` | `DeciLMQModel` | [`gptqmodel/models/definitions/decilm.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/decilm.py) | Static |
| `nemotron_h` | `NemotronHQModel` | [`gptqmodel/models/definitions/nemotron_h.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/nemotron_h.py) | Static |
| `nemotron_h_puzzle` | `NemotronHPuzzleQModel` | [`gptqmodel/models/definitions/nemotron_h_puzzle.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/nemotron_h_puzzle.py) | Static |
| `nemotron_labs_diffusion` | `NemotronLabsDiffusionQModel` | [`gptqmodel/models/definitions/nemotron_labs_diffusion.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/nemotron_labs_diffusion.py) | Static |
| `nemotron_parse` | `NemotronParseQModel` | [`gptqmodel/models/definitions/nemotron_parse.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/nemotron_parse.py) | Static |
| `nemotronh_nano_omni_reasoning_v3` | `NemotronOmniQModel` | [`gptqmodel/models/definitions/nemotron_omni.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/nemotron_omni.py) | Static |
| `olmo` | `LlamaQModel` | [`gptqmodel/models/definitions/llama.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/llama.py) | Static |
| `olmo2` | `Olmo2QModel` | [`gptqmodel/models/definitions/olmo2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/olmo2.py) | Static |
| `olmo3` | `Olmo3QModel` | [`gptqmodel/models/definitions/olmo3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/olmo3.py) | Static |
| `olmo_hybrid` | `OlmoHybridQModel` | [`gptqmodel/models/definitions/olmo_hybrid.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/olmo_hybrid.py) | Static |
| `olmoe` | `OlmoeQModel` | [`gptqmodel/models/definitions/olmoe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/olmoe.py) | Static |
| `omniasr` | `OmniASRQModel` | [`gptqmodel/models/definitions/omniasr.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/omniasr.py) | Static |
| `openvla` | `OpenVLAQModel` | [`gptqmodel/models/definitions/openvla.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/openvla.py) | Static |
| `opt` | `OptQModel` | [`gptqmodel/models/definitions/opt.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/opt.py) | Static |
| `ouro` | `OuroQModel` | [`gptqmodel/models/definitions/ouro.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ouro.py) | Static |
| `ovis` | `OvisQModel` | [`gptqmodel/models/definitions/ovis.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ovis.py) | Static |
| `ovis2` | `Ovis2QModel` | [`gptqmodel/models/definitions/ovis2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ovis2.py) | Static |
| `ovis2_5` | `Ovis2_5QModel` | [`gptqmodel/models/definitions/ovis2_5.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ovis2_5.py) | Static |
| `ovis2_6_moe` | `Ovis2_6_MoeQModel` | [`gptqmodel/models/definitions/ovis2_6_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ovis2_6_moe.py) | Static |
| `ovis2_6_next` | `Ovis2_6_NextQModel` | [`gptqmodel/models/definitions/ovis2_6_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ovis2_6_moe.py) | Static |
| `paddleocr_vl` | `PaddleOCRVLQModel` | [`gptqmodel/models/definitions/paddleocr_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/paddleocr_vl.py) | Static |
| `paligemma` | `PaliGemmaQModel` | [`gptqmodel/models/definitions/paligemma.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/paligemma.py) | Static |
| `param2moe` | `Param2MoeQModel` | [`gptqmodel/models/definitions/language_variants.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/language_variants.py) | Static |
| `phi` | `PhiQModel` | [`gptqmodel/models/definitions/phi.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/phi.py) | Static |
| `phi3` | `Phi3QModel` | [`gptqmodel/models/definitions/phi3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/phi3.py) | Static |
| `phi3_v` | `Phi3VQModel` | [`gptqmodel/models/definitions/phi3_v.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/phi3_v.py) | Static |
| `phi3small` | `Phi3SmallQModel` | [`gptqmodel/models/definitions/phi3small.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/phi3small.py) | Static |
| `phi4mm` | `Phi4MMGPTQ` | [`gptqmodel/models/definitions/phi4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/phi4.py) | Static |
| `phimoe` | `PhiMoEGPTQForCausalLM` | [`gptqmodel/models/definitions/phi3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/phi3.py) | Static |
| `plamo3` | `Plamo3QModel` | [`gptqmodel/models/definitions/plamo3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/plamo3.py) | Static |
| `qwen` | `QwenQModel` | [`gptqmodel/models/definitions/qwen.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen.py) | Static |
| `qwen2` | `Qwen2QModel` | [`gptqmodel/models/definitions/qwen2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen2.py) | Static |
| `qwen2_5_omni` | `Qwen2_5_OmniGPTQ` | [`gptqmodel/models/definitions/qwen2_5_omni.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen2_5_omni.py) | Static |
| `qwen2_5_vl` | `Qwen2_5_VLQModel` | [`gptqmodel/models/definitions/qwen2_5_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen2_5_vl.py) | Static |
| `qwen2_5_vl_text` | `Qwen2_5_VLTextQModel` | [`gptqmodel/models/definitions/qwen2_5_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen2_5_vl.py) | Static |
| `qwen2_audio` | `Qwen2AudioGPTQ` | [`gptqmodel/models/definitions/qwen2_audio.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen2_audio.py) | Static |
| `qwen2_moe` | `Qwen2MoeQModel` | [`gptqmodel/models/definitions/qwen2_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen2_moe.py) | Static |
| `qwen2_vl` | `Qwen2VLQModel` | [`gptqmodel/models/definitions/qwen2_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen2_vl.py) | Static |
| `qwen2_vl_text` | `Qwen2VLTextQModel` | [`gptqmodel/models/definitions/qwen2_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen2_vl.py) | Static |
| `qwen3` | `Qwen3QModel` | [`gptqmodel/models/definitions/qwen3.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3.py) | Static |
| `qwen3_5` | `Qwen3_5QModel` | [`gptqmodel/models/definitions/qwen3_5.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3_5.py) | Static |
| `qwen3_5_moe` | `Qwen3_5_MoeQModel` | [`gptqmodel/models/definitions/qwen3_5_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3_5_moe.py) | Static |
| `qwen3_5_moe_text` | `Qwen3_5_MoeTextQModel` | [`gptqmodel/models/definitions/qwen3_5_moe_text.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3_5_moe_text.py) | Static |
| `qwen3_5_text` | `Qwen3_5TextQModel` | [`gptqmodel/models/definitions/qwen3_5_text.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3_5_text.py) | Static |
| `qwen3_asr` | `Qwen3ASRQModel` | [`gptqmodel/models/definitions/qwen3_asr.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3_asr.py) | Static |
| `qwen3_moe` | `Qwen3MoeQModel` | [`gptqmodel/models/definitions/qwen3_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3_moe.py) | Static |
| `qwen3_next` | `Qwen3NextGPTQ` | [`gptqmodel/models/definitions/qwen3_next.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3_next.py) | Static |
| `qwen3_omni_moe` | `Qwen3OmniMoeGPTQ` | [`gptqmodel/models/definitions/qwen3_omni_moe.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3_omni_moe.py) | Static |
| `qwen3_vl` | `Qwen3_VLQModel` | [`gptqmodel/models/definitions/qwen3_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3_vl.py) | Static |
| `qwen3_vl_moe` | `Qwen3_VL_MoeQModel` | [`gptqmodel/models/definitions/qwen3_vl.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen3_vl.py) | Static |
| `qwen4`, `qwen4_dense`, `qwen4dense` | `Qwen4QModel` or `Qwen4TextQModel` | [`gptqmodel/models/definitions/qwen4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen4.py) | Config-dependent |
| `qwen4_exp` | `Qwen4ExpQModel` or `Qwen4ExpTextQModel` | [`qwen4_exp.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen4_exp.py) and [selection predicate](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen4.py) | Config-dependent |
| `qwen4_exp_text` | `Qwen4ExpTextQModel` | [`gptqmodel/models/definitions/qwen4_exp.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen4_exp.py) | Static |
| `qwen4_moe`, `qwen4moe` | `Qwen4MoeQModel` or `Qwen4MoeTextQModel` | [`gptqmodel/models/definitions/qwen4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen4.py) | Config-dependent |
| `qwen4_moe_text` | `Qwen4MoeTextQModel` | [`gptqmodel/models/definitions/qwen4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen4.py) | Static |
| `qwen4_text`, `qwen4_dense_text` | `Qwen4TextQModel` | [`gptqmodel/models/definitions/qwen4.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen4.py) | Static |
| `qwen_drive` | `QwenDriveQModel` | [`gptqmodel/models/definitions/qwen_drive.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/qwen_drive.py) | Static |
| `raon1_mini` | `Raon1MiniQModel` | [`gptqmodel/models/definitions/raon1_mini.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/raon1_mini.py) | Static |
| `ricursive` | `RicursiveQModel` | [`gptqmodel/models/definitions/ricursive.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/ricursive.py) | Static |
| `refinedWeb` | `RwgQModel` | [`gptqmodel/models/definitions/rw.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/rw.py) | Static |
| `refinedWebModel` | `RwgQModel` | [`gptqmodel/models/definitions/rw.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/rw.py) | Static |
| `sarvam_mla` | `SarvamMLAQModel` | [`gptqmodel/models/definitions/language_variants.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/language_variants.py) | Static |
| `sarvam_moe` | `SarvamMoEQModel` | [`gptqmodel/models/definitions/language_variants.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/language_variants.py) | Static |
| `sdar` | `SDARQModel` | [`gptqmodel/models/definitions/sdar.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/sdar.py) | Static |
| `seed_oss` | `LlamaQModel` | [`gptqmodel/models/definitions/llama.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/llama.py) | Static |
| `smollm3` | `LlamaQModel` | [`gptqmodel/models/definitions/llama.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/llama.py) | Static |
| `sensenova_loop` | `SenseNovaLoopQModel` | [`gptqmodel/models/definitions/sensenova_loop.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/sensenova_loop.py) | Static |
| `smolvlm` | `SmolVLMQModel` | [`gptqmodel/models/definitions/smolvlm.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/smolvlm.py) | Static |
| `solar_open` | `SolarOpenQModel` | [`gptqmodel/models/definitions/solar_open.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/solar_open.py) | Static |
| `solar_open2` | `SolarOpen2QModel` | [`gptqmodel/models/definitions/solar_open2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/solar_open2.py) | Static |
| `spark2_5` | `Spark2_5QModel` | [`gptqmodel/models/definitions/spark2_5.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/spark2_5.py) | Static |
| `stablelm` | `LlamaQModel` | [`gptqmodel/models/definitions/llama.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/llama.py) | Static |
| `stablelm_epoch` | `LlamaQModel` | [`gptqmodel/models/definitions/llama.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/llama.py) | Static |
| `starcoder2` | `Starcoder2QModel` | [`gptqmodel/models/definitions/starcoder2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/starcoder2.py) | Static |
| `step3p5` | `Step3p5QModel` | [`gptqmodel/models/definitions/step3p5.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/step3p5.py) | Static |
| `step3p7` | `Step3p7QModel` | [`gptqmodel/models/definitions/step3p7.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/step3p7.py) | Static |
| `step5` | `Step5TextQModel` | [`gptqmodel/models/definitions/step5.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/step5.py) | Static |
| `step5_vl` | `Step5VLQModel` | [`gptqmodel/models/definitions/step5.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/step5.py) | Static |
| `step_robotics` | `StepRoboticsQModel` | [`gptqmodel/models/definitions/step_robotics.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/step_robotics.py) | Static |
| `telechat` | `TeleChat2QModel` | [`gptqmodel/models/definitions/telechat2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/telechat2.py) | Static |
| `unlimited-ocr` | `UnlimitedOCRQModel` | [`gptqmodel/models/definitions/unlimited_ocr.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/unlimited_ocr.py) | Static |
| `unlimited_ocr` | `UnlimitedOCRQModel` | [`gptqmodel/models/definitions/unlimited_ocr.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/unlimited_ocr.py) | Static |
| `voxtral` | `VoxtralGPTQ` | [`gptqmodel/models/definitions/voxtral.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/voxtral.py) | Static |
| `xing4_0` | `Xing4_0QModel` | [`gptqmodel/models/definitions/xing4_0.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/xing4_0.py) | Static |
| `xverse` | `XverseQModel` | [`gptqmodel/models/definitions/xverse.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/xverse.py) | Static |
| `yi` | `LlamaQModel` | [`gptqmodel/models/definitions/llama.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/llama.py) | Static |
| `zamba` | `ZambaQModel` | [`gptqmodel/models/definitions/zamba.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/zamba.py) | Static |
| `zamba2` | `Zamba2QModel` | [`gptqmodel/models/definitions/zamba2.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/zamba2.py) | Static |
| `zdtaichu5_0` | `ZDTaichu5QModel` | [`gptqmodel/models/definitions/zdtaichu5.py`](https://github.com/ModelCloud/GPTQModel/blob/5fe7581296b4aaaf62ad609ae6fc3ecf83c2d1d5/gptqmodel/models/definitions/zdtaichu5.py) | Static |

## Pitfalls and edge cases

* Never quantize every `Linear` merely because it exists. The tree, dynamic rules, per-layer/module hooks, and embedding/head rules jointly determine replacement.
* A layer-relative suffix is not a checkpoint key. Runtime aliases and HF conversion rules must agree with Defuser's shell layout.
* A class declaration is shared across instances. Do not mutate it inside a loader or method-specific path; use the effective-tree mechanism.
* Group IDs describe execution, not equal inputs. Incorrect sharing can silently reuse the wrong Hessian.
* Extra model-type aliases need their own shared-input verification even if the same class/tree is reused.
* Alternative layer paths are complete tree variants or explicit resolver overrides, not additional strings inserted into one prefix.
* Lazy capture can execute vision/audio/projector modules outside the decoder tree. These must be materialized even though their weights remain dense.
* A skip during calibration alone is insufficient: quantized loading and saving must also honor it. Mllama's cross-attention hooks demonstrate the two-sided contract.
* Device constants express available families, not a kernel compatibility guarantee. `_const.py`'s CUDA helper checks for at least one device with compute capability >= 6.0; individual kernels can require newer architectures. ROCm uses PyTorch's `cuda` device namespace.

## Source files

* `gptqmodel/models/base.py` — definition contract, tree parsing/overrides, effective-tree isolation, traversal, capture/replay hooks, materialization, save dispatch.
* `gptqmodel/models/auto.py` — `GPTQModel`, `MODEL_MAP`, conditional registrations, automatic source/quantized dispatch.
* `gptqmodel/models/definitions/__init__.py` and `gptqmodel/models/definitions/*.py` — definition registry imports and architecture declarations.
* `gptqmodel/models/loader.py` — HF source/quantized loaders, requirement checks, Defuser integration, lazy source setup, runtime replacement.
* `gptqmodel/models/writer.py` — quantized configuration/weight streaming, sharding, extra tensors, tokenizer/processor packaging.
* `gptqmodel/models/shared_input.py` — metadata collection, grouping, verification probes.
* `gptqmodel/models/definitions/ricursive.py`, `gptqmodel/models/ports/ricursive/`, `tests/test_ricursive_local_port.py` — Ripple targets, bundled model and regression coverage.
* `tests/test_pre_lm_head_norm_resolution.py` — ordered final-norm candidate and multimodal layout regressions.
* `gptqmodel/models/moe_lifecycle.py` — expert replay/lifecycle interfaces.
* `gptqmodel/models/_const.py` — device/platform enums, supported module types, expert placeholder, shard default.
* `gptqmodel/weight_loader/source.py` — `CheckpointSource` and checkpoint-backed tensor materialization.
* `gptqmodel/quantization/config.py` — quantization methods, dynamic exclusions, MoE/configuration types.
* `gptqmodel/quantization/mlx_native.py` — separate MLX quantization entry point and native GPTQ/MLX-LM AWQ dispatch.
* `gptqmodel/looper/stage_inputs_capture.py`, `gptqmodel/looper/stage_subset.py`, `gptqmodel/looper/module_looper.py` — consumers of the definition and replay plans.
* `tests/module_tree/` — automatic detection, variants, subset order, MoE metadata, and shared-input tests.

## See also

* [Multimodal and MoE Models](Multimodal-and-MoE-Models)
* [Quantization Lifecycle](Quantization-Lifecycle)
* [Looper Processors](Looper-Processors)
* [QuantizeConfig Reference](QuantizeConfig-Reference)
* [Loading and Inference](Loading-and-Inference)
* [Packing Formats and Compatibility](Packing-Formats-and-Compatibility)
* [Memory Offload and Multi-GPU](Memory-Offload-and-Multi-GPU)
* [HuggingFace Integration](HuggingFace-Integration)
* [Developer Guide](Developer-Guide)
