# 🧩 Module plans and model-definition tags

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [🧭 Three ways into this guide](#-three-ways-into-this-guide)
- [Inspect a loaded model](#inspect-a-loaded-model)
- [What the plan represents](#what-the-plan-represents)
- [Tag and path reference](#tag-and-path-reference)
- [Write a definition](#write-a-definition)
- [Add and validate a new model](#add-and-validate-a-new-model)
- [Debug a mismatch](#debug-a-mismatch)

</details>
<!-- navigation:end -->

<a id="module-plans-and-model-definition-tags"></a>

Inspect exactly what a model definition declares before changing quantization or loading behavior. This guide is for contributors and advanced users diagnosing weight ownership, projection roles, expert paths, or coverage failures.

## 🧭 Three ways into this guide

| Reading depth | Jump to | Outcome |
| --- | --- | --- |
| Choose / understand | [What the plan represents](#what-the-plan-represents) | Tree versus compiled plan versus actual checkpoint |
| Practical usage | [Inspect a loaded model](#inspect-a-loaded-model) | Terminal/JSON diagnostics and precise path queries |
| Theory / advanced | [Tags](#tag-and-path-reference), [write a definition](#write-a-definition), [validation](#add-and-validate-a-new-model) | Ownership contracts and regression coverage |

**Prerequisite:** a wrapper returned by `GPTQModel.load(...)` for inspection; an explicit model definition and matching source checkout for contributor work. A plan query is structural, not proof that a tensor exists or was loaded correctly. Use pinned checkpoint keys and conversion mappings for real checkpoint coverage; runtime-created caches are not new checkpoint obligations.

See the [module-plan implementation](https://github.com/ModelCloud/GPTQModel/blob/98d8f62dc747629839707bb51b5a5a3096dd9e29/gptqmodel/models/module_plan.py) and the [model-plan test guidance](https://github.com/ModelCloud/GPTQModel/blob/98d8f62dc747629839707bb51b5a5a3096dd9e29/.agents/skills/gptqmodel-model-plan-tests/SKILL.md).

**Next:** inspect your plan, then use [Debug a mismatch](#debug-a-mismatch) or the full [Model Definitions reference](Model-Definitions-and-Module-Tree).

[Documentation home](Home) · [Model definitions reference](Model-Definitions-and-Module-Tree) · [Repository source](https://github.com/ModelCloud/GPTQModel/blob/98d8f62dc747629839707bb51b5a5a3096dd9e29/docs/module-plan-guide.md)

GPT-QModel uses a model definition to declare weight-owning module paths and
their meaning. The declaration includes weights that stay in their source
representation, even when no quantization processor consumes them. A compiled
`ModulePlan` gives loading, quantization, and debugging code the same answers
about those paths.

This guide describes the implementation introduced in
[PR #3565](https://github.com/ModelCloud/GPTQModel/pull/3565), verified at source
revision `98d8f62dc`, with the repository guide merged in
[PR #3566](https://github.com/ModelCloud/GPTQModel/pull/3566). Use a checkout
containing that implementation for the APIs below; an older installed release
may not include them. The Python package is `gptqmodel`; the
public loader class remains `GPTQModel`.

- [Inspect a loaded model](#inspect-a-loaded-model)
- [What the plan represents](#what-the-plan-represents)
- [Tag and path reference](#tag-and-path-reference)
- [Write a definition](#write-a-definition)
- [Add and validate a new model](#add-and-validate-a-new-model)
- [Debug a mismatch](#debug-a-mismatch)
- [DeepSeek V4.1 Flash](DeepSeek-V4.1-Flash-Module-Inventory)

For the implementation diagrams and subsystem contracts, see
[model tree resolution](https://github.com/ModelCloud/GPTQModel/blob/98d8f62dc747629839707bb51b5a5a3096dd9e29/docs/model-tree-resolution.md).

## Inspect a loaded model

Obtain the plan from the **GPT-QModel wrapper**, not its underlying Transformers
model. The same API applies before and after quantization:

```python
from pathlib import Path

# model is the wrapper returned by GPTQModel.load(...).
plan = model.module_plan()
assert model.module_plan() is plan

plan.print()                          # Terminal tree; automatic ANSI color
plan.print(color=False, max_depth=3)   # Compact, plain-text diagnostic
tree_text = plan.render(color=False)  # Embed in a TUI, log, or bug report
with Path("module-plan.txt").open("w") as stream:
    plan.print(file=stream, color=False)

payload = plan.to_dict()              # JSON-compatible summary and specs
Path("module-plan.json").write_text(plan.to_json(indent=2))
```

Use `color=False` when redirecting output; automatic color detection checks
standard output. `max_depth` abbreviates the display, not the underlying plan.
`str(plan)` renders the tree and `repr(plan)` returns a short summary. There is
no separate `model.plan()` API. Internal consumers also use
`model.module_plan()`; the backing field is an implementation detail.

Queries use **decoder-layer-relative module paths**, without a tensor suffix:

```python
# Examples for the Llama definition, not paths shared by every architecture.
assert plan.roles("self_attn.q") == ("q",)
assert not plan.find("input_layernorm").quantize
assert plan.find("self_attn.q.weight") is None
assert plan.find("other.self_attn.q") is None
assert plan.find("self_attn.q.undeclared") is None
```

For `model.layers.7.self_attn.q.weight`, the layer-relative owner is
`self_attn.q`. The plan uses that owner even when the input checkpoint calls
the projection `q_proj`. See the [modeling vocabulary](https://github.com/ModelCloud/GPTQModel/blob/98d8f62dc747629839707bb51b5a5a3096dd9e29/MODELING_VOCABULARY.md#tensor-ingress-mappings).

For a port with a router registered at `mlp.router`, use `mlp.router` in
module-plan lookups and path-based quantization overrides. The checkpoint loader
can resolve a published `mlp.gate.weight` key against the sparse layer's router.
On Klear's dense layers, `mlp.gate` still identifies the feed-forward
projection. [Klear module plan](https://github.com/ModelCloud/GPTQModel/blob/98d8f62dc747629839707bb51b5a5a3096dd9e29/gptqmodel/models/definitions/klear.py) ·
[Checkpoint name resolution](Loading-and-Inference#concurrent-loading-and-state-validation)

For CodeGen and MOSS, query `mlp.up` for the projection stored as
`mlp.fc_in` in published checkpoints. Check the model's runtime paths before
reusing path-based overrides from a checkpoint key list.
[CodeGen](Supported-Models#codegenqmodel) · [MOSS](Supported-Models#mossqmodel)

Phi (`phi`) and NanoChat (`nanochat`) declare `mlp.up` and `mlp.down` in
their module plans and standalone calibration plans. These runtime paths
correspond to the released `mlp.fc1` and `mlp.fc2` checkpoint names,
respectively. [Phi definition](https://github.com/ModelCloud/GPTQModel/blob/98d8f62dc747629839707bb51b5a5a3096dd9e29/gptqmodel/models/definitions/phi.py) ·
[NanoChat definition](https://github.com/ModelCloud/GPTQModel/blob/98d8f62dc747629839707bb51b5a5a3096dd9e29/gptqmodel/models/definitions/nanochat.py) ·
[Standalone calibration plans](https://github.com/ModelCloud/GPTQModel/blob/98d8f62dc747629839707bb51b5a5a3096dd9e29/gptqmodel_torch/calibration.py)

| API | Result and intended use |
| --- | --- |
| `plan.specs` | Tuple of frozen `ModuleSpec` records; inspect `template`, `flags`, `roles`, `quantize`, and `capture_only`. |
| `plan.find(path)` | Declared spec or `None`; exact path or an explicitly declared expert placeholder. |
| `plan.roles(path)` | Projection-role tuple; empty for an undeclared path or a declaration with no projection role. |
| `plan.child_roles(parent, role)` | Direct child names for a projection role under a declared parent. |
| `plan.role_paths_in_parent(parent, role)` | Full layer-relative paths for those direct children. |
| `plan.moe_roots()` / `plan.is_moe(path)` | Explicit MoE root specs / membership of a declared path. |
| `plan.expert_containers()` | Routed-expert container paths. |
| `plan.shared_expert_containers()` | Non-routed projection-family paths beneath MoE roots. |
| `plan.is_expert(path)` / `plan.expert_root(path)` | Routed-expert membership / concrete expert family, such as `mlp.experts.3`. |
| `plan.same_moe_family(a, b)` | Whether two declared paths belong to the same concrete routed expert. |
| `plan.summary()` | Declaration counts and MoE containers; not a live tensor census. |
| `plan.to_dict()` / `plan.to_json()` | Debug export including flags, roles, container markers, and templates. |

The plan keeps expert templates, rather than allocating one spec per expert.
A placeholder accepts a numeric index structurally; it does not check the
model's configured expert count or prove that a module exists on a particular
layer. Those checks belong to model-specific tests and consumers resolving the
live layer. Parent-role enumeration uses the stored parent template; use
`find()` for concrete expert leaves.

## What the plan represents

The same compiled plan also supplies exact sibling roles and live parent paths
to [post-quantization projection fusion](Projection-Fusion). `model.module_plan()`
is the architecture inventory; `model.fuse()` applies optional execution and
returns a separate `FusionPlanner`. Fusion is disabled by default and requires
a validated definition-owned `FusableConfig`; matching names or inherited
architecture alone do not qualify a model. Quantization settings, native kernel
layout, and the actual parent forward still gate each group.

| Term | Meaning |
| --- | --- |
| Model definition | A registered `BaseQModel` subclass: tree, loader settings, hooks, and architecture-specific policies. |
| `module_tree` | The authored declaration: decoder prefixes, nested paths, flags, and ordering. |
| `effective_module_tree` | The selected instance tree after explicit injection and method overrides, then frozen. |
| `ModulePlan` | Compiled decoder-relative inventory and role queries from that effective tree. |
| Subset/shared-input plans | Other views derived from the same effective tree for ordered processing and activation sharing. |

```mermaid
flowchart TD
    D["Registered definition.module_tree"] --> R["_resolve_effective_module_tree()"]
    I["Explicit gptqmodel_effective_module_tree<br/>takes precedence over class tree"] --> R
    R --> O["Apply module_tree_overrides for the method"]
    O --> CHECK{"Tree exists?"}
    CHECK -->|"no"| FAIL["ValueError: explicit definition required"]
    CHECK -->|"yes"| F["Freeze effective_module_tree per instance"]
    F --> P["ModulePlan.from_tree()"]
    P --> API["model.module_plan()"]
    API --> DEBUG["print / render / JSON / queries"]
    API --> USE["Roles, MoE lifecycle, grouping, rotation"]
    F --> SUB["simple_layer_modules / full_layer_modules<br/>shared_input_plan"]
    SUB --> PROCESS["Resolve actual modules and process subsets"]
    USE --> PROCESS
    style FAIL fill:#ffa39e,stroke:#a8071a
    style API fill:#d9f7be,stroke:#237804
```

### Checkpoint ownership is the boundary

The coverage obligation is **checkpoint-owned weights**, including parameters,
persistent checkpoint buffers, non-quantized norms/routers, and stored scales
or other inference metadata. A tensor created only after loading is not a new
definition obligation merely because it is a parameter or buffer at runtime.

```mermaid
flowchart TD
    K["Pinned checkpoint keys and tensor metadata"] --> MAP["Declared aliases / conversion mapping"]
    MAP --> OWNER["Find the actual owning module in the runtime shell"]
    OWNER --> REGION{"Inside a declared decoder region?"}
    REGION -->|"yes"| FIND["plan.find(layer-relative owner)"]
    FIND --> MATCH{"Declared owner?"}
    MATCH -->|"no"| FAIL["Coverage failure: add or correct declaration"]
    MATCH -->|"yes"| TARGET{"In simple_layer_modules()?"}
    TARGET -->|"yes"| Q["Declared quantization candidate"]
    TARGET -->|"no"| TAG{"Explicit ! or ? flag?"}
    TAG -->|"no"| FAIL
    TAG -->|"yes"| KEEP["Explicit non-quantized owner"]
    REGION -->|"no"| OUT["Audit base / vision / head / auxiliary weights separately"]
    RT["Runtime-created cache or workspace<br/>absent from checkpoint and conversion provenance"] --> SKIP["Outside checkpoint-weight obligation"]
    style FAIL fill:#ffa39e,stroke:#a8071a
    style OUT fill:#fff1b8,stroke:#ad8b00
```

`state_dict()` is useful for an architecture fixture because it includes
parameters and persistent buffers. It does **not** establish checkpoint
provenance by itself: post-load persistent tensors may appear there, and
conversion may rename, fuse, split, or consume checkpoint entries. Keep an
explicit source-to-runtime mapping for an actual checkpoint audit. A simple
intersection of checkpoint and runtime names can silently lose converted weights.

The current `ModulePlan` compiles the mapping **after the decoder `#` boundary**.
It is not yet a complete whole-model or per-tensor checkpoint manifest.
Embeddings, vision towers, final norms/heads, and auxiliary prediction modules
outside those regions need separate inventory and tests. Source-format scales
can share an owner with a weight, but the plan does not expose tensor shape,
dtype, checkpoint origin, or conversion lineage. Do not claim whole-checkpoint
coverage from a passing decoder-only test.

Likewise, `summary()["quantized_count"]` counts specs whose flags allow
quantization, including structural parents; it is **not** the number of
quantized tensors or live linear layers. In JSON, inspect `container` as well
as `quantize`. Use `simple_layer_modules()` plus actual layer resolution to
identify processing candidates, then apply method/backend/dynamic policies.

## Tag and path reference

A string token has this form:

```text
runtime_path|checkpoint_alias:group:role:other_flag
gate|w1:0:gate:in=x
```

The first name is the runtime shell path. Flags follow colons; their spelling
is case-sensitive. Tags declare semantics, not substrings to search for in live
module names. Unknown flags do not acquire behavior automatically; a consumer
and tests must implement any new semantics.

| Syntax | Meaning | How to use it |
| --- | --- | --- |
| Top-level `"#"` | Decoder-layer boundary. | `["model", "layers", "#", {...}]` identifies `model.layers`; the mapping describes one layer. |
| Nested dictionary | Adds a path component. | `{"mlp": {"experts": ...}}`. Preserve architecture order. |
| Leaf tuple/list | Ordered module declarations. | `"self_attn": ("q:0:q", "out:1:o")`. |
| Dotted leaf | Exact relative subpath. | `"compressor.kv_norm:!"` under `self_attn` declares `self_attn.compressor.kv_norm`. |
| Nested dictionary `"#"` | Routed-expert index placeholder. | `"experts": {"#": ("w1:0:gate", ...)}` produces `experts.{expert_index}.w1`. `dynamic_expert_index` identifies the config field used by subset expansion. |
| `:<integer>` | Subset order/group. | `:0` and `:1` establish processing blocks; the first numeric flag is used. Grouping is scoped by the tree, not a global layer index. |
| `:q`, `:k`, `:v`, `:o` | Attention projection roles. | Use explicit tags for renamed or factorized projections; a combined KV projection may carry `:k:v`. |
| `:gate`, `:up`, `:down` | MLP projection roles. | `:gate` means the gated MLP branch, **not** the MoE routing gate. A fused projection may carry `:gate:up`. |
| `:moe` | MoE root. | Put on the owning branch, such as `"mlp:moe"`; declare router, routed experts, and shared experts beneath it. |
| `:!` | Explicit non-quantized declaration. | Norms, routers, direct parameter owners, or projections deliberately kept in their source representation. Does not delete or unload weights. |
| `:?` | Capture-only declaration. | Keeps a module available for capture/inspection without quantizing it; capture views must opt in with `include_capture_only=True`. |
| `:norm` | Norm consumer flag. | `"input_layernorm:!:norm"`; used by norm-related consumers and rotation. It is not a projection role, so inspect `spec.flags`, not `plan.roles()`. |
| `:postnorm` | Post-projection normalization. | Excludes that norm as an AWQ predecessor; it does not feed the preceding linear. |
| `:nosrc` | Not an AWQ scale source. | Keeps a projection from supplying a fold across a residual, convolution or mixed-state boundary. |
| `:noconsumer` | A dense module that reads a different tensor from the fold source's output. | Pair with `:!` to keep the module dense and exclude it from AWQ's inferred scale consumers. Gemma 4 uses `proj:!:noconsumer` on the MoE router. |
| `:in=<tag>` | Identical input activation declaration. | Siblings with the same tag may share Hessian capture after real-forward verification. A group number or matching shape does not prove shared input. |
| `runtime\|checkpoint` | Ordered path aliases. | `"gate\|w1:0:gate"` names runtime `gate` and a checkpoint alias. Query the first name with `plan.find()`. |
| Empty dictionary key `""` | Keep the current parent path. | Used for direct dense MLP alternatives alongside MoE branches. |
| Repeated parent leaf | Annotate the parent module itself. | `"input_layernorm": ("input_layernorm:!:norm",)` does not repeat the path. |

`"experts.#"` is explanatory notation, not a substitute for the nested `"#"`
dictionary syntax. A normal `*` in a path is not a supported wildcard.

Nested subset offsets advance past the highest resolved group; they are not sums of child widths. Preserve producer-before-consumer order. AWQ also distinguishes grouping from actual shared input: one gain norm's consumers are merged into one search, explicit `:in=` tags split unrelated paths, and non-quantized sibling linears consuming that norm must receive the same fold. A norm-less linear-to-linear fold requires a verified homogeneous path; when no valid scale group survives, AWQ still pseudo-quantizes the selected linears. See [AWQ](AWQ#scaling-groups-follow-actual-data-flow) and the [ordering contract](https://github.com/ModelCloud/GPTQModel/blob/98d8f62dc747629839707bb51b5a5a3096dd9e29/docs/module-tree-ordering.md).

**Parent flags apply to that owner.** For example, `"self_attn:!"` can describe
a direct `self_attn.sinks` parameter while declared child projections remain
quantization candidates. Exclude each child owner that also needs exclusion.
The current owner-level representation does not independently classify every
tensor on the same owner.

Explicit projection tags take precedence. For an untagged declaration, the
compiler infers roles from the declared leaf name. Canonical names `q`, `k`,
`v`, `gate`, `up`, and `down` map to their matching roles, and `out` maps to
`o`. The map also recognizes `q_proj`, `k_proj`, `v_proj`, `o_proj`,
`gate_proj`, `up_proj`, `down_proj`, `w1`, `w3`, `w2`, and `gate_up_proj`.
New definitions should tag roles explicitly. Role inference applies only to
declared paths. [Projection role map](https://github.com/ModelCloud/GPTQModel/blob/98d8f62dc747629839707bb51b5a5a3096dd9e29/gptqmodel/models/module_plan.py#L33-L69)

### Shared input needs a separate proof

`q:0:q:in=x` and `k:0:k:in=x` assert the same activation under the same
parent. The tag is scoped to that parent; another parent's `in=x` is a separate
group. Runtime reuse also requires members in the same processing subset.

Before enabling reuse, add a tiny real-forward test using
`gptqmodel.models.shared_input.probe_shared_inputs(layer, shared_plan, forward)`.
Here `shared_plan` comes from `shared_input_plan()`, **not** `module_plan()`.
Only then list the model type in the concrete definition's own
`shared_input_verified_model_types`. This opt-in is not inherited; unverified
types use singleton capture groups. Cover un-routed experts explicitly rather
than counting an unexecuted route as verified.

### Variants and overrides

Use complete tree variants for multiple decoder prefixes. For hybrid layers,
declare the supported alternatives and use `layer_modules_strict = False` only
when absence is expected on particular layers. Tests must exercise every
alternative somewhere; permissive lookup cannot hide a misspelled path.

`module_tree_overrides` is a dictionary keyed by `METHOD`. Overrides are applied
to a copy before compilation and must use the declaration's exact keys,
including tags. Replacing a leaf tuple replaces that tuple; retain its required
non-quantized entries and roles. See
[Qwen3NextGPTQ](https://github.com/ModelCloud/GPTQModel/blob/98d8f62dc747629839707bb51b5a5a3096dd9e29/gptqmodel/models/definitions/qwen3_next.py),
which explicitly marks `mlp.router` as `:!` in both the base tree and the AWQ
override. Test the effective plan for every override.

## Write a definition

This standalone authoring example describes a hypothetical, bias-free,
Llama-shaped decoder. It is not a registration for a new checkpoint and does
not load weights:

```python
from gptqmodel import ModulePlan
from gptqmodel.models.base import BaseQModel


class ExampleQModel(BaseQModel):
    pre_lm_head_norm_module = "model.norm"
    module_tree = [
        "model", "layers", "#",
        {
            "input_layernorm": ("input_layernorm:!:norm",),
            "self_attn": (
                "q:0:q", "k:0:k", "v:0:v", "out:1:o",
            ),
            "post_attention_layernorm": ("post_attention_layernorm:!:norm",),
            "mlp": ("gate:0:gate", "up:0:up", "down:1:down"),
        },
    ]


plan = ModulePlan.from_tree(ExampleQModel.module_tree)
assert plan.roles("self_attn.q") == ("q",)
assert "norm" in plan.find("input_layernorm").flags
assert plan.find("self_attn.fake_q") is None
plan.print(color=False, show_summary=False)
```

Output:

```text
├─ input_layernorm [excluded] [norm]
├─ self_attn [container]
│  ├─ q [quantize] [group=0] [roles=q]
│  ├─ k [quantize] [group=0] [roles=k]
│  ├─ v [quantize] [group=0] [roles=v]
│  └─ out [quantize] [group=1] [roles=o]
├─ post_attention_layernorm [excluded] [norm]
└─ mlp [container]
   ├─ gate [quantize] [group=0] [roles=gate]
   ├─ up [quantize] [group=0] [roles=up]
   └─ down [quantize] [group=1] [roles=down]
```

`ModulePlan.from_tree()` is useful for authoring and compiler tests. For a loaded
model, always use `model.module_plan()` so method overrides and injected trees
are respected.

For a model whose *actual* runtime MLP contains routed and shared experts, a
replacement MLP branch could be:

```python
moe_branch = {
    "mlp:moe": {
        "router": ("router:!",),
        "experts": {
            "#": ("w1:0:gate", "w3:0:up", "w2:1:down"),
        },
        "shared": ("w1:0:gate", "w3:0:up", "w2:1:down"),
    },
}
```

Use the actual config's expert-count field for `dynamic_expert_index`. Select
lifecycle hooks compatible with its forward signature and dispatch. The plan
recognizes the shared branch from its declared projection family; the word
`shared` is not what grants it that meaning.

## Add and validate a new model

1. **Pin the architecture evidence.** Record the checkpoint revision,
   `config.model_type`, loader implementation, weight index, and source/runtime
   conversion mappings. Marketing names are not registry keys. Inspect all
   branch types: full/linear attention, dense/MoE layers, modalities, optional
   ranks, and auxiliary inference modules.
2. **Build the real model shell.** Use the real implementation with a tiny CPU
   or meta config. Run the bundled expert conversion where required. Confirm
   decoder prefixes, direct parameter owners, aliases, and expert counts. A
   fake model generated from the tree cannot independently validate that tree.
3. **Add the definition.** Put a `BaseQModel` subclass in
   `gptqmodel/models/definitions/`. Declare every checkpoint-owned decoder
   owner, including explicit `:!`/`:?` for non-quantized owners. Set the final
   norm/head metadata, loader, lifecycle hooks, and strictness only as required
   by the implementation. Inventory weights outside decoder regions separately.
4. **Register the actual model type.** Import the class and add its mapping in
   `gptqmodel/models/auto.py`. A checkpoint alias requires verification too;
   similar architecture names alone are not sufficient.
5. **Add the mandatory registry contract.** Update both `models` and the
   definition/method entries in
   `tests/module_tree/fixtures/registered_module_plans.json`. Review expected
   decoder prefixes and ordered blocks independently; do not copy a compiler's
   output and call that a correctness oracle.
6. **Add a model-specific module-plan test.** Under `tests/module_tree/`, test
   real module resolution, all checkpoint-owned decoder owners, roles,
   routed/shared families, relevant consumers, and rejection of undeclared
   lookalikes/descendants. Cover every layout variant and method override. Use
   `model.module_plan()` for tests involving a loaded wrapper. Add real-forward
   sharing tests before enabling `:in=` reuse.
7. **Exercise quantization and inference.** Run the affected consumer tests and
   the model's applicable quantize/save/reload/generation or evaluation tests.
   A plan proves declarations, not numerical correctness or backend support.
8. **Document the result.** Update docs and the PR with commands, measured
   results, precise skips, ownership limits, and a flow diagram when logic
   changes. Follow the repository's model-plan skill and PR template.

For fusion admission, also update
`tests/module_tree/fixtures/fusable_models.json` with a qualified profile or an
explicit qualification reason. A new or changed `fusable` contract requires
real-model parent/role checks in `test_fusable_models.py` and native GPTQ/AWQ
FP16/BF16 numerical validation for every declared parent/profile pair. Do not
infer fusion eligibility from a registry entry or a mocked forward. See
[Projection Fusion](Projection-Fusion#extending-a-definition) for composition
and the pinned qualification evidence.

```mermaid
flowchart LR
    E["Pinned config + weights + real model code"] --> D["Definition and MODEL_MAP entry"]
    D --> REG["Explicit registry plan case"]
    D --> REAL["Real-model module-plan unit test"]
    REG --> CHECK{"Both pass for all variants?"}
    REAL --> CHECK
    CHECK -->|"no"| FIX["Correct declaration, implementation, or test evidence"]
    CHECK -->|"yes"| E2E["Consumer and quantize/save/reload validation"]
    E2E --> DOC["Document supported scope and measured results"]
    style FIX fill:#ffa39e,stroke:#a8071a
```

Example commands from an environment with the repository dependencies installed:

```bash
python -m pytest tests/module_tree/test_registered_module_plans.py -q
python -m pytest tests/module_tree/test_your_model_module_plan.py -q
python -m pytest tests/module_tree -q
```

Replace `test_your_model_module_plan.py` with the test you added. The always-run
registry contract covers every registered type, including aliases; it is
separate from real-model/checkpoint validation. The current Flash-family
reference is
[test_flash_model_tree_consumption.py](https://github.com/ModelCloud/GPTQModel/blob/98d8f62dc747629839707bb51b5a5a3096dd9e29/tests/module_tree/test_flash_model_tree_consumption.py).
See the exact contribution requirements in
[the model-plan test skill](https://github.com/ModelCloud/GPTQModel/blob/98d8f62dc747629839707bb51b5a5a3096dd9e29/.agents/skills/gptqmodel-model-plan-tests/SKILL.md).

## Debug a mismatch

| Symptom | What to check |
| --- | --- |
| `plan.find()` returns `None` | Use the canonical runtime module owner, strip the declared layer prefix and tensor suffix, and confirm the effective tree. No suffix fallback is intended. |
| A checkpoint entry appears absent | Trace aliases and conversion provenance; do not treat a checkpoint tensor name as an `nn.Module` path. |
| A root/container parameter is missed | Declare its owning module explicitly, including an exclusion when appropriate; traversing linear children misses direct parameters. |
| An expert index matches but does not exist | Placeholder matching is structural; validate the live model and configured expert count. |
| `is_moe()` is true on a dense layer branch | The plan describes the union of declared layouts; lifecycle hooks must resolve the containers present on that layer. |
| `norm` is absent from `roles()` | `norm` is in `spec.flags`; projection roles are only `q/k/v/o/gate/up/down`. |
| Shared inputs are not deduplicated | Verify the concrete model-type opt-in, parent scope, equal activation tensors, and same-subset execution. |
| Rotation rejects multiple projections | A correct inventory does not guarantee compatibility with a consumer requiring exactly one projection per role. Do not hide factorized roles to bypass that check. |
| Printed counts differ from quantized layers | Counts describe templates and flags; structural parents, variants, dynamic policy, and expert expansion change the actual processing count. |
| A runtime buffer has no declaration | Establish checkpoint ownership first. Caches, workspaces, and generated lookup tables are not weight obligations solely because they are tensors. |

Attach `plan.to_json()`, the model/config and checkpoint revisions, the method,
the failing checkpoint key and mapped runtime owner, and the smallest relevant
real-model test when reporting a mismatch.
