# 🧠 Memory, Offload, and Multi-GPU

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [Overview](#overview)
- [🧭 Match the pressure to the control](#-match-the-pressure-to-the-control)
- [🚀 Use it: choose a small, explicit scope first](#-use-it-choose-a-small-explicit-scope-first)
- [Usage examples](#usage-examples)
- [Workflow at a glance](#workflow-at-a-glance)
- [🔬 Go deeper: storage, scheduling, and allocator behavior](#-go-deeper-storage-scheduling-and-allocator-behavior)
- [Concepts: what occupies memory](#concepts-what-occupies-memory)
- [Estimate generation KV-cache memory](#estimate-generation-kv-cache-memory)
- [Configuration reference](#configuration-reference)
- [Implementation internals](#implementation-internals)
- [Pitfalls and operational checks](#pitfalls-and-operational-checks)
- [Source files](#source-files)
- [See also](#see-also)

</details>
<!-- navigation:end -->

Runtime tuning below uses [KernelConfig](QuantizeConfig-Reference#kernel-policy): pass `kernel=...` through the quantization/load API. Kernel-policy fields are not environment variables; build/cache and diagnostic controls remain separate.

<a id="memory-offload-and-multi-gpu"></a>

Choose the memory control that matches the stage consuming your RAM or VRAM, and keep multi-GPU expectations realistic. **For:** users fitting larger quantization jobs and engineers planning inference placement.

## Overview

GPT-QModel has separate controls for quantization compute pools, calibration-cache placement, optional forward data parallelism, lazy checkpoint materialization, and completed-module disk offload. Use the quantization compute controls below to select workers. Use `placement=` for [inference device and offload rules](Loading-and-Inference#device-placement).

This page describes commit [`b8d923dc4`](https://github.com/ModelCloud/GPTQModel/tree/b8d923dc48d22e591afe541367a64cc3523152cb). Device availability, model-definition strategy support, quantization method, Python threading mode, host RAM, and disk bandwidth affect the actual execution path.

## 🧭 Match the pressure to the control

| Pressure / goal | Start here | Trade-off / when to reconsider |
| --- | --- | --- |
| Source weights exceed host RAM | Lazy safetensors loading; optional per-layer [resharding](#resharding-existing-checkpoints) | Still needs active tensors and I/O; resharding does not change precision |
| Calibration activations fill RAM/VRAM | Bound dataset/sequence length/batch size, then choose cache placement or [spill layer inputs to disk](#spill-calibration-layer-inputs-to-disk) | Disk spill adds batch I/O. Replay workspaces, masks, and keyword arguments still use memory. |
| Completed quantized layers crowd memory | `offload_to_disk=True` with fast, adequately sized scratch | CPU staging and active solve memory remain; keep working files alive until save finishes |
| The fused OSTQuant model leaves too little room for the GPTQ solve | `OstQuantConfig(ost_stage_fused_checkpoint=True)` | Uses temporary disk space for the fused weights. Transform training and fusion still require a resident model on one device. |
| Dense quantization work should span devices | Balanced **dense** strategy and an explicit pool | More transfers/workspace; no promise of equal VRAM or speedup |
| MoE expert quantization should span devices | Balanced **MoE** strategy and an explicit pool | Separate from the dense pool; actual parallelism depends on method/model and free-threaded runtime |
| Saved model should span inference devices | `placement` / explicit loader device sequence | Not the quantization scheduler or tensor parallelism; KV cache and per-device kernel support still matter |
| Longer generation context exceeds VRAM | [Estimate the KV cache](#estimate-generation-kv-cache-memory) separately from packed weights | Weight quantization does not shrink the cache; leave room for runtime workspaces and recurrent state |

## 🚀 Use it: choose a small, explicit scope first

Before adding devices, complete the [single-device quickstart](Installation-and-Quickstart#end-to-end-quickstart-gptq-w4a16), identify the failing memory stage, and reserve host RAM/disk headroom. On **NVIDIA CUDA**, use a matching CUDA Torch/toolkit; on **AMD ROCm**, use a matching HIP/ROCm stack and an explicitly ROCm-compatible backend. Both use Torch runtime names such as `cuda:0`, not the same kernel matrix.

The examples below are **configuration templates**: replace the model/data placeholders with a supported source and representative calibration. Choose dense versus MoE deliberately. Keep source files, offload scratch, resumable state, and final exported checkpoints in separate directories.

## Usage examples

### Balanced MoE quantization

Select devices before Python starts. Device names inside the process use logical ordinals after visibility filtering.

```bash
CUDA_VISIBLE_DEVICES=0,1 PYTHON_GIL=0 python quantize_moe.py
```

```python
from gptqmodel import CalibrationConfig, GPTQModel, QuantizeConfig
from gptqmodel.quantization.config import VramStrategy

quant_config = QuantizeConfig(
    bits=4,
    group_size=128,
    device="cuda:0",
    moe_vram_strategy=VramStrategy.BALANCED,
    moe_vram_strategy_devices=["cuda:0", "cuda:1"],
)

model = GPTQModel.load("MODEL_REPO_OR_LOCAL_PATH", quant_config, dtype="bfloat16")
# Supply representative samples through CalibrationConfig.dataset.
model.quantize(CalibrationConfig(dataset=calibration_dataset))
model.save("My-MoE-GPTQ")
```

This follows `docs/multi_gpu_quantization.md`: the dense strategy remains at its default EXCLUSIVE setting while routed expert families are balanced. For parallel expert quantization, the Python build must support free threading and its GIL must actually be disabled. `PYTHON_GIL=0` cannot make a conventional Python build free-threaded. Startup logging reports dense/MoE pools, routing mode, and GIL/parallel eligibility; visibility alone is not evidence of concurrent quantization.

### Balanced dense groups and explicit offload storage

```python
from gptqmodel import QuantizeConfig
from gptqmodel.quantization.config import VramStrategy

quant_config = QuantizeConfig(
    bits=4,
    group_size=128,
    device="cuda:0",
    dense_vram_strategy=VramStrategy.BALANCED,
    dense_vram_strategy_devices=["cuda:0", "cuda:1"],
    offload_to_disk=True,
    offload_to_disk_path="/fast-scratch/gptq-offload",
    calibration_data_device="cpu",
    auto_forward_data_parallel=False,
)
```

Use a dedicated writable scratch directory with sufficient free space. Disabling automatic forward replication can reduce clone-induced VRAM pressure but is not a general speedup guarantee. Balanced placement still preserves calculation-group co-location.

### Filter devices explicitly

```python
from gptqmodel import QuantizeConfig

quant_config = QuantizeConfig(
    device="cuda:0",
    compute_device_filter=lambda devices: [d for d in devices if d.index in (1, 2)],
)
```

The callback receives the discovered compute-device list. If only device zero is available, the example returns an empty list and the documented warning/fallback applies. Explicit dense/MoE lists must refer to the resulting eligible pool, not physical IDs hidden by `CUDA_VISIBLE_DEVICES`.

During [MoEQuant EBSS](Multimodal-and-MoE-Models#calibrate-with-moequant), the search uses the first eligible quantization device after device selection and filtering. If that is already the input embedding's device, the model runs in place. Otherwise GPT-QModel stages the materialized model there and restores its previous placement after the search. If the full model or search workspace does not fit, it stages decoder layers one at a time. If decoder layers are unavailable for staging or layer-wise staging runs out of memory, the search falls back to the model's existing placement. [EBSS placement implementation](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/ebss.py)

### Multi-GPU inference is a different operation

```python
from gptqmodel import BACKEND, GPTQModel

model = GPTQModel.load(
    "/models/my-quantized-checkpoint",
    backend=BACKEND.AUTO,
    placement="accel:auto",
)
```

Inference sharding assigns saved-model weights to execution devices. Quantization worker pools and tensor parallelism are configured separately.

`accel:auto` sizes contiguous layer runs using free memory on visible accelerators, then tries another packing pass when any run is too large. If accelerator memory is insufficient, it raises. With no visible accelerator it resolves to CPU. Without explicit `device` or `placement`, native quantized loading keeps its separate, backend-aware layer-wise policy. On CUDA/ROCm that policy stays within the first selected GPU's compute-capability group.

A `Placement` rule maps a dotted module path to a target. The root path is `""`. A segment like `[0:16]` matches indices 0 through 15, and `[16:]` matches 16 onward. The most specific matching rule wins. Unmatched tensors and equally specific rules with different targets raise.

When expanding rules for module containers, the loader preserves a rule on a container that owns parameters or buffers directly. This covers the original weights held by PyTorch's `ParametrizationList` for `weight_norm`.

When attaching execution hooks, the loader honors rules on individual parameters and buffers ahead of module and root rules. All tensors owned directly by one module must resolve to the same placement target. Conflicting targets raise `PlacementError`.

```python
from gptqmodel import GPTQModel
from gptqmodel.weight_loader import Placement

placement = Placement({
    "": "accel:0",
    "model.layers.[16:24]": "cpu>accel:0",
    "model.layers.[24:]": "disk>accel:1",
})
model = GPTQModel.load(
    "/models/my-quantized-checkpoint",
    placement=placement,
    offload_dir="/path/to/offload",
)
```

Adapt the block paths and indices to the model. A plain target such as `"cpu"` stores and executes the module there. A `cpu>` or `disk>` target has a separate, concrete execution device. GPT-QModel keeps tied weights together. A compatible kernel must support the execution device and the requested offload mode. See [the placement API](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/weight-loader.md#placement).

A root rule such as `placement={"": "cpu>accel:0"}` or `placement={"": "disk>accel:0"}` applies offload to the whole model. Supply `offload_dir=` for disk backing. Dense source models loaded with `cpu>` or `disk>` can have meta placeholders for weights held by offload hooks. Placement rejects `"meta"`, `"meta:0"`, and `torch.device("meta")` as device targets, including on the execution side of an offload target. Block-level input hooks also bring arguments consumed by the block itself, such as Llama's `position_embeddings`, to the execution device. [Placement parser](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/weight_loader/placement.py) · [Offload implementation](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/weight_loader/loader.py)

For ordered weight budgets, use `placement=Placement.budget({"accel:0": "20GiB", "cpu": "64GiB"})`. Values may be positive bytes or size strings. The loader assigns indivisible units and raises if they do not fit. A CPU tier offloads weights and executes on the first accelerator used by native quantized placement. When the weight loader binds the budget with a load dtype, it sizes floating-point weights and buffers at that dtype. Other tensors, such as packed integer weights and index buffers, use their own element sizes. Without a load dtype, all tensors use their declared element sizes. Leave capacity for activations, KV cache, and kernel workspaces. [Budget planner](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/weight_loader/planner.py)

When `requantize(embed_quant_mode=QuantizeEmbed.OUTPUT)` packs an output head already in the CPU-offload chain, the replacement keeps its position and original execution device. If requantization unties the head first, the hook moves to the new dense head before the packed replacement is installed. [Execution hooks](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/weight_loader/hooks.py)

Native Q1_0 GGUF loading has a separate memory-sensitive profile decision. In the `from_pretrained()` path, when native Q1_0 is detected and no quantization configuration is supplied, AUTO resolves to FAST and uses dense Hugging Face GGUF import; a requested non-AUTO backend is ignored on that dense path. LOW_MEMORY instead permits redirection into quantized loading. A quantized source file therefore does not by itself guarantee packed resident weights. This profile handling is not applied by `GPTQModel.load()`'s already-quantized `from_quantized()` branch. See [Inference Backends](Inference-Backends) and [GGUF](GGUF).

### ✅ A memory checklist after the first run

- Measure **each** device's live allocations and allocator reservations; neither is the same as total process memory. Compare the actual failing stage, not only idle VRAM.
- Reduce calibration sequence length/batch size if capture/replay dominates. Turn off `auto_forward_data_parallel` separately if replicas dominate. Disk offload does not shrink an active Hessian/factorization workspace.
- Placement budgets estimate weight and buffer storage. Reserve memory separately for activations, generation KV cache, temporary dequantization, and runtime workspaces.
- Check effective logical ordinals after visibility filtering. After `CUDA_VISIBLE_DEVICES=2`, physical GPU 2 generally appears as `cuda:0` in that process.
- More GPUs do not imply tensor parallelism, equal memory, lower peak memory, or faster quantization. P2P transfer safety and sharded inference safety are separate checks.

Next: [stage-specific troubleshooting](Troubleshooting-and-FAQ#cuda-oom-during-quantization), [lifecycle and save boundaries](Quantization-Lifecycle), or [loading and inference placement](Loading-and-Inference).


Public source for this guide: [docs/multi_gpu_quantization.md](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/multi_gpu_quantization.md) · [gptqmodel/quantization/config.py](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/quantization/config.py) · [gptqmodel/looper/stage_inputs_capture.py](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/looper/stage_inputs_capture.py) · [gptqmodel/utils/p2p.py](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/p2p.py). Examples and declarations target [revision `b8d923dc4`](https://github.com/ModelCloud/GPTQModel/tree/b8d923dc48d22e591afe541367a64cc3523152cb); source citations below use the same implementation revision.

<!-- workflow:start -->
## Workflow at a glance

![Separate memory and device controls. Memory controls govern separate parts of the quantization workload.](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/memory-offload-and-multi-gpu.svg)

**Reading the diagram:** The lanes are independent concerns, not consecutive stages. Cache storage is calibration-only; lazy loading and disk offload are conditional. Pools do not enable tensor parallelism.

<details>
<summary>Text version of the workflow</summary>

- **Source weights: lazy path:** Index checkpoint shards → Read requested tensors → Materialize active work.
- **Calibration cache:** Capture input batches → Choose cache storage → Replay cached batches.
- **Compute placement:** Find eligible devices → Resolve device pools → Place module groups.
- **Completed-module offload:** Finalize module → Write eligible payload → Release tensor storage.

</details>

[Open full-size SVG](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/memory-offload-and-multi-gpu.svg)
<!-- workflow:end -->

## 🔬 Go deeper: storage, scheduling, and allocator behavior

Use the reference below to separate original source storage, active working tensors, replay data, packed completed modules, and final saved files. None is interchangeable with the others; free-threaded Python also does not make every Torch API thread-safe.

## Concepts: what occupies memory

| Resource | Where it comes from | Relevant controls |
| --- | --- | --- |
| Original model weights | Loading and materializing the source checkpoint | CheckpointSource, meta shell loading, device placement. |
| Active quantization work | Module weights, statistics, algorithm workspaces, and intermediate tensors | Dense/MoE device pools, strategy, method-specific workspace configuration. |
| Calibration activations | Cached captured inputs and forwarded data | `CalibrationConfig.spill_path`, `calibration_data_device`, calibration shape/count, asynchronous activation transfers. |
| Forward replicas | Optional module clones for data-parallel forwarding | `auto_forward_data_parallel`. |
| Completed quantized modules | Packed weights and metadata pending final save | `offload_to_disk` and its storage path. |
| Native runtime workspace | Kernel repacking, scratch, execution plans, and current-call decode | Selected inference kernel; see [Kernel Backends Reference](Kernel-Backends-Reference). |
| Allocator-reserved memory | Backend memory allocator state, separate from live tensor bytes | Cache cleanup after safe synchronization; not equivalent to freeing referenced tensors. |

Disk offload can lower resident model memory but does not eliminate peak working memory. A module being quantized or serialized, its activations, and its current workspaces can coexist. Similarly, balancing work across devices does not promise equal byte usage or shard an individual matrix calculation across GPUs.

## Estimate generation KV-cache memory

After `GPTQModel.load(...)` or a successful `model.quantize(...)`, GPT-QModel logs measured parameter and buffer bytes, available device memory snapshots, and an estimated KV-cache footprint for recognized decoder layouts. The cache summary includes bytes per token and sizes at **8,192** and **32,768** tokens for batch size one. The estimate uses the first floating model parameter's dtype when available. A context/batch plan appears when the placement and memory information support one.

These estimates describe the ordinary cache. [TurboQuant](TurboQuant) reduces retained softmax-attention cache storage on supported models. Its eager attention path also allocates temporary dense keys and values.

Call `model.budget(*, reserve=0.1, dtype=None)` on a loaded GPT-QModel wrapper to get a `ResourceBudget`. Its `weights_bytes` counts parameters, buffers, and backend-reported runtime weight storage, skipping meta tensors. This includes the QQQ Torch AVX512 packed cache and GGUF Triton cached scale/minimum planes after those caches are built; runtime aliases of already-counted storage add no bytes. It is a resident-storage snapshot, not a peak workspace estimate. `devices` reports the bytes held by each device and the free and total memory returned by PyTorch for CUDA devices, including ROCm devices exposed through `torch.cuda`. `kv_cache` holds the config-based estimate and `context_limit` is the model's declared limit when available.

Native TTNN entries identify their chip with `backend="ttnn"` and a TT-Metal ordinal, separate from CUDA ordinals. Once the native weight cache is built, its measured DRAM storage contributes to `weights_bytes` in addition to resident host data. If a backend allocation cannot be measured, `budget.unmeasured_backends` names that backend and `budget.weights_coverage == "partial"` means `weights_bytes` is a lower bound. This does not supply TTNN free-memory figures for automatic KV-cache planning.

```python
budget = model.budget()
print("\n".join(budget.describe()))
print(budget.context_batch_plan(batches=(1, 2, 4, 8)))  # (batch_size, max_context_tokens)
if budget.kv_cache is not None:
    print("4k, batch 4 cache bytes:", budget.kv_cache_bytes_for(4096, batch_size=4))
    print("Context for a 4 GiB cache budget:", budget.max_context_tokens(kv_budget_bytes=4 * 2**30))
    print("4k sequences in 4 GiB:", budget.max_sequences(4096, kv_budget_bytes=4 * 2**30))
```

By default, the planner holds back 10% of measured free device memory. For a model split across accelerators, automatic planning uses the tightest limit among devices holding growing KV cache or recurrent state. If placement is unknown or one of those devices has no usable free-memory measurement, `max_context_tokens()` and `max_sequences()` return `None`, and `context_batch_plan()` has no rows. An explicit `kv_budget_bytes` supplies one cache-only budget for the full model. Set it after allowing for weights, activations, workspaces, and runtime overhead. The free-memory measurement is a snapshot taken when `budget()` runs.

`max_context_tokens()` and the context/batch plan cap context at the smallest known `max_position_embeddings` among the recognized decoder stacks. Without a declared limit, the estimator derives the search range from the budget and expands it as needed for a growing cache.

If the budget covers all fixed state and fully populated sliding windows, and no other cache component keeps growing, the result is the declared model limit or `None` if the model declares no limit. In a sharded model, a sliding-window shard that fits at saturation leaves other shards free to set a tighter context limit.

A formatted plan capped by the model omits the device-budget label. `max_sequences()` and the cache-size methods use the requested context as given, so check `context_limit` before using that context for generation.

Use `model.kv_cache_estimate(*, dtype=None)` to get just the `KVCacheEstimate`. You can also estimate from a config before allocating model weights.

```python
import torch
from transformers import AutoConfig
from gptqmodel.utils.kv_cache import estimate_kv_cache, kv_cache_unavailable_reason

config = AutoConfig.from_pretrained("Qwen/Qwen3-0.6B")
estimate = estimate_kv_cache(config, dtype=torch.bfloat16)
if estimate is None:
    print(kv_cache_unavailable_reason(config))
else:
    print(estimate.describe())
    print("32k, batch 4 cache GiB:", estimate.kv_bytes_for(32768, batch_size=4) / 2**30)
    print("Context for a 4 GiB cache budget:", estimate.max_context_tokens(4 * 2**30))
    print("All included layer layouts classified:", estimate.is_exact)
```

| Layout declared by the config | Cache accounting |
| --- | --- |
| Standard full attention / GQA / MQA | Per layer and token: `2 * num_key_value_heads * head_dim * dtype_bytes`; missing KV-head count falls back to attention-head count |
| DeciLM per-layer GQA | Reads `num_key_value_heads_per_layer` for each attention layer |
| Nemotron-NAS per-block attention | Derives KV heads from `num_attention_heads / n_heads_in_group` in each block's attention config. `no_op` and `replace_with_linear` blocks add zero KV bytes. |
| `chunked_attention` (Llama 4) | Caps each layer at `attention_chunk_size`; a missing positive chunk size is unclassified, not guessed as full attention |
| MLA | Per layer and token: `(kv_lora_rank + qk_rope_head_dim) * dtype_bytes`, shared across heads. The same estimate applies to normalized configs with `latent_projection.key_value_rank` and `latent_projection.rotary_dim`. |
| Indexed attention | Adds one persistent key vector of width `index_head_dim` per token to the MLA or GQA cache, using the indexer stream's estimated dtype. Applies to declared `indexed_attention`, `deepseek_sparse_attention`, and `qwen_sparse_attention` layers. |
| Declared sliding attention | Uses `min(tokens, window)` per layer. A declared sliding layer without a positive window uses the 1,024-token fallback. DeepSeek V4 budgets for the full retained prefill allocation. |
| No declared attention kind | Infers sliding attention from positive `sliding_window`, then chunked attention from positive `attention_chunk_size`, otherwise full attention |
| KV-shared decoder tail | The last `num_kv_shared_layers` reuse earlier K/V and add no cache bytes; counted separately by `shared_layers` |
| DeepSeek V4 compressed attention (CSA/HCA) | Counts separate key and value prefill allocations, `ceil(tokens / compress_rate)` pooled entries per stream, and a fixed FP32 tail. CSA counts the compressor and Lightning Indexer. HCA counts the compressor. |
| [DeepSeek V4.1 Flash](DeepSeek-V4.1-Flash-Module-Inventory) | Counts up to `sliding_window - 1` history entries per decoder layer. Each configured KV source layer is charged for the pooled KV and index banks, including spare capacity from bank growth, and an FP32 buffer for the incomplete pooling group. Consumers share those banks. |
| Linear attention / recurrent layers | Counts the fixed convolution and recurrent buffers per sequence when the layout is known, including the recurrent branch of a parallel attention/Mamba layer. |
| Declared `moe` / `mlp` blocks without attention | Counted in `block_layers` with zero KV bytes, not misclassified as full attention |
| Nemotron-H-style hybrid stacks | Reads `layers_block_type` or falls back to `hybrid_override_pattern`. In the pattern, `*` is attention, `M` is recurrent Mamba, and `-` / `E` are cache-free MLP / MoE blocks. |
| Mixed / multimodal decoder stacks | Resolves `layer_types` or `per_layer_config` layer by layer, traverses nested text/thinker/talker/LLM configs, and sums recognized stacks; declared MTP layers reuse the last resolved layer layout |

`kv_bytes_per_token` is the asymptotic growth rate. Capped sliding branches still contribute to `kv_bytes_for(...)`. A model with 32 full-attention layers, eight KV heads, head dimension 128, and an FP16 or BF16 cache uses **128 KiB/token**, or **1 GiB at 8k** and **4 GiB at 32k**, before other memory.

With a known layer-to-device map, both `max_sequences()` and `max_context_tokens()` charge each shard for its recurrent state, including shards with no growing KV cache. For a state-only shard, a batch that fits incurs no additional context limit from that shard. A batch that cannot fit its fixed state gets zero context capacity. Zamba2's `mamba_ngroups` contributes to the Mamba-2 convolution state size. [Recurrent layout and context estimate](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/kv_cache.py) · [Per-device budget](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/resource_budget.py)

DeepSeek V4's sliding cache can retain a view of the full prefill allocation after the window fills. DeepSeek V4.1 Flash's pooled banks can double their capacity during continuation. The estimate budgets retained storage across prefill and continuation chunk sizes. The V4 CSA indexer uses `index_head_dim`, falling back to `head_dim` if unspecified. `KVCacheEstimate.compressed_streams` counts pooled streams across the included layers. [KV-cache estimator](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/kv_cache.py)

For indexed attention, `KVCacheEstimate.indexer_layers` counts layers with a known persistent indexer width. If `index_head_dim` is missing, the estimator counts the known attention cache, lists the missing indexer layout in `partial`, and sets `is_exact=False`. There is no inferred width for that stream.

`state_layers` counts layers with sized recurrent state, and `state_bytes_per_sequence` sums their fixed cost. For a positive context, `kv_bytes_for(...)` includes one copy of that state per sequence. The planning methods include that cost, while `kv_bytes_per_token` measures growth with context. Convolution state uses the estimate dtype. SSM or gated-delta recurrent state defaults to FP32 and honors a declared `mamba_ssm_cache_dtype`.

When the state dimensions are missing, the layer appears in `partial` and counts toward `KVCacheEstimate.unsized_state_layers`. `ResourceBudget.max_sequences()` returns `None` because the per-sequence cost is unknown. Context estimates can still use the known per-token cost or a declared model limit. Read `partial` alongside any reported estimate.

Short or invalid per-layer declarations appear in `partial` and make the estimate inexact. Nemotron-NAS attention options such as `window_length`, `num_sink_tokens`, and `sparsify` also make the estimate partial when set, even if its KV-head count is known.

The utility accepts FP16, BF16, FP32, FP64 and available Torch FP8 dtypes (`float8_e4m3fn`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e5m2fnuz`). `model.kv_cache_estimate(dtype=torch.float8_e4m3fn)` models one byte per attention-cache element, excluding per-head scales. The dtype override affects the estimate only. The config-only utility reads the decoder config's `torch_dtype` or `dtype` when no dtype is supplied and falls back to FP16 if neither field is set. Unsupported dtypes, layouts with no usable cache dimensions, and wholly recurrent stacks can return `None`. Use `kv_cache_unavailable_reason(config)` for a diagnostic. For incomplete estimates, `is_exact` is `False`. See `unclassified` for unrecognized layers and `partial` for missing components of recognized layers. Cache estimates exclude allocator overhead and serving-engine-specific allocations.

See the [resource budget](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/resource_budget.py), [KV-cache estimator](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/kv_cache.py), [model API](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/models/base.py), and [load-time logging](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/models/auto.py).

Per-layer config views may be any non-string `collections.abc.Sequence`, not only lists/tuples. This preserves heterogeneous head counts and dimensions exposed by Transformers, including Gemma 4. If a global head attribute is ambiguous and no usable per-layer value resolves it, that layer remains unclassified rather than using guessed dimensions. These are cache estimates, not changes to the model's attention or cache implementation.

## Configuration reference

The following fields are declared on `BaseQuantizeConfig` in `gptqmodel/quantization/config.py` and exposed through `QuantizeConfig` and its method-specific configurations. Defaults below are declaration defaults; temporary path creation and model/method restrictions can modify the effective runtime state.

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `offload_to_disk` | `bool` | `True` | Offload completed module memory during the quantization loop. |
| `offload_to_disk_path` | `str` | `None` | Directory for offloaded state; when offload is enabled without a supplied path, configuration creates a managed temporary directory. |
| `compute_device_filter` | `Optional[callable]` | `None` | Callback `fn(devices: List) -> List` filtering compute-intensive quantization/forward devices. |
| `calibration_data_device` | `Optional[Union[str, torch.device]]` | `None` | Captured-calibration placement; accepts an explicit device or the special string `"balanced"`. |
| `auto_forward_data_parallel` | `bool` | `True` | Allows automatic module replication for multi-device forwarding where the stage permits. Replication can increase VRAM and preparation time. |
| `auto_dtype_cast` | `AutoDtypeCast` | `AutoDtypeCast.AUTO_NF12` | Store eligible source matrices as lossless NF12 during quantization forwards; `"off"` keeps them dense. This changes source residency, not the requested output method or checkpoint format. See [automatic source storage](#automatic-source-storage-and-layer-offload). |
| `p2p` | `P2PConfig`, `dict`, or `None` | `None` | Process-wide peer-copy policy installed by the looper. `None` uses `P2PConfig` defaults; CPU-only transfers are unaffected. |
| `dense_vram_strategy` | `VramStrategy` | `VramStrategy.EXCLUSIVE` | Placement strategy for the dense/serial module pool. |
| `dense_vram_strategy_devices` | `Optional[List[Union[str, torch.device]]]` | `None` | Explicit dense pool, resolved as a subset of visible/eligible compute devices. |
| `moe_vram_strategy` | `VramStrategy` | `VramStrategy.EXCLUSIVE` | Placement strategy for expert families. |
| `moe_vram_strategy_devices` | `Optional[List[Union[str, torch.device]]]` | `None` | Explicit expert pool; gate/up/down of one expert stay together. |
| `pack_impl` | `str` | `"auto"` | Packing implementation preference. The lower-level `hf_pack_layer` API separately treats a missing `pack_impl` as original packing. |

### Automatic source storage and layer offload

The default `auto_dtype_cast="auto_nf12"` policy replaces eligible aligned BF16 source matrices (and FP16 matrices with an exact BF16 round trip) with packed NF12 for quantization forwards on NVIDIA SM80+ and supported AMD RDNA4 HIP devices. The original dtype and bits are restored when the quantizer needs the source. Embeddings use row-major packed lookup storage; linear sources use canonical NF12. Set `auto_dtype_cast="off"` for dense source storage. This is not a dense-model inference conversion API or an NF12 output-format selector. Escape metadata adds overhead, and calibration workspaces, restored sources, or EoRA intermediates can dominate the peak; smaller packed sources do not guarantee a lower whole-run allocation. See [eligibility and handoff](NF12#automatic-nf12-source-storage-during-quantization).

Layer offload after quantization uses [bounded pinned staging](#completed-module-disk-offload) for dense tensors on NVIDIA GB10.

### VRAM strategy enum and placement units

```python
class VramStrategy(str, Enum):
    EXCLUSIVE = "exclusive"
    BALANCED = "balanced"
```

| Strategy | Dense pool | MoE pool |
| --- | --- | --- |
| `EXCLUSIVE` | Keeps the relevant work on its resolved exclusive placement rather than distributing calculation groups round-robin. | Keeps expert work on the resolved exclusive placement rather than balancing expert families. |
| `BALANCED` | Assigns model-tree calculation groups across the dense pool; related q/k/v projections remain co-located. | Assigns whole expert families across the expert pool; one expert's gate/up/down projections remain co-located. |

The dense pool owns qkv, z, output projections, norms, router, shared expert, and dense MLP modules. It does not mean "all modules of a model that happens to be dense." A MoE model still has dense-path modules; shared experts and routed expert families have distinct placement roles.

`ModuleLooper` normalizes the requested strategies and checks the model's supported dense/MoE strategies. Unsupported strategies fall back to EXCLUSIVE. In `stage_subset.py`, balanced placement uses calculation groups/families as units, not independent round-robin assignment of every leaf linear.

An AWQ scale group anchored on a shared norm can span routed experts on different devices with `moe_vram_strategy=VramStrategy.BALANCED`. AWQ gathers each expert's per-channel reduction on the accumulator device, applies candidate scales on each expert's device, and folds the chosen scale into the norm and expert weights on their own devices. This avoids gathering all of those expert weights on one GPU for the fold. See the [balanced AWQ scale group implementation](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/multi_gpu_quantization.md#awq-scale-groups-on-a-balanced-moe-pool).

### Device pool resolution

The looper starts from devices selected for the configured quantization device/family, applies `compute_device_filter` when supplied, then applies method restrictions and resolves the dense/expert subset lists. Paro's method restriction forces single-device quantization to avoid multi-GPU synchronization issues; supplying several pool devices cannot override that method restriction.

The forward executor applies `compute_device_filter` once per calibration dispatch, before deciding whether to run serially or in parallel. Replica staging and batch assignment use the same filtered pool, so an excluded GPU does not receive a replica. The pack step builds each module's packed weights on the device where it was quantized rather than resolving an index-less `DEVICE.CUDA` to `cuda:0`; a CPU assignment keeps the historical `pack_impl="auto"` selection.

Public configuration normalizes `dense_vram_strategy_devices` and `moe_vram_strategy_devices` with `_normalize_strategy_devices()`: `None` keeps automatic selection, but an explicitly empty list raises `ValueError`. Use `None`, not `[]`, to request the default pool.

The lower-level `_resolve_strategy_device_pool()` then implements these rules:

1. `None` returns the available compute pool. The helper also accepts an empty list internally, but public configuration rejects it before this point.
2. Each explicit device is normalized and must match an eligible available device.
3. Duplicate entries are removed while preserving their first occurrence.
4. Unsupported values or entries outside the available pool raise `ValueError`.

An empty result from `compute_device_filter` is different from a pool validation error: the looper warns and retains the unfiltered device list. Do not use an empty callback result to request "no compute devices." Use explicit device names and return the devices intended for the run.

If forward-device filtering leaves one accelerator, serial forward stages its inputs and module on that surviving device, even when the original layer device was filtered out. Device-thread-pool `wait()` also accounts for eager warmup no-ops, so completing a warmup cannot make the drain return while real work is still pending.

Quantization warmups now use the same explicit device sequence or `compute_device_filter` pool, including when reusing a worker pool; the linear/quantizer prewarm targets the first surviving device. Global synchronization and janitor cache sweeps skip untouched CUDA/HIP primary contexts when the runtime can identify them, and an indexless CUDA family context does not activate unused GPU 0. This avoids reserving context/warmup memory on an excluded NVIDIA GPU merely to initialize workers or wait for unrelated work. It does not remove contexts already created by other work in this process.

An empty filter result retains family-wide warmup, matching the compute fallback. If the runtime lacks the primary-context query, synchronization retains its conservative historical behavior. Some ROCm builds conservatively report all contexts active after the first allocation, which can limit per-index context isolation. See [excluded-device handling](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/multi_gpu_quantization.md#excluded-devices-stay-unclaimed).

### Selecting specific GPUs at load time

Source quantization device sequences may span GPU compute capabilities: for example, an explicit pool can include two CUDA generations. Warmup uses that exact pool (then any `compute_device_filter`) rather than narrowing it to the first GPU's capability group. This relaxation applies to dense-source quantization, which does not select one inference kernel for the whole pool. Already-quantized inference still rejects incompatible capability groups and requires a kernel compatible with every requested target. Do not confuse a quantization compute pool with an inference placement map. See [quantization device selection](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/multi_gpu_quantization.md).

If quantized loading reports mixed CUDA capabilities, restrict GPT-QModel to one card with `device="cuda:0"` or a budget such as `placement=Placement.budget({"cuda:0": "20GiB"})`. To expose several GPUs of the same capability, set `CUDA_VISIBLE_DEVICES` before launching the process. For Transformers' `from_pretrained()`, the corresponding budget argument is `max_memory`. See the [selector diagnostic](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/importer.py).

For source-model quantization and the default already-quantized layer-wise loader, `GPTQModel.load(..., device=("cuda:1", "cuda:2"))` constrains placement to those concrete devices rather than expanding the request to every visible GPU. Lists and tuples of **one or more** indexed non-CPU devices qualify; duplicates are removed in first-occurrence order without broadening the request. Both `device=("cuda:1",)` and `device=("cuda:1", "cuda:1")` select only logical GPU 1. Integer sequences such as `device=(0, 1)` resolve in the active accelerator namespace (Torch `cuda:N` under CUDA or ROCm).

A sequence mixing a concrete ordinal and an abstract selector, such as `device=("cuda:1", "cuda")`, raises `ValueError`. A bare family selector such as `device="cuda"` retains family-wide behavior. For source quantization, use a sequence even for one GPU to constrain the compute pool. For an already-quantized model, a scalar `device="cuda:1"` places the whole model on that device. A bare integer such as `device=1` selects logical accelerator 1 and raises when no active accelerator can resolve the ordinal or when it falls outside the visible range. Use `placement=` to supply explicit inference rules. With explicit non-budget placement, a simultaneous `device=` must agree with the placement's execution device family. See [device placement](Loading-and-Inference#device-placement).

Leave `quantize_config.device` and `compute_device_filter` unset to let the loader propagate the list into the quantization compute filter. An existing filter is preserved, and setting `quantize_config.device` explicitly bypasses that automatic filter installation. The looper chooses its primary forward/activation device from the filtered pool, not from the original family-wide pool. This fixes earlier runs where requesting two GPUs could still use all visible GPUs.

```python
from gptqmodel import CalibrationConfig, GPTQModel, QuantizeConfig

quant_config = QuantizeConfig(bits=4, group_size=128)
model = GPTQModel.load(
    "MODEL_REPO_OR_LOCAL_PATH",
    quantize_config=quant_config,
    device=("cuda:1", "cuda:2"),
    dtype="bfloat16",
)
model.quantize(CalibrationConfig(dataset=calibration_dataset))
model.save("My-GPTQ")
```

Ordinals remain process-logical after `CUDA_VISIBLE_DEVICES`; AMD devices use the active HIP runtime's `cuda:N` spelling, not a Torch `rocm:N` namespace. This controls placement, not inference tensor parallelism; `placement` remains the explicit saved-model placement interface. Method restrictions, selected-device compatibility checks, and dense/MoE pool validation still apply.

### CUDA allocator defaults and wide-layer OOMs

Before importing submodules, `gptqmodel/__init__.py` calls the dependency-light `_alloc_conf.py` helper. Unless a recognized caller setting is nonempty, the helper sets both `PYTORCH_ALLOC_CONF` and its legacy spelling `PYTORCH_CUDA_ALLOC_CONF`:

| Runtime | Package default |
| --- | --- |
| NVIDIA CUDA | `expandable_segments:True` |
| AMD ROCm | `expandable_segments:False` |

Both leave `max_split_size_mb` and `garbage_collection_threshold` at Torch's defaults. The former 256 MiB split cap could prevent reuse of freed blocks and grow reserved VRAM without growing active memory. ROCm still disables expandable segments because ROCm 10.1/gfx1201 testing found incorrect results and illegal accesses after `empty_cache()` released and remapped them. Do not enable them as a generic ROCm OOM remedy. See the [ROCm allocator and startup details](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/rocm-default-environment.md).

Nonempty caller settings take precedence; on ROCm this includes `PYTORCH_HIP_ALLOC_CONF`. If CUDA or HIP was already initialized, the helper makes a best-effort attempt to apply the default to the active native allocator only. Set allocator configuration before Python starts for reliable startup behavior; the helper does not switch an already-selected backend.

The embedding/head requantization tool and the evaluation CLI inherit these package defaults and honor caller overrides. This keeps their ROCm runs on the default `expandable_segments:False` unless the caller sets an allocator configuration. See the [requantization startup helper](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/optimize/_common.py) and [evaluation script](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/scripts/eval_model.py).

Expandable segments do not eliminate every wide-layer allocation failure. GPTQ's FP32 Hessian scales as `columns ** 2 * 4` bytes: at width 40960, the Hessian alone is **6.25 GiB**. Together with its Cholesky factor and cuSOLVER workspace, roughly three such buffers can coexist. Data-parallel devices retain full partial Hessians, and global materialization adds an accumulator on the target device. The native allocator can fail a multi-GiB request despite substantial reported free VRAM, including a `cuMemSetAccess` OOM with expandable segments.

For affected NVIDIA CUDA runs, the async allocator is an option before process startup:

```bash
PYTORCH_ALLOC_CONF=backend:cudaMallocAsync python quantize.py
```

GPTQ logs this escape hatch when native-allocator Hessian OOM handling falls back to CPU. `cudaMallocAsync` is opt-in, not the package default, and does not reduce the mathematical workspace requirement. The repository's multi-GPU guide reports a completed 80-layer run on four RTX 4090s where native allocation failed, and 237/237 bit-identical tensors in a separate native-versus-async comparison; these are measured cases, not capacity guarantees.

On ROCm, the non-native `cudaMallocAsync` backend is **not** a P2P workaround: even ordinary `Tensor.copy_` produced mismatched bytes in the tested configuration. GPT-QModel classifies its cross-device links as degraded and stages covered transfers through pinned host memory; see [allocator-managed peer access](#allocator-managed-peer-access). Prefer the native allocator for multi-GPU ROCm workloads.

On the async backend, `torch.cuda.memory_snapshot()` and `torch.cuda.memory._record_memory_history()` are unsupported. Allocation/reservation statistics, `memory_summary()`, `mem_get_info()`, and `empty_cache()` remain available. `expandable_segments` is a native-allocator feature and is ignored by the async backend.

## Implementation internals

### Completed work and retained references

During multi-GPU MoE quantization, a layer copied to another GPU could stay alive after its forward pass because its expert methods referenced the copy itself. Finished layer copies could accumulate on the additional GPU and cause an out-of-memory error. The forward executor now breaks those reference cycles when it discards the copies, including when a forward raises. This lets the copies' tensors be reclaimed without waiting for a cyclic garbage-collection pass. The live source layer keeps its methods. [Forward executor](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/looper/forward_executor.py) · [Replica cleanup](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/looper_helpers.py)

Device workers drop completed tasks' references before waiting for new work; otherwise the last data-parallel layer replica can remain alive on each GPU after quantization. MoE routing bypass and AWQ padded-router capture remove their temporary `forward` wrappers without leaving a bound method on a replica that originally inherited it. The bypass context also releases its own references on exit, so these hooks no longer keep replicas alive until cyclic garbage collection. Capture/replay paths clear `StopForward` tracebacks that could retain intermediate tensors, and ExLlamaV2 matrix creation restores the caller's current CUDA device. These fixes do not make `empty_cache()` free application-owned tensors. See the [multi-GPU memory lifecycle](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/multi-gpu-memory.md).


### DeviceThreadPool and auxiliary workers

`DeviceThreadPool` lives in **`gptqmodel/utils/threadx.py`**, not a `utils/threadx/` directory. `utils/threads.py` supplies other helpers such as `AsyncManager` and `SerialWorker`; it is not the pool implementation.

```python
def __init__(
    self,
    devices: Optional[Iterable[DeviceLike]] = None,
    *,
    include_cuda: bool = True,
    include_xpu: bool = True,
    include_npu: bool = True,
    include_mps: bool = True,
    include_cpu: bool = True,
    inference_mode: bool = False,
    warmups: Optional[Dict[str, WarmupTask]] = None,
    warmup_devices: Optional[Iterable[DeviceLike]] = None,
    empty_cache_every_n: int = 50,     # <=0 disables janitor
    workers: Optional[Dict[str, int]] = None,  # e.g. {'cpu':4, 'cuda:per':1, 'cuda:0':3}
    intraop_threads_per_worker: Optional[int] = None,
    gc_debounce_seconds: float = 0.02,  # absorb bursty triggers before GC
    gc_min_interval_seconds: float = 0.0,  # throttle janitor passes
    pin_cpu_workers: bool = False,
    pin_accelerator_workers: bool = False,
):
```

The class discovers accelerator/CPU devices or accepts an explicit device iterable, establishes per-thread device contexts, and schedules callables with futures. Worker policies include `cpu`, `mps`, `cuda:per`, `xpu:per`, `npu:per`, and per-ordinal overrides such as `cuda:0`. Virtual aliases share parent-device locks. Unspecified devices default to one worker.

The package-owned `gptqmodel.utils.triton_jit.jit` wrapper serializes cold compiles and rechecks the kernel cache under the lock. Concurrent calls for the same cache key can reuse the first compile. This protects concurrent first use under free-threaded Python for the NVFP4 W4A16, MXFP8 W8A16, and Tenstorrent block-float Triton kernels, as well as the LLVQ trellis walk and shortlist kernels. [JIT wrapper](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/triton_jit.py) · [LLVQ Triton kernels](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/quantization/llvq_triton.py)

| API / facility | Behavior |
| --- | --- |
| `submit(device, fn, /, *args, cuda_event=None, **kwargs)` | Queue work and return a future. A successful `future.cancel()` skips queued work; once it starts, cancellation returns `False` and the future delivers the result or exception. CUDA events are accepted only on CUDA devices. |
| `do(...)` | Synchronous execution interface over the pool. |
| `submit_serial(...)` | Serial scheduling path. |
| `wait(scope=None, *, lock=False)` | Drain all, a family, a device key, or an iterable of devices. With `lock=True`, returns a context manager that drains then acquires writer locks. |
| Locks/counters | Per-device read/write locks, global/family/all locking, completed counters, and in-flight counters. |
| Warmups | `WarmupTask` / `WarmUpCtx` can run device-scoped and thread-scoped initialization. |
| Janitor | Periodic backend cache cleanup with debounce/minimum-interval controls; direct constructor default is 50 completions, and nonpositive values disable it. |
| `shutdown(wait=True)` | Shut down workers with optional waiting. |

The process-global `DEVICE_THREAD_POOL` is a lazy proxy defined in `gptqmodel/__init__.py`; first use calls `get_device_thread_pool()`. Its configured defaults differ from constructing `DeviceThreadPool()` directly:

| Global pool policy | Configured value |
| --- | --- |
| CUDA workers per ordinal | 4 |
| XPU / NPU workers per ordinal | 1 / 1 |
| MPS workers | 8 |
| CPU workers | Computed by `_default_cpu_workers()`, not one fixed portable integer. |
| Model-loader CPU alias | 2 workers |
| Empty-cache interval | 512 completions |
| Torch intra-op threads per worker | `RuntimeConfig.pool_intraop_threads=None`: split the caller's Torch intra-op budget across the pool's workers, with at least one thread per worker. |

Concurrent first callers share one global pool: construction is protected by a lock, and an `atexit` callback is registered before the pool is published. At normal interpreter exit the callback calls `shutdown(wait=True)` on that specific pool, joining workers and the janitor rather than leaving accelerator threads alive during finalization. This fixes teardown aborts such as `terminate called without an active exception` after an otherwise successful run. Cleanup exceptions are suppressed so they do not turn a successful exit into a failure. Import alone still does not construct the pool; separately constructed `DeviceThreadPool()` instances remain the caller's responsibility.

Pool concurrency does not make model mutation thread-safe by itself. Offload and state-dict changes use module-parent locks and scheduler boundaries. `wait()` drains scheduled work; it is not interchangeable with synchronizing every GPU operation created outside the pool.

Each worker installs its Torch intra-op team size once at startup, before its first ATen operation. A helper thread immediately restores the process-global setting while the worker retains its own team; warmup and tasks no longer change the global budget. Pool construction waits for worker setup, so unrelated threads started after construction do not inherit a worker's smaller team. A thread first using Torch during that brief construction window can still observe the transient value. With the default `DeviceThreadPool(intraop_threads_per_worker=None)`, the size is `max(1, torch.get_num_threads() // max(1, pool_workers))`, counting the configured device and virtual workers. This prevents every worker from duplicating the caller's full OpenMP team. A positive explicit value pins the team size; `0` preserves the inherited value. The main library pool reads `RuntimeConfig.pool_intraop_threads` (also available through legacy `KernelConfig`); it accepts `None` or a non-negative integer.

Set `runtime=RuntimeConfig(pool_intraop_threads=2)` on the loader or quantization config to pin worker teams. At load boundaries, a change to `cpu_workers`, `cuda_workers`, or `pool_intraop_threads` drains and replaces an existing singleton pool; changing only the caller's `torch.set_num_threads()` does not resize an existing pool. Worker restarts keep the pool's configured value. Directly constructed pools accept `intraop_threads_per_worker=`. A failure to apply the size logs a warning and leaves the inherited value. The setting leaves the caller's intra-op team unchanged and does not cap independent tokenizer Rayon threads or total process threads. See [the source contract and measured reproduction](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/device-thread-pool-intraop-budget.md).

The pool's temporary `torch.set_num_threads()` change and restore coordinate with GPT-QModel's compiled calls, so a concurrent Dynamo trace cannot overwrite the thread count during either transition. This does not isolate other Torch threads from the brief startup window. See [concurrent compilation and quantization](Loading-and-Inference#concurrent-loading-and-state-validation).

Temporary BLAS thread limits are shared across overlapping scopes: the first scope's limits remain active until the last scope exits, then the original process-wide limits are restored. This prevents concurrent work from leaving later CPU operations pinned to a reduced thread count. OpenMP limits are applied and restored per thread.

`AsyncManager` in `threads.py` accepts callables, returns futures, tracks in-flight tasks, and propagates exceptions through future results. Its `join()` supports a particular future or all tracked tasks with a total timeout budget. It captures the device-telemetry context when work is submitted.

Custom CPU packing code can call `gptqmodel.utils.threadx.cpu_parallel_map(fn, items, *, workers=None, chunksize=1, start_method=None)` with an importable module-level function and picklable items. Results follow input order. With the GIL enabled and at least four logical CPUs, the default process count is `max(2, min(8, logical_cpus // 4))`. The default is zero with fewer than four logical CPUs or with the GIL disabled. Set `KernelConfig.cpu_pack_workers` to override the default. An explicit `workers=` takes precedence. A resolved count of zero or one runs jobs serially.

Each packing worker gets the logical CPU count divided by the resolved worker count, rounded up and limited to one through eight Torch intra-op threads. For example, 36 logical CPUs give eight workers with five threads each by default. The start method defaults to `spawn` on macOS and Windows and `forkserver` elsewhere. Set `KernelConfig.cpu_pack_start_method` to override it. An explicit `start_method=` takes precedence. [CPU packing helper](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/threadx.py)

CPTC uses this worker policy automatically. It groups eligible CPU projections across each layer's pending subsets before finalization. Each submission contains at most twice as many jobs as there are workers. A CPTC run starts warming the pool and the CPU encoder before optional calibration. Finalization installs the returned buffers in the quantizing process, and the pool shuts down when the weight-only loop exits. [CPTC CPU packing](CPTC#quantize-save-and-reload) · [CPTC packing pipeline](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/cptc.md#finalize-packing-pipeline)

Torch's numerical intra-op pool is separate from `DeviceThreadPool`. Tests and the dequantization CLI now default to `min(8, os.cpu_count() or 1)` Torch threads to avoid oversubscribing large container hosts; `optimize/` tools retain their eight-thread default but honor an explicit positive `OMP_NUM_THREADS`. Importing `gptqmodel` does **not** cap the library caller's global pool. An application can explicitly call `gptqmodel.utils.threads.cap_torch_threads(n=None, interop=None)`: an explicit `n` wins, then a positive integer `OMP_NUM_THREADS`, then the capped default. The helper returns the applied intra-op count; inter-op defaults to `min(2, threads)` and is best-effort if parallel work has already started. Existing numerical-library environment values are not overwritten. These are thread-pool defaults, not a cap on quantization device workers or a new quantizer flag. See [thread controls and benchmark overrides](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/thread-caps.md).

Nested calibration transfers recognize dataclasses, namedtuple fields, and cache objects exposing `key_cache`/`value_cache` (or their private-name variants), in addition to ordinary mappings/sequences. This lets eligible P2P copies discover those tensors without changing the existing device, allocator, contiguity, or size eligibility rules; unsupported structures still use the normal transfer fallback.

When a source quantization load explicitly selects device ordinals, initial device-pool prebuild limits eager warmup to those devices. Other discovered devices may still have worker threads, but their accelerator context and warmup are deferred until actual work is submitted. This avoids allocating warmup state on excluded GPUs; it is not a hard visibility filter or a new placement policy. `DeviceThreadPool(warmup_devices=None)` retains all-device eager warmup. Load entry points install the current policy before prebuild and replace an existing singleton pool when its CPU worker count differs, draining the old pool first. Dense and already-quantized loads retune an existing pool without creating one eagerly. Set `runtime=RuntimeConfig(cpu_workers=...)` (or legacy `KernelConfig.cpu_workers`); an unchanged CPU count reuses the pool. [Pool warmup source](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/threadx.py).

### Quantized-checkpoint loading and dispatch

With a compatible packed kernel, `disk>` stores persistent packed buffers such as `qweight`, `qzeros`, and `scales` on disk and materializes them for the forward. Kernels that need to rewrite their packed buffers during initialization, such as the CPU ATen and AVX512 paths, keep those buffers resident. Runtime scratch buffers also stay resident. [Packed-buffer dispatch](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/model.py)

`WeightLoader` validates and reads native checkpoint shards, then installs GPT-QModel execution hooks for sharded or offloaded placements. A model resident on one device can skip per-layer hooks. Disk placement uses `offload_dir`, with the quantized loader falling back to a local `offload_to_disk_path` when available. For a direct forward, put the input on the execution device. See [generation input placement](Loading-and-Inference#baseqmodelgenerate) and the [WeightLoader API](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/weight-loader.md#weightloader).

Use `with align_module_device(parent, execution_device=device):` to access offloaded weights throughout a module subtree. The weights stay available across forwards and nested contexts until the outer context exits. Buffers without a backing entry stay resident. For an explicit execution device, choose a device with tensor storage, such as `"cpu"` or `"cuda:0"`. [Offloaded subtree alignment](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/weight-loader.md#offloaded-subtree-alignment)

For quantized checkpoints, the CPU and disk offload hooks move inputs to the configured execution device and return outputs to the input device. The disk store resolves tied names, such as `lm_head.weight` and `model.embed_tokens.weight`, to one stored tensor when the model shares those weights. See the [dispatch implementation](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/model.py) and [disk store](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/weight_loader/store.py).

When a `cpu>` rule spans decoder blocks and its parent module owns no tensors directly, dispatch splits the rule into placement units. Each CPU-offloaded unit returns the preceding unit's weights to CPU before loading its own. The parent returns the last unit's weights to CPU when its forward completes. This lets a whole-model rule such as `placement="cpu>accel:0"` stage one CPU-offloaded unit at a time and return those weights to CPU between forwards. [WeightLoader offload behavior](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/weight-loader.md#hooks-and-offload-store)

The Torch GPTQ and AWQ kernels reuse their scale-range checks when offload moves a layer between devices in the same dtype. This avoids repeating scale reductions during each round trip while preserving the decode precision. [Decode range cache](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/nn_modules/qlinear/_runtime_cache.py)

When building the model for a packed MoE reload or re-save, the loader places registered fused expert weights and their biases on `meta` before splitting them into per-expert linears. It recognizes both native names such as `down` and released names such as `down_proj`. This avoids copying dense expert values to CPU while creating the placeholders for the packed weights, including the fused down projections in OLMoE. [Fused expert projection parking](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/weight-loader.md#fused-expert-projection-parking)

### Checkpoint-backed source materialization

Indexed loads use the declared shard owner for each selected tensor. An explicitly empty `module_names` selection reads no weights. In-place loads plan source-to-destination assignments before reading the selected tensor payloads. [Weight loader](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/weight-loader.md#indexed-tensor-ownership)

With quantization-time `offload_to_disk=True`, `CheckpointSource` fills a meta shell with the weights needed by the active layer. Its checkpoint session validates shard paths and headers, then reads just the byte ranges needed to build each tensor. CPU views can retain their mapped ranges until the tensors are freed, while device copies can release the mapping once copied. Shards may contain multiple layers.

When materializing one defused expert backed by a fused MXFP4 checkpoint tensor, the reader selects that expert's blocks and scales by byte range, then applies any required gate/up split. It can reuse the checkpoint session's tensor catalog across lazy reads. [Lazy checkpoint materialization](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/lazy-checkpoint-materialization.md)

The default indexed materialization budget is **4 GiB per tensor**, which covers the 3.75 GiB BF16 per-layer embedding in Gemma 3n. If a checkpoint weight exceeds that budget, the index gives that tensor a separate allowance equal to its stored byte size. An explicit `limits=` on `gptqmodel.weight_loader.CheckpointIndex` controls the budget instead. [Shared checkpoint index](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel_torch/datashoal_limits.py) · [Apertus 1.5 troubleshooting](Troubleshooting-and-FAQ#apertus-15-token-embedding-left-on-meta)

The translator maps runtime names back to checkpoint keys using model-definition aliases, expert splits, weight ties and reversed conversion rules. When inferring those rules, it checks the model’s own mapping first, then falls back to GPT-QModel’s bundled table. [Checkpoint translator](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/weight_loader/translate.py) Constructor-owned buffers such as rotary frequencies are rebuilt when a template is available. To materialize a subtree, the wrapper's `shell_module_materialize()` accepts an explicit dotted `module_path`. For the root, use `module_path=""`.

During bulk materialization, `CheckpointSource.sync_all_meta()` reuses a tensor when both its source selection and destination conversion match. A different target shape, dtype, transpose or padding policy, or parameter gradient setting gets its own materialization. [Bulk materialization reuse](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/lazy-checkpoint-materialization.md#bulk-sync-reuse)

For lazy loads of released safetensors checkpoints, the translator tries the exact runtime tensor name first, then checks recognized checkpoint aliases. For example, it can fill `token_embedding.weight` from `embed_tokens.weight`, `self_attn.q.weight` from `self_attn.q_proj.weight`, and `self_attn.out.weight` from `self_attn.o_proj.weight`. It also maps an MoE block's `mlp.router.weight` to the published `mlp.gate.weight` and can fill split experts from `gate_proj`, `up_proj`, and `down_proj` weights. This happens automatically when the shell requests a tensor. [Checkpoint translator](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/weight_loader/translate.py) · [Troubleshooting tensors left on meta](Troubleshooting-and-FAQ#lazy-source-weights-left-on-meta)

OSTQuant can provide the GPTQ loop with a `CheckpointSource` after training and fusion. Enable `ost_stage_fused_checkpoint` to stage the fused weights in a temporary safetensors checkpoint for on-demand layer loading. See the [OSTQuant recipe](Rotation-Smoothing-and-Norm-Tuning#ostquant-before-gptq).

Use a safetensors source or a supported native GGUF path. A pickle checkpoint must be converted before loading it with GPT-QModel. Source materialization supplies original weights to active work. Completed-module offload keeps processed weights in file-backed CPU storage. See [checkpoint-backed materialization](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/lazy-checkpoint-materialization.md) and [checkpoint validation](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/weight-loader.md#checkpoint-safety).

### Resharding existing checkpoints

`gptqmodel.reshard()` changes an existing local **safetensors** checkpoint's file layout by copying tensor bytes. It preserves the quantization format and works without loading or dequantizing the model. When exporting from a loaded model, see [`model.save(split_by="layer")`](Packing-Formats-and-Compatibility#writer-behavior-and-container-files) for the writer's per-layer layout.

```python
from gptqmodel import ShardConfig, ShardLayout, reshard

output_path = reshard(
    "/models/source-checkpoint",
    "/models/source-checkpoint-per-layer",
    ShardConfig(layout=ShardLayout.PER_LAYER_WITH_SINGLE_GLOBAL),
)
```

```python
def reshard(
    from_model,
    to_model_path: Union[str, os.PathLike],
    config: Optional[ShardConfig] = None,
    *,
    shard_config: Optional[ShardConfig] = None,
    overwrite: bool = False,
    trust_remote_code: bool = False,
) -> str:
    ...
```

| `ShardLayout` | Output | `max_shard_size` behavior |
| --- | --- | --- |
| `PER_LAYER_WITH_SINGLE_GLOBAL` (`"per_layer_with_single_global"`), default | One directory per transformer layer, plus exactly one root `global.safetensors` and `model.safetensors.index.json` | Splits oversized layer groups; never splits the global group |
| `PER_LAYER` (`"per_layer"`) | Per-layer directories plus root `model-00001-of-0000N.safetensors` shards for non-layer tensors and an index | Applies to both layer groups and the non-layer root group |
| `SINGLE` (`"single"`) | One root `model.safetensors`, no index | Ignored; all tensors go into one file |

GPT-QModel loads both per-layer layouts. SGLang currently cannot load shards in nested layer directories. For SGLang, use a flat export such as `model.save(save_dir, split_by=None)`. [SGLang integration](Serving#sglang-integration)

`ShardConfig` defaults are `layout=ShardLayout.PER_LAYER_WITH_SINGLE_GLOBAL`, `max_shard_size="4GB"`, and `layer_prefixes=None`. The default is 4,000,000,000 bytes. `KB`/`MB`/`GB` use decimal powers, while `KiB`/`MiB`/`GiB` and bare `K`/`M`/`G` use binary powers. Setting `max_shard_size=None` disables size-based splitting; a single tensor is never split, so an oversized tensor can exceed the limit. A layer normally uses `model.layers.0/layer.safetensors`, with numbered files when its group needs splitting. The default global file contains embeddings, lm-head, norms, and all other non-layer tensors; it must not be renamed to `model.safetensors`, which Transformers would prefer over the index and then ignore the layer shards.

The source can be a local checkpoint directory, a safetensors file/index path, or a loaded `GPTQModel` with a valid `model_local_path`. A loaded model still identifies the on-disk checkpoint: this API does not export unsaved in-memory changes.

| `from_model` input | Selected weights |
| --- | --- |
| Directory or loaded model | The first standard index found (`model.safetensors.index.json`, then `pytorch_model.safetensors.index.json`); otherwise discovered safetensors files excluding those owned by referenced local adapters |
| Standalone `.safetensors` file not listed in a standard index | Only that file, not neighboring checkpoints |
| `.safetensors` shard listed in a standard index | The **complete indexed checkpoint**, including when the shard is nested under a layer directory and the index is at the checkpoint root |
| Explicit `.safetensors.index.json` file | Only the shards named in that index, even if a different standard index is present |

For a named shard such as `checkpoint/model.layers.0/layer.safetensors`, source selection searches its directory and ancestors for a standard index that references that exact file. It recovers the owning checkpoint root so the full tensor map and root config/tokenizer files are preserved. Without a matching index, only the named file is selected.

An explicitly selected index must pass normal shard/tensor validation; an invalid selection fails rather than silently switching sources. An unrelated invalid standard index does not override a named standalone file. If multiple matching standard indexes contain a named shard, their resolved tensor-to-shard maps must agree; otherwise selection raises and the caller must name the intended index explicitly. See the source [selection flow](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/reshard-source-selection.md).

`config` and its alias `shard_config` are mutually exclusive. The destination must be separate from the source, neither a parent nor a child of it, and not a symlink. A nonempty destination requires `overwrite=True` (replacement, not an in-place reshard). Output is written to staging before replacement. The old destination is moved into a uniquely reserved backup directory; a failed publish attempts to restore it. If restoration also fails, the backup is retained and its path is logged rather than deleting the only remaining copy. After successful publication, backup cleanup failure is a warning, not a failed reshard.

Layer prefixes come from the loaded model/definition when possible and are supplemented by **every** recognized transformer-layer stack found in tensor names, including one-layer vision/text stacks alongside a larger decoder or several one-layer stacks. Numbered non-layer modules such as `mlp1.0` stay global. For custom layouts or missing config, set `ShardConfig(layer_prefixes=["model.layers"])` explicitly. `trust_remote_code=False` is the default; enable it only for checkpoint code you trust when deriving prefixes from config.

DataShoal reads the safetensors headers and streams the selected payloads byte-for-byte into the new shards. The output index's `metadata.total_size` is the sum of indexed tensor payload bytes. Config, tokenizer, processor, and eligible nested auxiliary files are copied alongside the new weight layout. When the config's `adapter.path` points to a local directory inside the checkpoint, resharding copies the adapter config and weights to the same relative path in the destination; it does not merge them into the base shards or fetch external adapters. Pickle checkpoints require conversion to safetensors first; no CLI or standalone GGUF export is implied. [`gptqmodel/reshard.py`](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/reshard.py)

### Completed-module disk offload

Post-quantization layer offload uses the shared host transfer policy for parameters and buffers and leaves meta tensors in place. On NVIDIA GB10, the staging chunk is up to 64 MiB per dtype, or up to 1 MiB for `w4afp8` and `w4a_nvfp4`. [Layer offload implementation](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/models/base.py#L7150-L7157)

GPU packing, checkpoint offload, EXL3 quantization, and device placement use the same policy for covered host transfers. Dense strided tensors on NVIDIA GB10 pass through bounded pinned scratch even for small copies, and the returned tensor is readable in ordinary pageable CPU memory. When pinned allocation fails, the helper reuses available scratch or retries with smaller chunks down to one element before raising. Other devices use ordinary host transfers through this policy. [GB10 host transfers](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/multi_gpu_quantization.md#gb10-device-to-host-transfers) · [Host transfer implementation](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/host.py) · [NF12 Torch encoding](NF12#configuration)

Both quantization loopers create a private `run-<id>` directory under `offload_to_disk_path`. The active path is `model.quantize_config.offload_to_disk_path`. The model keeps the run directory while its modules depend on files there, including after `save()`. Keep the backing files while using the live model. The exported checkpoint is independent of the scratch directory. [Run-directory ownership](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/offload-run-directories.md)

`offload_to_disk=True` keeps completed modules as ordinary CPU modules. GPT-QModel writes live parameters and buffers to a per-module `filebacked.safetensors` file and rebinds them as views of that file. The OS can drop clean pages under memory pressure and reread them when needed. The CPU model can run forward, move to another device, and save normally. Inference-time `disk>accel:0` placement uses execution hooks to stage weights onto the target device. [File-backed modules](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/weight_loader/filebacked.py)

In-session offload files become readable after the writer atomically renames them. The session uses the OS page cache and leaves writeback to the OS, avoiding a synchronous disk flush per module. Use the saved checkpoint or configured resume artifacts for recovery after a crash.

Use separate sibling directories for live offload and export. Saving raises `ValueError` if the export directory is the live offload root or contains it, or if it contains a live file-backed module's backing file. The check resolves symlinks. [Save-path validation](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/model.py)

On Unix with Python 3.13 or newer, the weight loader uses `mmap(trackfd=False)` where supported so long-lived safetensors views do not retain duplicate file descriptors. On earlier Python versions, GPT-QModel tries to raise the process's soft `RLIMIT_NOFILE` at load and quantization entry, up to the hard limit or at least 65,536 if the hard limit is unlimited. A hard limit below 4,096 triggers a warning because large MoE runs can exhaust it. [File descriptor handling](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/fd_limit.py)

Weight-only runs such as RTN can use the default `offload_to_disk=True` with GPTQ or AWQ GEMM export. The weight-only looper restores ordinary parameters after CPU staging so packers can take tensor views without raising `Inference tensors do not track version counter`. The file-backed writer also handles tensors without version counters before serialization. [Weight-only finalization](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/looper/weight_only_looper.py)

When quantization finalizers offload sibling modules concurrently, the writer snapshots each module's entries while finding shared tensors. This preserves ties outside the offloaded module and avoids `dictionary changed size during iteration` failures when another worker installs packed buffers or removes dense weights.

The low-level `gptqmodel.utils.offload.offload_to_disk()` accepts a module or dotted module paths from the supplied model. Use `module_name` to supply the known path for a single module. It skips already-meta modules and subtrees without tensors. With `force=False`, modules with at most 4 KiB of state-dict data move to CPU. With `force=True`, eligible small modules can also be file-backed. [Offload implementation](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/offload.py)

Completed GPTQ modules retain their live `qzeros` layout in the backing file. The exported checkpoint still uses its declared format. A supported resumed packed module is filled from its checkpoint artifact with `load_state_dict(assign=True)`, and its nonpersistent scratch buffers are allocated separately. A schema or artifact mismatch fails before the module is installed. [Quantization continuation](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/in-session-model-after-offload.md) · [GPTQ zero-point layouts](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/gptq-qzero-runtime-layout.md)

At loop exit, GPT-QModel materializes remaining source-backed meta weights and re-ties declared shared weights. On failure or cancellation, the loopers attempt to clean up in-flight work and materialize remaining source-backed tensors before re-raising. Finalization also checks whether packed kernels support their execution device. For example, CPU GPTQ layers packed with `BACKEND.TRITON` can switch to `TorchLinear` while preserving the packed buffers. See [quantization finalization](Quantization-Lifecycle#8-finalization-offload-and-garbage-collection).

### Safetensors reference offload

When an untouched module matches the source safetensors file byte for byte, GPT-QModel can rebind its CPU tensors to views of the existing shard and skip writing a second copy. It checks tensor names, shape, dtype, byte ranges, and contents. Changed modules take the regular file-backed path. Keep the source checkpoint available while in-session tensors still reference it.

When one `offload_to_disk()` call handles several base modules, it reads the source checkpoint index and shard headers at most once. Each eligible module still gets its own tensor verification. [Safetensors reference offload](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/safetensors-reference-offload.md)

The offload resolver also checks released tensor names when the canonical runtime name is absent from the source. For example, a Llama `model.token_embedding.weight` can reference a byte-identical `model.embed_tokens.weight`. Missing or sliced sources and changed tensors use the regular file-backed path. [Released checkpoint names](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/safetensors-reference-offload.md#released-checkpoint-names)

The export reader still accepts existing offload indexes that reference external safetensors shards. It resolves entries relative to the nearest module scope and checks the stored tensors against the export plan. Keep referenced shards outside the output directory and available through export. See [safe repeated export](Packing-Formats-and-Compatibility#safe-repeated-export-and-authenticated-shard-reuse) and the [reference-offload contract](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/safetensors-reference-offload.md).

### Spill calibration layer inputs to disk

An interrupted input capture closes its partial cache and cleans up the scratch files it created. [Capture cleanup](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/calibration-config.md#scratch-cleanup-after-failed-capture)

Set `CalibrationConfig.spill_path` to a writable scratch directory when the cached hidden states between calibration layers put pressure on host RAM or VRAM. It accepts a string or a path-like object and defaults to `None`, which keeps the ordinary looper cache in memory. `offload_to_disk` controls completed-module weight storage separately.

```python
from pathlib import Path

from gptqmodel import CalibrationConfig

model.quantize(
    CalibrationConfig(dataset=calibration_texts, spill_path=Path("./calibration-scratch")),
)
```

Eligible first-layer capture and complete replay passes through the shared looper write one safetensors file per batch under a private directory for that pass. Replay verifies the shard and reads the batch back onto its recorded device. The temporary directories are removed when their cache sequences are released. Allow disk space for overlapping passes and I/O on every replay.

Per-batch masks, position IDs, and keyword arguments remain in memory. The initial capture also stays in memory for concurrent module-tree branches, unknown batch counts, extra positional layer inputs such as those in Gemma 3n/4, and the separate looped-decoder capture path. Early-stop subset forwards do not produce outputs to spill. For resumable runs, [checkpoint boundaries](Quantization-Lifecycle#composition-and-publication-order) serialize the spilled inputs as a list and restore it in memory.

See the [calibration source guide](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/calibration-config.md#spilling-layer-inputs-to-disk).

### Disk-backed layer-output sequences

During a spilled replay pass, the writer copies each result to CPU directly from the compute device and records the cache device separately for readback. A zero-row marker preserves the batch index so the next batch still receives its own mask and position IDs. If serial or parallel replay raises, it removes the failed pass's temporary output files before propagating the error. Serial replay places the layer at most once per pass when it owns placement. [Replay executor](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/looper/forward_executor.py) · [Spill storage](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/looper/input_cache.py)

`gptqmodel/looper/input_cache.py` provides `DiskBackedLayerOutputWriter` and `DiskBackedLayerOutputSequence`. The looper selects its temporary writer for eligible replay outputs when `CalibrationConfig.spill_path` is set. The storage API below also supports durable sequences for callers that construct the writer directly.

The writer requires a root directory plus keyword-only `layer_index`, `expected_batches`, and a nonempty, JSON-compatible `provenance` dictionary. `shard_batches` defaults to `128`; `on_finalize` defaults to `None`. `put(index, [tensor])` accepts exactly one tensor with a positive first dimension per batch and stages a detached, contiguous CPU tensor. `append([tensor])` supports sequential collection. With `shard_batches > 1`, each arriving batch spills atomically to a temporary safetensors file; pending entries retain paths and hashes rather than activation tensors. Assembly reads and verifies one complete shard at a time, bounding writer-owned activation residency to the incoming batch plus one assembled shard instead of accumulating every incomplete shard. A one-batch shard flushes immediately. Caller-held tensors and serialization scratch still consume memory.

```python
import torch
from gptqmodel.looper.input_cache import (
    DiskBackedLayerOutputSequence,
    DiskBackedLayerOutputWriter,
)

# Synthetic output for the storage API, not a model calibration example.
writer = DiskBackedLayerOutputWriter(
    "/path/to/replay-cache",
    layer_index=0,
    expected_batches=1,
    provenance={"model_revision": "my-revision", "calibration_id": "my-data"},
)
writer.put(0, [torch.ones(2, 4, 8, dtype=torch.bfloat16)])
outputs = writer.finalize()
assert len(outputs) == 1
assert outputs.row_counts == [2]
reopened = DiskBackedLayerOutputSequence.open(outputs.root)
first_batch = reopened[0][0]  # CPU tensor; slices return lists of batches.
```

Publication uses `.layer-000000.partial` and atomically renames it to `layer-000000` only after all expected batches are committed. The writer defaults to `durable=True`. In that mode, `abort()` drops pending bookkeeping and removes uncommitted batch spills but deliberately preserves committed shards and progress. Reconstructing the writer with the same identity resumes verified shards and removes leftover uncommitted spills. Inspect `committed_indices` to avoid recomputing completed shards. Changes to provenance, batch geometry, missing/corrupt shards, escaping paths, or symlink shard paths are rejected rather than silently reused. Callers must supply provenance identifying their actual model, calibration, and replay settings. Generic calibration spill uses `durable=False` and skips fsync and the resume journal.

`DiskBackedLayerOutputSequence.open(root, verify_hashes=True)` checks complete-manifest structure, its SHA-256 digest, shard coverage, and XXH3-128 shard hashes by default. Every subsequent batch read rechecks path containment, the shard hash, and tensor shape before returning it, including sequences returned by `finalize()`. `verify_hashes=False` skips only eager hashing at open; it does not disable verification during replay. These are local integrity checks, **not cryptographic authentication of an untrusted producer**. Reads map the requested batch on CPU before moving it to its recorded device. Sequences reopened from disk and batches carried over by a resumed durable writer default to CPU.

GPT-QModel now computes XXH3-128 shard hashes internally and can verify shards written by versions that used the `xxhash` package. For large inputs, GPT-QModel can JIT-build a CPU helper and falls back to Python if that build is unavailable. [Checksum implementation](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/_xxh3.py)

### Shared temporary-directory lifetime

`_SharedTemporaryDirectory` in `quantization/config.py` wraps `tempfile.TemporaryDirectory`. `_create_temp_offload_dir()` uses prefix `"gptqmodel_"`. If `offload_to_disk=True` and no path is supplied, `_ensure_offload_temp_dir()` stores this wrapper in `_offload_temp_dir` and sets `offload_to_disk_path` to its name.

Both `__copy__()` and `__deepcopy__()` return the same wrapper. The deep-copy method also records itself in `memo`. Copied configuration objects therefore share one directory handle rather than creating independent owners that can prematurely remove each other's backing files. The wrapper exposes `.name` and `.cleanup()`.

Managed temporary storage is a lifecycle convenience, not a durable checkpoint location. Keep the configuration/handle alive for the run, finish save/restoration before cleanup, and supply an explicit persistent scratch location if the run must retain its working files beyond temporary-directory lifetime.

### Disk throughput estimation

```python
def estimate_disk_io_speed(write_size_bytes: int = DEFAULT_WRITE_SIZE) -> float:
```

| Property | Value |
| --- | --- |
| `DEFAULT_WRITE_SIZE` | `100 * 1024 * 1024` bytes (100 MiB). |
| `BUFFER_SIZE` | `32 * 1024 * 1024` bytes (32 MiB). |
| Method | Sequential writes to a temporary file; flush and `fsync` before calculating rate. |
| Return unit | **Bytes per second**, not MB/s. The looper converts for display. |
| Invalid input | Nonpositive write size raises `ValueError`. |
| I/O failure | Logs a warning and returns `0.0`. |
| Nonpositive measured elapsed time | Returns positive infinity. |

`module_looper.py::io_write_performance()` caches the write-speed result for the process when disk writes are enabled. The benchmark uses the system temporary-file location, so it may measure a different filesystem from an explicitly configured offload path. Treat it as a diagnostic estimate, not a benchmark of every destination or a guarantee that offload will be bandwidth-bound.

### Calibration-cache placement and forwarding

Capture preserves the execution placement of an already resident branch. It distributes the captured batches across eligible devices as whole batches, keeping all tensors for a batch together. [Input capture placement](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/model-tree-resolution.md#input-capture-placement-for-concurrent-branches)

`StageInputsCapture` in `looper/stage_inputs_capture.py` materializes the first decoder layer on CPU unless a deferred floatx-source path intentionally leaves it lazy. In the ordinary capture path, `cur_layer_device` is CPU. `calibration_data_device=None` uses that current layer device; it does not mean "automatically distribute calibration tensors over all GPUs."

| Setting | Capture behavior |
| --- | --- |
| `None` | Store captured inputs on the current capture-layer device, CPU in the ordinary path. |
| `"cpu"` or an explicit accelerator | Move captured data to that device. This is cache storage placement, not a request to run every quantization stage there. |
| `"balanced"` | Select devices of the quantization device family, apply `compute_device_filter`, and assign captured batches round-robin. An empty filtered result falls back to the discovered list; if no candidates exist, the current layer device is used. |

Captured hidden states, attention masks, position IDs, and supported nested keyword tensors follow the selected batch-storage device. Balanced activation placement is independent from balanced dense/MoE weight/work placement. Selecting both can increase cross-device traffic even when it lowers per-device storage.

During the final post-quantization replay that supplies the next layer's activations, the looper releases each in-memory input batch after its output is ready. This limits overlap between the current layer's inputs and the next layer's inputs. Replay into a separate pristine cache preserves its source inputs, and disk-backed input sequences stay immutable. [Replay executor](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/looper/forward_executor.py)

`auto_forward_data_parallel=True` permits, but does not force, forward replicas. `stage_subset.py` combines it with other serial constraints; an explicit forward placement map, model placement overrides, or stage requirements can make a subset serial. Setting it to `False` forces that subset toward the serial forwarding path without removing the separately configured calculation pools. Model-specific placement exclusions are applied before preferred quantization-device state is recorded.

Layer `pre_quantize()` staging now selects the first concrete device from the same forward-device pool and `compute_device_filter` used by the loopers. Both META materialization and CPU-to-accelerator moves honor that selection, so choosing only `cuda:1` no longer stages each layer on the default `cuda:0`. An empty filter result retains the discovered pool, matching the looper's existing fallback.

The default deepcopy-based replication path reuses the original layer on a requested device where **all parameters and buffers** already reside; only other devices receive copies. Forward workers skip a full parameter/buffer rehome when the replica is already resident, while retaining synchronization before execution. This removes an unnecessary full-layer allocation on the staging GPU; genuine cross-device replicas still cost memory. See [multi-GPU staging](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/multi_gpu_quantization.md).

A batch that produces no output is not an error: the MoE early-stop path deliberately returns `module_output=None`, and `run_parallel` in `looper/forward_executor.py` skips it just as `run_single` does, instead of raising `RuntimeError: Forward batch returned no output`. Multi-GPU runs that reach an early-stopping subset therefore complete like the single-device run.

### CUDA event activation buffers

`utils/cuda_activation_buffer.py` provides an asynchronous device-to-host transport separate from ordinary calibration-cache configuration.

```python
def __init__(
    self,
    device: torch.device | str | int,
    stream: Optional[torch.cuda.Stream] = None,
    pin_memory: bool = True,
    host_allocator: Optional[Callable[[torch.Size, torch.dtype, torch.layout], torch.Tensor]] = None,
    host_reclaimer: Optional[Callable[[torch.Tensor], None]] = None,
) -> None:
```

```python
def capture_async(
    self,
    activation: torch.Tensor,
    *,
    meta: Any = None,
    enqueue: bool = True,
) -> ActivationPacket:
```

| Component / method | Contract |
| --- | --- |
| `ActivationPacket` | Dataclass with `event`, `host_tensor`, optional `meta=None`, and `created_at` from `time.perf_counter`. |
| Device | CUDA must be available; constructor rejects non-CUDA devices and resolves an unspecified CUDA ordinal to the current device. Captured tensors must match the buffer device exactly. |
| Copy | Detaches the activation, makes it contiguous if needed, allocates CPU storage, makes the copy stream wait for the producer stream, enqueues a nonblocking copy, records the source on that stream to protect allocator lifetime, and records an event. |
| `pin_memory` | Defaults to `True` for internal host allocation. A custom allocator must return pinned CPU tensors. |
| `enqueue` | Defaults to `True`; `False` returns a packet without putting it on the drain queue. Caller then owns its synchronization/lifetime. |
| `drain(wait=True, max_items=None)` | Collect queued packets FIFO, synchronizing each event by default; with `wait=False`, consumers must synchronize before reading. |
| `recycle(packet)` | With a host reclaimer configured, synchronizes the packet event before returning pinned storage to the pool, including packets obtained without waiting. Without a reclaimer it is a no-op. |
| `pending_count()` / `len(buffer)` | Lock-protected approximate queued count, not a count of every live host or GPU tensor. |
| Context exit | Drains with `wait=True`. |

```python
from gptqmodel.utils.cuda_activation_buffer import CudaEventActivationBuffer

# activation must be a CUDA tensor on cuda:0.
with CudaEventActivationBuffer("cuda:0") as buffer:
    buffer.capture_async(activation, meta={"layer": 0})
    for packet in buffer.drain():
        # drain() has synchronized the copy event.
        process_cpu_activation(packet.host_tensor, packet.meta)
        buffer.recycle(packet)
```

Do not read host storage before the event completes. The caller may release the source reference after `capture_async()` returns: `record_stream()` delays allocator reuse until the copy is safe. It does **not** permit in-place source mutation before the event completes. `recycle()` waits before invoking a configured host reclaimer, but external pools must obey the same rule. The internal queue is not a memory-budget mechanism: consumers must drain promptly and manage how many activations they retain. Pinned host RAM remains a limited resource even when GPU pressure drops.

### AMD last-level cache hints for benchmarking

`gptqmodel/rocm_llc.py` only reports AMD cache geometry from HSA: `cache_levels(device)` returns the L1–L4 sizes in bytes and `last_level_cache_size(device)` returns the last-level cache (Infinity Cache / MALL), falling back to L2. GPT-QModel no longer attaches `last_level_cache_size` to Torch device properties or rewrites Inductor's flush sizing, and the `KernelConfig(rocm_llc=...)` switch was removed; use the upstream PyTorch fix for Inductor. A reported size is a hint, not reserved or pinnable cache capacity. `python -m gptqmodel.rocm_llc` inspects reported cache levels.

### Device inspection and usage measurements

`utils/device.py` contains representative-device queries and DeviceSMI-backed memory readings.

| Helper | Behavior / limitation |
| --- | --- |
| `get_device(obj)` | Returns a tensor's device or, for a module, the device of its first parameter. If there are no parameters, it checks the first buffer and falls back to CPU. The lookup stops at the first match. |
| `get_device_new(obj, recursive=False, assert_mode=False, expected=None, check_index=False)` | Optional recursive scan and placement assertions. Type equality is checked by default; `check_index=True` also requires matching ordinals. |
| `get_gpu_usage_memory()` | DeviceSMI memory usage for `CUDA_0`, divided by 1024 cubed: GiB, not an aggregate over all GPUs. |
| `get_cpu_usage_memory()` | DeviceSMI CPU memory usage divided by 1024 cubed: GiB. |

A model sharded over several devices can have a representative first device without all of its tensors living there. For materialized modules, `move_to(obj, device)` checks every registered parameter and buffer before skipping a move. Use explicit assertions and per-device instrumentation when checking placement. DeviceSMI usage, Torch live allocations, Torch allocator reservations, and process memory are different metrics. [Module movement](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/model.py#L416-L462)

### Structured device telemetry

`utils/device_telemetry.py` uses a `ContextVar` with default `False` and a lock-protected process record list. `TelemetryConfig.device` also defaults to `False`; enable it with the config's telemetry object or mapping.

```python
from gptqmodel import QuantizeConfig
from gptqmodel.utils.device_telemetry import (
    clear_device_telemetry_records,
    get_device_telemetry_records,
)

quant_config = QuantizeConfig(telemetry={"device": True})
clear_device_telemetry_records()
# Load and quantize using quant_config, then inspect emitted placement events.
records = get_device_telemetry_records()
```

| API | Behavior |
| --- | --- |
| `device_telemetry_scope(enabled)` | Strict boolean validation; set/reset the current context flag. |
| `with_quantization_device_telemetry` | Derive the invocation setting from `model.quantize_config.telemetry.device`. |
| `capture_device_telemetry` | Capture the setting for queued work and reset reused worker context afterward; the thread pool and async helper use it. |
| `emit_device_telemetry(event, **fields)` | When enabled, normalize fields, add `event` and rounded wall-clock `ts`, append under lock, and log the record. |
| `get_device_telemetry_records()` | Return copied record dictionaries. |
| `clear_device_telemetry_records()` | Clear stored records under lock. |

Telemetry reports instrumented placement/scheduling events; it is not continuous allocator tracing. Records are process-local and accumulate until cleared. Context propagation prevents one job's setting from leaking into later work on the same thread, but applications still need to distinguish their own runs when sharing a process.

### MemTracker: accounting and cache cleanup

```python
def __init__(self, auto_gc_bytes: int | str | None = "auto") -> None:
```

`MemTracker` accounts for explicit tensor/module objects, not every allocation automatically. `allocate()` adds measured bytes; `free()` subtracts measured bytes, accumulates freed counters, and may trigger backend cache cleanup. Neither method destroys the supplied Python object. Drop actual owners/references separately.

| API / behavior | Detail |
| --- | --- |
| Accepted objects | A tensor, module, or tuple of tensors/modules; unsupported tuple members raise `TypeError`. |
| Module scan | Parameters and buffers recursively, including packed state. |
| Storage deduplication | Within an object measurement, shared dense storage is counted once using storage pointer and byte size; meta tensors are skipped. Sparse components are measured separately. |
| Multiple top-level inputs | Each tuple item is measured separately before aggregation; shared storage across separate top-level items can therefore be counted more than once. |
| `allocated(device=None)` / `freed(device=None)` | Return `(byte_count, formatted_string)`; omitted device aggregates counters. Family-only queries can sum ordinals. |
| `reset()` | Clear allocation/freed/GC counters, not free model storage. |
| `set_auto_gc(...)` | Accept nonnegative integer thresholds, `"auto"`, or `None`. Here **`None` requests auto detection**, not unconditional disabling; use `0` to disable threshold triggering. |

Auto detection uses one third of the smallest visible CUDA device's total memory. It is disabled when CUDA is unavailable or detection fails. Thresholds track accounted freed bytes per device; after successful backend empty-cache cleanup, that device's freed counter resets and GC counters increase. The helper supports CUDA/XPU/MPS/NPU cache calls where available; exceptions or unsupported backends leave cleanup unsuccessful. CUDA and ROCm cache cleanup restores the calling thread’s previous current device even if cleanup fails. [Backend cache cleanup](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/memory.py).

This is accounting-triggered allocator cleanup, not a proof that all references were released or that a live model fits. Repeatedly allocating/accounting the same object without matching bookkeeping can inflate counters. Shared-storage deduplication within one measurement is not a global ownership database.

### VRAM estimates and layer sizes

`utils/vram.py` supplies static size estimates:

```python
def compute_module_sizes(
    model: nn.Module,
    dtype: Optional[Union[str, torch.device]] = None,
    special_dtypes: Optional[Dict[str, Union[str, torch.device]]] = None,
    buffers_only: bool = False,
):
```

| Helper | Meaning |
| --- | --- |
| `dtype_byte_size(dtype)` | Logical per-element size; special aliases include `"int2"` → 0.25, `"int4"` → 0.5, `"fp8"` → 1. `torch.bool` is modeled as 1/8 byte, so this helper is not a literal allocator measurement. |
| `named_module_tensors(...)` | Parameter/buffer enumeration, with nonpersistent-buffer handling. |
| `compute_module_sizes(...)` | Aggregate tensor sizes through every dotted parent path, optionally using dtype estimates, per-name special dtypes, or buffers only. Integer/bool storage keeps its original modeled size under a floating dtype override. |
| `get_all_layer_size(modules, module_sizes, no_split_module_classes)` | Identify leaf/no-split layer units and format their sizes. |
| `get_vram(model)` | Return `(formatted_total_size, layer_size_list)`, respecting the model's `_no_split_modules` list when available. |

Static sizes do not include every runtime scratch allocation, activation cache, Hessian/workspace, allocator reservation, module replica, temporary dequantization, or external-engine overhead. Logical dtype overrides do not simulate a backend's packing metadata or alignment. For capacity planning, combine static packed-state estimates with actual stage/device telemetry and measured peak memory.

Beyond the listed logical aliases and special cases, the dtype helper uses PyTorch's element size. For load-time budget sizing, see [placement budgets](#multi-gpu-inference-is-a-different-operation). [VRAM size estimates](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/vram.py)

### GPU peer access (P2P)

PyTorch already enables peer access lazily inside its own copy path (`c10/cuda/PeerToPeerAccess.cpp` -> `CUDACachingAllocator::enablePeerAccess`). `gptqmodel/utils/p2p.py` classifies directed links before covered transfers. For a native allocator, it **delegates enablement to PyTorch** rather than pre-enabling them through a raw runtime call. A working `j -> i` link does not establish that `i -> j` is safe: on some asymmetric ROCm topologies, a direct `Tensor.to()` or `copy_()` in the unsupported direction can segfault inside `hipMemcpyPeerAsync` instead of raising a Python exception.

Classification is best-effort and runs at most once per device set. Both loopers pass the union of the quant/dense/MoE device pools, and `clone_module_for_devices()` checks peers before cross-device staging. Quantized loading uses the distinct non-CPU execution devices from the resolved dispatch `Placement` and calls `enable_for_devices()` when at least two are present. Native CUDA and ROCm allocators let PyTorch enable peers lazily. On eligible non-native CUDA allocators, GPT-QModel may call `cuCtxEnablePeerAccess` through `ctypes`. Non-native ROCm links are classified as degraded. With `strict=False`, enablement failures log a summary. Peer access is directed, and `peer_matrix()` reports both directions.

`PeerStatus.can_copy(src, dst)` permits a direct copy only for an `enabled` direction. Before enabling the runtime peer-copy fast path, GPT-QModel validates actual transferred bytes; a capability bit plus successful enablement is insufficient. Default `mode="auto"` also compares direct bandwidth with ordered host staging, even without a full diagnostic probe. A failed correctness check, unavailable measurement, or speed-gate failure marks the pair `degraded`. `mode="on"` skips the relative-speed veto but not correctness validation; with full probing the absolute bandwidth floor still applies. `can_transfer_directly()` uses an explicit/latest per-pair verdict, falling back to a cached capability query only when no verdict covers the pair. Unsupported, unverified and degraded verdicts stage through host memory. Forced enablement with a negative capability bit stays `unverified` and is not directly copied or probed. Enabling peer access cannot be undone, but these helpers can avoid using an unsafe link.

`safe_move_to()` and `copy_tensor_to()` relay unsafe accelerator-to-accelerator transfers through a pinned CPU buffer, falling back to pageable CPU memory if pinning fails. The staged host-to-device leg is synchronous even if `non_blocking=True` was requested, so the temporary buffer cannot be released too soon. `safe_module_to()` instead bounces the whole module through CPU if any parameter/buffer needs an unsafe direction; it retains the module's normal `.to()`/`_apply` behavior. Healthy directions still use direct copies.

With gradient tracking enabled, `safe_move_to()` preserves autograd through host staging for tensors with `requires_grad=True`. Backward returns the gradient to the original device and dtype, using host memory if the reverse direction also requires staging. [Transfer implementation](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/p2p.py)

Covered call sites include quantization module placement/cloning, HookedLinear input movement, `CheckpointSource` materialization, and GPTQ Hessian adoption/reduction and final quantized-weight movement, plus QQQ/VPTQ reductions.

`peer_copy_batch()` uses the CUDA/HIP runtime API through `ctypes`, with the GIL released, for validated contiguous tensor batches **only when the allocator permits raw copies**. Module moves/cloning and nested activation/Hessian transfers use this path where eligible; noncontiguous, mixed-device, meta/offloaded or otherwise ineligible data retain their fallback. Native allocators withhold raw copies and use validated PyTorch `Tensor.copy_` for direct transfers; non-native ROCm stages through host memory. The small-leaf nested ROCm fast path remains disabled by default, independently of the larger covered module moves.

### Allocator-managed peer access

On both CUDA and ROCm, manually calling runtime peer enablement can leave current/future native expandable-segment (VMM) mappings inaccessible. The active allocator backend is read from `torch.cuda.get_allocator_backend()`; a stale configuration string does not authorize raw copies. Native allocators, even if expandable segments are currently disabled, leave peer enablement and direct copying to PyTorch. GPT-QModel's correctness probe checks the **same** `Tensor.copy_` path its movers use. This retains the direct peer link when validation succeeds rather than degrading it just because a raw runtime copy is unsafe.

For a non-native ROCm backend such as `cudaMallocAsync`, even a same-device copy failed to preserve bytes on the tested configuration. Every directed pair is classified `degraded` with allocator-specific warning and covered moves use pinned-host staging; `mode="on"` cannot override the guard. An unreadable ROCm allocator backend also fails closed. Unknown CUDA backends delegate to PyTorch and withhold raw copies. See the [multi-GPU source flow](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/multi_gpu_quantization.md#allocator-managed-peer-enablement); this is distinct from a genuinely asymmetric peer topology.

`use_torch_replicate=False` is now the default. Free-threaded/GIL-disabled runs always skip `torch.nn.parallel.replicate`, whose internal `broadcast_coalesced` is not thread-safe; enabling the option cannot override that guard. Asymmetric topologies also skip it in favor of deepcopy plus direction-aware movement. After a replication failure, that fast path is disabled for the rest of the process rather than retried on each layer. Logs summarize the topology and warn once per staged direction.

**Inference limitation:** this does not replace GPT-QModel's `AlignDevicesHook`/`send_to_device`, which can still use plain `Tensor.to()` for sharded inference activations. Quantization completing successfully does not establish that `generate()` across the same asymmetric ROCm devices is safe. Use a single-device inference placement on such a topology; `NCCL_P2P_DISABLE=1` does not disable ordinary Torch peer copies.

Configure P2P with `BaseQuantizeConfig.p2p` for quantization or `GPTQModel.load(..., p2p=...)` for inference. Both accept `P2PConfig` or a dictionary with the same fields. The old `GPTQMODEL_P2P`, `GPTQMODEL_P2P_PROBE`, `GPTQMODEL_P2P_MIN_GBPS`, `GPTQMODEL_P2P_MIN_RATIO` and `GPTQMODEL_P2P_PROBE_MIB` environment policy switches are no longer read.

`BaseQuantizeConfig.to_dict()` saves the policy under `meta.p2p`; `from_quant_config()` and `from_pretrained()` restore it as a normalized `P2PConfig`. A saved `mode="off"` therefore survives reload. An explicit top-level `p2p` takes precedence over metadata, including `{}` (default policy) and `None`; missing/null legacy metadata keeps the default `None`. This config round trip is separate from the inference-time `GPTQModel.load(..., p2p=...)` override.

| `P2PConfig` field | Default | Meaning |
| --- | --- | --- |
| `mode` | `"auto"` | `"auto"` enables reported, validated, sufficiently fast links; `"on"` additionally attempts enablement despite a negative capability bit, without making denied directions safe; `"off"` skips GPT-QModel pre-enablement, not PyTorch's own lazy setup. |
| `probe` | `False` | Opts into full directed bandwidth diagnostics; default auto correctness/speed validation still runs. |
| `min_gbps` | `5.0` | Absolute bandwidth floor in GB/s. |
| `min_ratio` | `1.0` | Required direct/ordered-host-staged bandwidth ratio for auto selection. |
| `probe_mib` | `64` | Preferred diagnostic payload size in MiB; steps down under memory pressure. |
| `use_torch_replicate` | `False` | Permits the optional Torch replication path only with the GIL enabled and otherwise eligible topology/build. |
| `use_rocm_nested_peer_copy` | `False` | Opts into the small nested ROCm runtime-copy path where otherwise eligible; it never bypasses allocator safety checks. |

```python
from gptqmodel import GPTQModel, P2PConfig, QuantizeConfig

policy = P2PConfig(mode="auto", probe=True)
quant_config = QuantizeConfig(bits=4, group_size=128, p2p=policy)
# For an already-quantized model:
model = GPTQModel.load("PATH_TO_QUANTIZED_MODEL", p2p=policy)
```

The policy is process-wide. `configure_p2p()` replaces it and clears cached verdicts when the resolved policy changes. Pass `None` to restore the defaults. Enablement and probe results are cached by policy and device tuple. A covered subset can reuse a cached superset. `clear_p2p_cache()` also clears capability and bandwidth caches, the latest status, and staged-direction warning state. Helpers include `peer_matrix()`, `enable_peer_access()`, `enable_for_devices()`, `can_transfer_directly()`, `safe_move_to()`, `safe_module_to()`, and `copy_tensor_to()`. In `scripts/benchmark_multi_gpu_p2p.py`, use the `host` column as the non-peer reference. PyTorch can already have enabled peers during warm-up for the `pre_enable` measurement.

P2P is not NCCL P2P. The GSQ `gloo`/`nccl` distributed path (`gptqmodel/quantization/gsq_distributed.py`) is a separate mechanism, validated independently by `tests/test_gsq_distributed.py`.

## Pitfalls and operational checks

| Symptom / mistake | Check |
| --- | --- |
| Several GPUs are visible but work stays serial | Verify the relevant dense versus MoE strategy, effective device pool, method restriction, model support, GIL state, and stage's serial-forward rules. |
| Invalid pool device despite the physical GPU existing | Use process-logical ordinals after `CUDA_VISIBLE_DEVICES`; ensure explicit pools are subsets after filtering. |
| ROCm exit 139 in `hipMemcpyPeerAsync`, or a host-staging warning | Inspect both P2P directions and the active allocator backend. Native allocators delegate peer enablement to PyTorch. Non-native ROCm allocators stage covered transfers through host memory. Sharded inference hooks can still use ordinary Torch copies for activations. See [P2P safety and inference limits](#gpu-peer-access-p2p). |
| OOM after enabling forward parallelism | Module replicas and their state can increase memory; try `auto_forward_data_parallel=False` independently of pool strategy. |
| Wide-layer Hessian OOM despite free VRAM, or `cuMemSetAccess` OOM | Account for the Hessian, factor, workspace, and partials; try `PYTORCH_ALLOC_CONF=backend:cudaMallocAsync` before startup. See [allocator caveats](#cuda-allocator-defaults-and-wide-layer-ooms). |
| Calibration cache still occupies CPU RAM | Choose placement with `calibration_data_device` or set `CalibrationConfig.spill_path` for the hidden states. Account separately for masks and keyword arguments. |
| More GPU memory available but host memory rises | Pinned activation queues, serialization staging and retained calibration tensors still consume RAM. |
| Temporary offload directory disappeared | Keep shared config/handle lifetime valid; use an explicit durable scratch path when required and do not manually clean live backing files. |
| Offload is unexpectedly slow | Check the actual destination filesystem/free space, not only the temporary-directory write-speed estimate. |
| Meta tensor cannot be moved normally | Distinguish lazy original-checkpoint placeholders from offload-backed tensors; use the corresponding materialization/restore path. |
| `free()`/`empty_cache()` did not reduce live memory | Accounting and allocator cleanup do not remove Python references or safely cancel in-flight operations. |
| Inference spans incompatible GPUs | The kernel selector rejects mixed families/capabilities; quantization device-pool availability is not a cross-architecture inference guarantee. |

Do not clean module working directories until finalizers, offload hooks, queued copies, and saving have finished. Do not treat a successful disk write as proof that the full quantized model has been exported. Use the normal `model.save()` lifecycle for the final checkpoint and keep source checkpoints/offload work areas separate.

## Source files

- [`gptqmodel/looper/input_cache.py`](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/looper/input_cache.py) — temporary calibration spill and integrity-checked disk-backed replay sequences.
- [`gptqmodel/_alloc_conf.py`](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/_alloc_conf.py)
- [`gptqmodel/quantization/gptq.py`](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/quantization/gptq.py)
- [`gptqmodel/quantization/config.py`](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/quantization/config.py)
- [`gptqmodel/models/loader.py`](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/models/loader.py)
- [`gptqmodel/models/auto.py`](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/models/auto.py)
- [`gptqmodel/utils/importer.py`](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/importer.py)
- [`gptqmodel/utils/structure.py`](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/structure.py)
- [`gptqmodel/looper/module_looper.py`](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/looper/module_looper.py)
- [`gptqmodel/looper/stage_subset.py`](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/looper/stage_subset.py)
- [`gptqmodel/looper/stage_inputs_capture.py`](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/looper/stage_inputs_capture.py)
- [`gptqmodel/utils/threadx.py`](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/threadx.py)
- [`gptqmodel/utils/threads.py`](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/threads.py)
- [`gptqmodel/__init__.py`](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/__init__.py)
- [`gptqmodel/utils/offload.py`](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/offload.py)
- [`gptqmodel/utils/disk.py`](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/disk.py)
- [`gptqmodel/utils/device.py`](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/device.py)
- [`gptqmodel/utils/device_telemetry.py`](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/device_telemetry.py)
- [`gptqmodel/utils/cuda_activation_buffer.py`](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/cuda_activation_buffer.py)
- [`gptqmodel/utils/memory.py`](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/memory.py)
- [`gptqmodel/utils/vram.py`](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/vram.py)
- [`gptqmodel/utils/p2p.py`](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/p2p.py)
- [`gptqmodel/utils/safe.py`](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/gptqmodel/utils/safe.py) — overlapping BLAS/OpenMP thread-limit scopes.
- [`docs/multi_gpu_quantization.md`](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/docs/multi_gpu_quantization.md)
- [`scripts/benchmark_multi_gpu_p2p.py`](https://github.com/ModelCloud/GPTQModel/blob/b8d923dc48d22e591afe541367a64cc3523152cb/scripts/benchmark_multi_gpu_p2p.py)

## See also

- [QuantizeConfig Reference](QuantizeConfig-Reference)
- [Quantization Lifecycle](Quantization-Lifecycle)
- [Looper Processors](Looper-Processors)
- [Multimodal and MoE Models](Multimodal-and-MoE-Models)
- [Model Definitions and Module Tree](Model-Definitions-and-Module-Tree)
- [Loading and Inference](Loading-and-Inference)
- [Inference Backends](Inference-Backends)
- [Kernel Backends Reference](Kernel-Backends-Reference)
- [Troubleshooting and FAQ](Troubleshooting-and-FAQ)
