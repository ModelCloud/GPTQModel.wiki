# Serving (OpenAI Server, vLLM, SGLang)

<!-- navigation:start -->
[Documentation home](Home) · [Quickstart](Installation-and-Quickstart) · [Lifecycle](Quantization-Lifecycle)

<details>
<summary>On this page</summary>

- [Overview](#overview)
- [Workflow at a glance](#workflow-at-a-glance)
- [Installation and version boundaries](#installation-and-version-boundaries)
- [Built-in OpenAI-like HTTP server](#built-in-openai-like-http-server)
- [External-runtime checkpoint compatibility](#external-runtime-checkpoint-compatibility)
- [vLLM integration](#vllm-integration)
- [SGLang integration](#sglang-integration)
- [Tokenizer, OpenAI, and environment compatibility notes](#tokenizer-openai-and-environment-compatibility-notes)
- [Implementation map](#implementation-map)
- [Pitfalls and operational checklist](#pitfalls-and-operational-checklist)
- [Source files](#source-files)
- [See also](#see-also)

</details>
<!-- navigation:end -->

## Overview

GPT-QModel has three distinct serving/inference integration paths:

| Path | What GPT-QModel provides | What it does not provide |
|---|---|---|
| `model.serve()` | A small FastAPI/Uvicorn HTTP shim around an already-loaded model's `generate()`. | A complete OpenAI Chat Completions implementation, authentication, streaming, or an engine scheduler. |
| `BACKEND.VLLM` | Checkpoint loading into a vLLM `LLM`, HF-style sampling conversion, prompt/token handling, and a token-tensor result adapter. | Starting vLLM's HTTP server or full compatibility with every HF generation kwarg. |
| `BACKEND.SGLANG` | Checkpoint loading into SGLang `Engine` or legacy `Runtime`, runtime-option normalization, prompt/token handling, and text extraction. | Starting SGLang's HTTP server or making legacy Runtime support every Engine feature. |

The external backends are in-process runtime integrations. Their engines' own HTTP servers are separate entry points. A checkpoint that loads with a native GPT-QModel kernel is not automatically supported by either external engine.

This page follows source revision [`c1976918`](https://github.com/ModelCloud/GPTQModel/tree/c1976918cfe3703fbcf6d1ce2440a82b26394375). [Loading and Inference](Loading-and-Inference) covers the common load API; [Inference Backends](Inference-Backends) covers backend selection.

<!-- workflow:start -->
## Workflow at a glance

![Three separate serving paths. Choose the local HTTP shim or an in-process engine adapter.](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/serving.svg)

**Reading the diagram:** Lanes are alternatives. The HTTP shim is not an engine frontend; legacy SGLang Runtime accepts text only.

<details>
<summary>Text version of the workflow</summary>

- **Built-in HTTP shim:** Receive chat request → Render and tokenize → Native generation → Return text choices.
- **vLLM adapter:** Normalize prompts → Build SamplingParams → Call LLM.generate → Return CPU token rows.
- **SGLang Engine adapter:** Validate inputs → Normalize sampling → Call Engine.generate → Extract generated text.

</details>

[Open full-size SVG](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/serving.svg)
<!-- workflow:end -->

## Installation and version boundaries

The optional dependencies are declared in `pyproject.toml`. Engine extras have their own Torch/Transformers constraints; the project explicitly recommends a dedicated environment for them.

| Component | Declared extra/dependencies at this revision | Missing-package behavior |
|---|---|---|
| Built-in HTTP server | `openai`: `uvicorn>=0.54.0`, `fastapi>=0.161.1`, `pydantic>=2.14.1` | Import raises with `pip install gptqmodel[openai] --no-build-isolation`. |
| vLLM | `vllm>=0.31.0` for Python `<3.11`; `vllm>=0.32.0` for Python `>=3.11,<3.15` | Adapter raises `ValueError` with installation/import diagnostics. Its missing-install hint is `pip install -U vllm`. |
| SGLang | `sglang[srt]>=0.5.21` for Python `<3.11`; `sglang[srt]>=0.5.22` for Python `>=3.11` | Adapter raises `ValueError` with diagnostics. Its missing-install hint is `pip install -U 'sglang[srt]'`. |
| GPT-QModel Python | `>=3.10` | Each engine can further restrict supported interpreters/platforms. |
| Tokenizer normalization | Core `tokenicer>=0.0.14` | Checkpoint tokenizer construction routes through Tokenicer. |

```shell
# Choose the extra for the intended environment.
pip install 'gptqmodel[openai]' --no-build-isolation
# In dedicated engine environments, as appropriate:
pip install 'gptqmodel[vllm]' --no-build-isolation
pip install 'gptqmodel[sglang]' --no-build-isolation
```

Neither adapter imposes a single global CUDA/ROCm version or hardware architecture floor. The installed engine build, its quantization implementation, and the checkpoint/model architecture determine support. Match the engine's PyTorch/CUDA or ROCm build; importing an installed but incompatible engine is not equivalent to the package being absent. MLX is a different backend, not a replacement implementation of vLLM/SGLang: see [MLX Apple Silicon](MLX-Apple-Silicon).

## Built-in OpenAI-like HTTP server

### Startup API and defaults

`BaseQModel` exposes:

```python
def serve(self,
           host: str = "0.0.0.0",
           port: int = 80,
           async_mode: bool = False):

def serve_shutdown(self):

def serve_wait_until_ready(self, timeout: int = 30, check_interval: float = 0.1):
```

The underlying `OpenAiServer` has a different asynchronous default:

```python
def start(self, host: str = "0.0.0.0", port: int = 80, async_mode: bool = True):

def shutdown(self):

def wait_until_ready(self, timeout: int = 30, check_interval: float = 0.1):
```

| Option | `model.serve()` default | Meaning |
|---|---|---|
| `host` | `"0.0.0.0"` | Uvicorn bind address. This exposes all interfaces unless changed. |
| `port` | `80` | Listening port; choose a non-privileged port such as 8000 when appropriate. |
| `async_mode` | `False` | False runs Uvicorn synchronously and blocks; true starts a **non-daemon** thread. |
| Readiness `timeout` | `30` seconds | Deadline waiting for `uvicorn_server.started`. |
| Readiness `check_interval` | `0.1` seconds | Poll interval for that flag. |

These are Python method arguments. `openai_server.py` does not define a standalone CLI flag parser, API-key flag, worker-count option, or TLS configuration API. Uvicorn is constructed with `log_level="info"`.

### Example: local HTTP serving

```python
from gptqmodel import GPTQModel

model = GPTQModel.load(
    "ModelCloud/Llama-3.2-1B-Instruct-gptqmodel-4bit-vortex-v1",
    device="cuda:0",
)
model.serve(host="127.0.0.1", port=8000, async_mode=True)
model.serve_wait_until_ready(timeout=30)

# Keep the owning process alive while serving.
# Call model.serve_shutdown() when the service should exit.
```

```shell
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "local-model",
    "messages": [{"role": "user", "content": "What is quantization?"}],
    "max_tokens": 64,
    "temperature": 0.0,
    "n": 1
  }'
```

The request's `model` is required by the schema but does not select a model. The server owns one loaded model, and the response uses `model.config.name_or_path` captured at server construction.

### Endpoints

| Method/path | Behavior |
|---|---|
| `POST /v1/chat/completions` | Render messages with the tokenizer's chat template, generate, decode only continuation tokens, and return text choices. |
| `GET /` | Returns `{"message": "GPT-QModel OpenAI Compatible Server is running."}`. It is not a generation/warmup check. |
| `GET /shutdown` | Calls `shutdown()` and returns `{"message": "Server is shutting down..."}`. No authentication is implemented. |

The module does not register `/v1/models`, `/v1/completions`, embeddings, Responses API, or streaming/SSE routes. FastAPI's framework-provided documentation routes are not additional inference APIs.

### Request schema

The nested Pydantic model in `setup_routes()` is:

```python
class OpenAiRequest(BaseModel):
    model: str
    messages: list = []
    max_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 1.0
    n: int = 1
    stop: list = None
```

| Field | Default | Use |
|---|---|---|
| `model` | Required | Schema field only; not used for routing. |
| `messages` | `[]` | Passed directly to `apply_chat_template`; no strongly typed OpenAI message/content schema is defined here. |
| `max_tokens` | `256` | Converted to native `max_length = prompt_length + max_tokens`. |
| `temperature` | `0.0` | Passed to generation; nonzero selects `do_sample=True`, zero selects false. |
| `top_p` | `1.0` | Passed to generation. |
| `n` | `1` | Passed as `num_return_sequences`. Native generation restrictions still apply. |
| `stop` | `None` | Passed as `stop_strings`; not converted to token IDs by the HTTP shim. |

There are no explicit field-range validators in this request model. Backend validation failures inside the route are caught and returned as HTTP 500 with `detail=str(exception)`. Request-schema validation happens through FastAPI/Pydantic before that route logic.

### Response schema and compatibility

```python
class OpenAiResponseChoice(BaseModel):
    text: str
    index: int = 0

class OpenAiResponse(BaseModel):
    id: str = ""
    object: str = "text_completion"
    created: int
    model: str
    choices: list[OpenAiResponseChoice]
```

The implementation supplies a UUID string ID and Unix timestamp. Despite the endpoint name, choices contain `text`, **not** `message: {role, content}`. The object is `"text_completion"`, not `"chat.completion"`. It does not return `usage`, `finish_reason`, tool calls, logprobs, or streaming chunks. Clients that require the full OpenAI chat response schema need an adaptation layer or an external engine's appropriate server; merely changing the base URL of every OpenAI SDK client is not sufficient.

### Tokenizer and generation pipeline

The route calls:

```python
model_inputs = self.tokenizer.apply_chat_template(
    request.messages,
    add_generation_prompt=True,
    return_tensors='pt',
)
```

It supports a tensor or a mapping-like tokenizer result exposing `.to(...)` and `input_ids`, moves the result to `self.model.device`, and determines the prompt length from token IDs. It then invokes the wrapper with:

| Generation argument | Value |
|---|---|
| `max_length` | `prompt_length + request.max_tokens` |
| `temperature`, `top_p` | Request values |
| `num_return_sequences` | `request.n` |
| `eos_token_id` | Tokenizer EOS ID |
| `stop_strings` | `request.stop` |
| `do_sample` | `request.temperature != 0.0` |

The output must support `outputs[:, prompt_length:]`; decoding uses `batch_decode(..., skip_special_tokens=True)`. This is a native token-tensor contract, not an engine-agnostic contract.

Important consequences:

- The built-in shim is **not directly compatible with the external adapters**: its normal call supplies `max_length`, rejected by vLLM's HF-parameter conversion and by SGLang, and SGLang returns text rather than an output token tensor. Use their own serving interfaces instead of assuming `GPTQModel.load(..., backend=...).serve()` works.
- `temperature=0` with `n>1` can violate native greedy-generation constraints; the HTTP schema does not resolve that combination for the caller.
- A valid model-specific chat template is required. Arbitrary multimodal message parts or tool schemas are not normalized by this route.
- The shim does not explicitly pass a `tokenizer=` kwarg into native generation for `stop_strings`. Compatibility with a Transformers stop-string implementation must be checked for the installed version rather than assumed.

### Readiness, shutdown, and deployment limitations

`wait_until_ready()` polls the Uvicorn `started` flag, sleeping for the configured interval, and raises `TimeoutError` after the deadline. Call it after starting the server. This indicates that Uvicorn started, not that a GPU warmup or test completion succeeded.

`shutdown()` sets `uvicorn_server.should_exit = True`; it does not synchronously join the thread or prove that the socket has closed. Asynchronous startup creates a non-daemon thread, so an owning process can remain alive until shutdown completes. The wrapper's readiness/shutdown methods do nothing when no server is assigned.

The async route calls synchronous generation directly. This code provides no explicit batching scheduler, admission control, request serialization lock, authentication, authorization, rate limiting, or CORS policy. Bind to a trusted/local interface or place it behind a properly configured service boundary. In particular, do not expose its unauthenticated `/shutdown` route publicly.

## External-runtime checkpoint compatibility

`ModelLoader.from_quantized()` resolves the checkpoint locally, loads quantization metadata and tokenizer, then validates the resolved `FORMAT` before engine initialization:

| Requested backend | Accepted `FORMAT` members | Literal format strings |
|---|---|---|
| `BACKEND.VLLM` | `GPTQ`, `GEMM` | `gptq`, `gemm` |
| `BACKEND.SGLANG` | `GPTQ`, `GPTQ_V2`, `GEMM`, `MARLIN` | `gptq`, `gptq_v2`, `gemm`, `marlin` |

These are GPT-QModel integration gates, not the external engines' full upstream format matrices. For example, `FORMAT.GPTQ_P`, GGUF, EXL3, VPTQ, BitBLAS-native layouts, and other formats are not implicitly accepted by this gate. Passing a different backend does not repack an unsupported artifact before the gate.

After that check, the engine must still support the architecture, metadata, bit width, group size, symmetry, activation ordering, device, and any dynamic overrides. Fused projections can require compatible settings across all members of a fused unit; independent per-module overrides are not automatically executable by an engine that fuses them. See [Checkpoint Formats and Compatibility](Checkpoint-Formats-and-Compatibility) and [QuantizeConfig Reference](QuantizeConfig-Reference).

## vLLM integration

### Loading

The adapter entry point is:

```python
def load_model_by_vllm(
    model,
    **kwargs,
):
```

It calls `LLM(model=model, **kwargs)`. The main quantized loader supplies the resolved local checkpoint path, model trust, and runtime kwargs. It then obtains config/device across the engine layouts supported by `get_vllm_model_config()` and `get_vllm_device()`, stores them on the runtime, and wraps it with `_runtime_generate = vllm_generate`.

```python
from gptqmodel import BACKEND, GPTQModel

model = GPTQModel.load(
    "/path/to/gptq-checkpoint",
    backend=BACKEND.VLLM,
    tensor_parallel_size=1,
    gpu_memory_utilization=0.8,
)
output_ids = model.generate(
    "The capital city of France is",
    max_new_tokens=32,
    do_sample=False,
)
print(model.tokenizer.decode(output_ids[0], skip_special_tokens=True))
```

The numeric values here are explicit example choices, not GPT-QModel defaults. The wrapper does not start an HTTP server. When deploying through vLLM's own server, give that engine a compatible saved checkpoint and use its installed version's server configuration; the Python conversion helper is not an OpenAI request parser.

#### Loader arguments are not all engine arguments

`ModelLoader.from_quantized()` consumes `dtype`, `device`, `device_map`, and several Hub/configuration options before constructing vLLM. In particular, its resolved `dtype` and native placement map are **not passed to `LLM`** in this branch. Passing `dtype=torch.bfloat16` to `GPTQModel.load(..., backend=BACKEND.VLLM)` therefore does not pin vLLM's own dtype. Engine initialization settings that remain in the forwarded kwargs, such as `tensor_parallel_size`, do reach `LLM`. If direct control over a consumed option is required, use vLLM's own API/server (or the lower-level `load_model_by_vllm` helper) and verify the engine's effective configuration. SGLang differs: its loader explicitly restores the resolved dtype and translates device information.

### Optional import and version compatibility

`vllm.py` records `VLLM_VERSION`, `VLLM_AVAILABLE`, and `VLLM_IMPORT_ERROR`. It detects the distribution through `importlib.metadata.version()` and separately imports `LLM` and `SamplingParams`. `TokensPrompt` is imported first from `vllm`, then `vllm.inputs`, with a legacy token-ID call fallback if neither export exists.

`_require_vllm()` distinguishes unavailable/import-failing engines in its diagnostics. A package installed with incompatible Python dependencies or PyTorch/CUDA binaries must be fixed as an environment problem; re-installing only GPT-QModel does not necessarily repair it.

### HF generation-parameter conversion

```python
def convert_hf_params_to_vllm(hf_params: Dict[str, Any]):
```

| HF/wrapper field | vLLM `SamplingParams` field | Notes |
|---|---|---|
| `num_return_sequences` | `n` | More than one with `do_sample=False` is rejected. |
| `max_new_tokens`, `max_tokens` | `max_tokens` | Avoid specifying both; the conversion map processes `max_tokens` later. |
| `min_new_tokens`, `min_tokens` | `min_tokens` | Same alias precedence caveat. |
| `repetition_penalty` | Same | Passed when not `None`. |
| `temperature`, `top_k`, `top_p`, `min_p` | Same | `do_sample=False` overrides temperature to zero. |
| `frequency_penalty`, `presence_penalty` | Same | Engine validates accepted values. |
| `ignore_eos`, `stop`, `stop_token_ids`, `seed` | Same | Supported conversion fields. |
| `eos_token_id` | Added to `stop_token_ids` | Integer or integer sequence/tensor; merged and deduplicated. Booleans are not valid token IDs. |
| `do_sample` | Temperature policy | False selects greedy temperature `0.0`. |
| `max_length`, `min_length` | Unsupported by HF conversion | Non-`None` values raise; use new-token lengths instead. |
| `num_beams` other than `None`/`1` | Unsupported | Raises; direct engine beam-search APIs are outside this adapter. |

If an installed `SamplingParams` constructor rejects converted fields, the helper reports the version and requested field names. It is not a full Transformers generation-config translator.

`vllm_generate()` accepts an explicit `sampling_params`:

| Value | Handling |
|---|---|
| Omitted/`None` | Collect supported HF kwargs and default `do_sample=False` before conversion. |
| `SamplingParams` object | Used directly. |
| Mapping | Construct `SamplingParams(**mapping)` directly; use native vLLM field names, not HF aliases. |
| Other type | Raises `TypeError`. |

With explicit `sampling_params`, HF sampling kwargs are not merged into that object by `_build_sampling_params()`. Set the intended policy in one place. Unknown generation kwargs are not generally validated as HF arguments: only known sampling fields and the explicit runtime forwarding list are consumed, so a misspelled field can be ignored.

The HF checks in the table, including `max_length`/beam-search rejection and the greedy multi-sequence guard, run only when `sampling_params` is omitted/`None`. Supplying an explicit object or mapping bypasses those HF checks; separate top-level HF sampling fields are ignored rather than applied. Native `SamplingParams` validation still belongs to the installed vLLM version.

### Prompts, masks, and returned tokens

The engine adapter has signature `vllm_generate(model, **kwargs)` and runs under `torch.inference_mode()`.

| Input/control | Behavior |
|---|---|
| `prompts="text"` / list or tuple of strings | Text is given to the engine's tokenizer. |
| `input_ids` or numeric `prompts` | Nonempty 1-D integer sequence or batch of integer sequences; tensors are detached and moved to CPU lists. |
| Both `prompts` and `input_ids` | Error. |
| `input_ids` containing strings | Error. |
| `attention_mask` with token prompts | Must match rows and token lengths; false entries are removed. Removing every token from a row is an error. |
| `attention_mask` with raw text prompts | Ignored by the vLLM input normalizer; tokenize first and pass `input_ids` when masking is required. |
| `use_tqdm`, `lora_request`, `priority`, `tokenization_kwargs`, `mm_processor_kwargs` | Forwarded to `LLM.generate()`. Actual support depends on the installed engine. |

`BaseQModel.generate(inputs=...)` translates strings to `prompts`, tensors to `input_ids`, and merges mappings before calling this adapter. Higher-rank tensor masks are normalized by the wrapper first. The wrapper also supplies its attached tokenizer's pad ID when no non-`None` `pad_token_id` was given; the adapter's fallback below applies only when that value is still `None`.

Results are flattened in request/output order. Each row is `result.prompt_token_ids + output.token_ids`. Rows are right-padded to equal length using the explicit `pad_token_id`, then the engine tokenizer's pad ID, then EOS ID, then `0`. The returned tensor is CPU `torch.long`; no results gives shape `(0, 0)`. Attention-masked prompt padding is removed before engine generation, so returned prompt lengths need not equal the original padded tensor width.

This contract supports decoding IDs, but does not return vLLM's complete `RequestOutput` metadata or promise native HF return-dict semantics.

## SGLang integration

### Loading and Engine versus Runtime

```python
def load_model_by_sglang(
    model,
    trust_remote_code,
    config=None,
    **kwargs,
):
```

The main loader supplies its already-loaded HF config, avoiding an unnecessary second remote/config lookup. A direct caller omitting `config` gets `AutoConfig.from_pretrained(model, trust_remote_code=...)`.

| API availability | Initialization/behavior |
|---|---|
| `sglang.Engine` export exists | Calls `Engine(model_path=model, **normalized_kwargs)` and marks `_gptqmodel_uses_sglang_engine=True`. |
| No `Engine` export | Calls legacy `Runtime(...)`, marks false, and registers it through `set_default_backend()` when available. |
| Engine constructor fails | Raises a contextual `RuntimeError`; does **not** silently retry legacy Runtime. |

The helper returns `(runtime, hf_config)`. The wrapper attaches `sglang_generate`, not native Transformers `generate()`.

```python
from gptqmodel import BACKEND, GPTQModel

model = GPTQModel.load(
    "/path/to/gptq-checkpoint",
    backend=BACKEND.SGLANG,
    device="cuda:0",
    dtype="bfloat16",
    tensor_parallel_size=1,
    gpu_memory_utilization=0.8,
)
text = model.generate(
    "The capital city of France is",
    max_new_tokens=32,
    do_sample=False,
)
print(text)  # SGLang adapter returns text, not a token tensor.
```

### Runtime kwargs and aliases

`_build_sglang_runtime_kwargs()` combines loader device information and the resolved dtype, removes `config`, and ensures dtype is passed once. `_normalize_sglang_engine_kwargs()` then applies:

| Accepted alias | SGLang field | Rule |
|---|---|---|
| `tensor_parallel_size` | `tp_size` | Supplying both raises. |
| `gpu_memory_utilization` | `mem_fraction_static` | Supplying both raises. |
| `max_model_len` | `context_length` | Supplying both raises. |
| `seed` | `random_seed` | Supplying both raises. |
| `enforce_eager` | `disable_cuda_graph` | Boolean conversion; supplying both raises. |
| Torch `dtype` | String without `torch.` | Engine expects dtype names. |
| Indexed `device`, such as `cuda:1` | Device family plus `base_gpu_id=1` | Uses `setdefault` for the ordinal; an explicit base ID is retained. |
| `device="rocm"` | `device="cuda"` | PyTorch/SGLang ROCm device spelling. |
| `base_gpu_id`, `context_length`, `random_seed`, `tp_size` | Same | Coerced to integers when not `None`. |
| `mem_fraction_static` | Same | Coerced to float when not `None`. |
| `trust_remote_code` | Same | Set from loader trust unless already present. |

These normalization rules do not invent runtime defaults for every SGLang setting. Unspecified settings remain the installed engine's defaults. The loader's device selection is not a replacement for configuring tensor parallelism or available GPUs correctly.

### Sampling conversion

`_build_sglang_sampling_params(value, kwargs)` accepts a mapping or `None`, copies the mapping, normalizes aliases, then overlays recognized top-level values.

| Input | SGLang Engine sampling field / handling |
|---|---|
| `max_tokens` / `max_new_tokens` | `max_new_tokens` |
| `min_tokens` / `min_new_tokens` | `min_new_tokens` |
| `num_return_sequences` | `n` |
| `temperature`, `top_k`, `top_p`, `min_p` | Same |
| `repetition_penalty`, `frequency_penalty`, `presence_penalty` | Same |
| `ignore_eos`, `stop`, `regex`, `json_schema`, `sampling_seed` | Same |
| `stop_token_ids` | Integer(s), normalized/deduplicated; mapping and top-level IDs are merged. |
| Top-level `eos_token_id` | Added to stop token IDs. |
| Top-level `do_sample=False` | Forces `temperature=0.0`, even over a supplied temperature. |
| `max_length`, `min_length` | Rejected in the mapping or top-level kwargs. |
| Both max-token aliases, or both min-token aliases at the same normalization stage | Rejected. |

Use `sampling_seed` for per-generation sampling; the load-time `seed` alias maps to runtime `random_seed`. SGLang's adapter does not insert vLLM's default `do_sample=False` when omitted; specify it explicitly for reproducible greedy generation. Beam-search HF options are not translated into an equivalent engine operation.

### Inputs, results, and legacy restrictions

```python
@torch.inference_mode()
def sglang_generate(
    model,
    **kwargs,
):
```

Text and token inputs are mutually exclusive. Nonempty text lists and integer token lists/tensors are normalized; invalid token types, mismatched masks, and all-masked prompts fail. Single versus batch shape is preserved by the SGLang input normalizer.

SGLang accepts `attention_mask` only with token inputs, not raw text. Mask entries must be booleans or integer `0`/`1`, and they may remove **left/right padding only**: a zero between kept tokens raises. This is stricter than the vLLM helper, which filters token positions by their truth value and can remove interior positions. A flat token sequence is a single prompt; a nested one-row token batch remains a batch. Engine output extraction preserves the result's string/list structure rather than forcing every response into a single string.

For the Engine API, the adapter calls:

```python
model.generate(
    prompt=text_prompts,
    input_ids=token_prompts,
    sampling_params=sampling_params,
    **request_kwargs,
)
```

Non-sampling kwargs are forwarded as request kwargs, except `pad_token_id`, which is discarded. Engine compatibility is determined by its installed API. `_extract_sglang_text()` extracts string `text` fields from mapping results and recursively extracts lists; unexpected types or non-string text fields fail. This adapter is a synchronous text-result adapter, not a streaming iterator decoder and not a token-tensor API.

The legacy Runtime frontend:

- Accepts **text prompts only**; `input_ids` raises.
- Rejects additional request kwargs rather than silently ignoring them.
- Converts new-token aliases back to legacy `max_tokens`/`min_tokens`.
- Checks the `sgl.gen` signature, with a finite supported-field fallback for decorated/opaque signatures. Unsupported sampling fields raise, including Engine-only fields not accepted by that frontend.
- Calls the decorated `_legacy_generate.run(prompt=...)`, then reads the returned state's `"result"` string. A text batch is evaluated one prompt/state at a time.

Legacy default-backend registration is process-global behavior; do not assume that initializing many independent legacy Runtime wrappers provides isolated frontend routing.

## Tokenizer, OpenAI, and environment compatibility notes

| Topic | Guidance |
|---|---|
| Wrapper tokenizer versus engine tokenizer | GPT-QModel constructs its tokenizer through Tokenicer, but a runtime may tokenize raw text internally. Compare exact IDs/template output if the two paths differ. Pretokenized input avoids retokenizing that prompt, but requires an Engine/API that accepts it. |
| Chat formatting | Wrapper string generation sends plain prompts. Apply a chat template explicitly or use the engine server's appropriate chat endpoint/template configuration. Do not apply a template twice. |
| Model trust | Model/tokenizer custom-code trust and adapter remote-download permissions are separate. See [Loading and Inference](Loading-and-Inference). |
| Adapters | GPT-QModel's native LoRA attachment is not automatically translated into an engine request. vLLM exposes `lora_request` forwarding; configure the engine's adapter support itself. |
| OpenAI HTTP | The built-in shim's text-choice response is not the full OpenAI chat schema. vLLM/SGLang Python adapters are not HTTP servers. |
| Environment knobs | `vllm.py` and `sglang.py` do not read their own `os.getenv`/`os.environ` switches. They use Python kwargs and inspect engine APIs/versions. Engine-owned environment variables are governed by that engine's installed version, not by `utils/env.py`. |
| Common loader environment | `GPTQMODEL_USE_MODELSCOPE` affects Hub selection, `GPTQMODEL_PRINT_MODULE_TREE` affects loader diagnostics, and other native-kernel controls are covered in [Loading and Inference](Loading-and-Inference). They are not HTTP startup flags. |

## Implementation map

1. `GPTQModel.load()` / `from_quantized()` chooses the model definition and normalizes backend/trust/adapter inputs.
2. `ModelLoader.from_quantized()` resolves the checkpoint, reads its saved quantization configuration and tokenizer, and calls `_validate_external_backend_format()`.
3. The selected runtime constructor receives its engine initialization kwargs. SGLang has an explicit alias/device/dtype normalization layer; vLLM receives the kwargs forwarded to `LLM`.
4. The wrapper stores `_runtime_generate`, and `BaseQModel._generate_with_runtime()` converts public `inputs` into adapter kwargs.
5. vLLM returns padded token IDs; SGLang returns extracted text. The built-in HTTP server has a separate native-token-output contract and is not this dispatch layer's universal frontend.

## Pitfalls and operational checklist

- Confirm the **saved format**, not just the method/backend label, before selecting an engine.
- Use a dedicated engine environment and record engine/Torch/CUDA or ROCm versions for reproducibility.
- Separate load-time engine options from per-generation sampling/request options.
- Use `max_new_tokens` with external adapters. The built-in shim uses `max_length`, so do not stack it blindly on those adapters.
- Handle return types explicitly: native/vLLM token tensors versus SGLang text.
- Keep prompt/tokenizer/chat-template behavior identical when comparing native and engine results.
- Do not interpret Uvicorn readiness as a model-quality or GPU warmup test.
- Do not expose the built-in shutdown route, exception details, or unprotected generation endpoint to an untrusted network.
- Do not assume a legacy Runtime fallback will rescue a failing Engine constructor or support Engine-only sampling/streaming features.

## Source files

| Path | Responsibilities |
|---|---|
| `gptqmodel/utils/openai_server.py` | HTTP routes, Pydantic schemas, Uvicorn start/readiness/shutdown. |
| `gptqmodel/utils/vllm.py` | Optional import/version diagnostics, vLLM construction, config/device compatibility, sampling conversion, input/mask normalization, padded token results. |
| `gptqmodel/utils/sglang.py` | Optional import diagnostics, Engine/Runtime selection, runtime aliases, sampling conversion, legacy frontend restrictions, text extraction. |
| `gptqmodel/models/base.py` | `serve*`, `generate`, `_generate_with_runtime`, tokenizer wrapper. |
| `gptqmodel/models/loader.py` | External format gates, checkpoint/tokenizer resolution, engine kwargs and wrapper creation. |
| `gptqmodel/models/auto.py` | Public loader dispatch. |
| `gptqmodel/utils/backend.py` | External backend enum values and normalization. |
| `gptqmodel/utils/hf.py`, `gptqmodel/utils/modelscope.py` | Tokenicer construction, trust, optional Hub behavior. |
| `gptqmodel/quantization/config.py` | Saved method/format metadata. |
| `pyproject.toml`, `requirements.txt` | Optional engine/server dependency and Python requirements. |

## See also

- [Loading and Inference](Loading-and-Inference)
- [Inference Backends](Inference-Backends)
- [Checkpoint Formats and Compatibility](Checkpoint-Formats-and-Compatibility)
- [Hugging Face Integration](HuggingFace-Integration)
- [Memory Offload and Multi-GPU](Memory-Offload-and-Multi-GPU)
- [QuantizeConfig Reference](QuantizeConfig-Reference)
- [MLX Apple Silicon](MLX-Apple-Silicon)
- [Evaluation](Evaluation)
- [Troubleshooting and FAQ](Troubleshooting-and-FAQ)
