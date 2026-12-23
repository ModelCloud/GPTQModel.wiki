# 📏 Evaluation

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [Overview](#overview)
- [🧭 Pick a question, then a measurement](#-pick-a-question-then-a-measurement)
- [🚀 Use it: one controlled comparison](#-use-it-one-controlled-comparison)
- [Workflow at a glance](#workflow-at-a-glance)
- [Measure quantization divergence](#measure-quantization-divergence)
- [Run a checkpoint comparison from the CLI](#run-a-checkpoint-comparison-from-the-cli)
- [Evalution: the current benchmark path](#evalution-the-current-benchmark-path)
- [Choose the appropriate measurement](#choose-the-appropriate-measurement)
- [Dependencies, devices, and reproducibility](#dependencies-devices-and-reproducibility)
- [🔬 Go deeper: metrics, data, and regression evidence](#-go-deeper-metrics-data-and-regression-evidence)
- [Perplexity and compact quality comparisons](#perplexity-and-compact-quality-comparisons)
- [Data preparation helpers: `utils/data.py`](#data-preparation-helpers-utilsdatapy)
- [Calibration normalization: `utils/calibration.py`](#calibration-normalization-utilscalibrationpy)
- [Standalone MMLU-Pro utility](#standalone-mmlu-pro-utility)
- [lm-eval compatibility and migration](#lm-eval-compatibility-and-migration)
- [How maintainers validate quantization accuracy](#how-maintainers-validate-quantization-accuracy)
- [W4A GSM8K evidence: what the artifact does and does not prove](#w4a-gsm8k-evidence-what-the-artifact-does-and-does-not-prove)
- [Pitfalls and troubleshooting](#pitfalls-and-troubleshooting)
- [Source files](#source-files)
- [See also](#see-also)

</details>
<!-- navigation:end -->

<a id="evaluation"></a>

Find out whether a smaller checkpoint is good enough for your task—not just whether it loads. **For:** model authors comparing recipes and application teams checking quality before deployment.

## Overview

Use `model.measure()` or `python -m gptqmodel.measure` to compare next-token predictions against a dense reference. GPT-QModel's model-test evaluation delegates downstream benchmarks to [Evalution](https://github.com/ModelCloud/Evalution). Repository utilities provide calibration preparation, a separate MMLU-Pro runner, compact perplexity comparisons, and model-specific regression gates.

This page documents source revision [`334a144c1`](https://github.com/ModelCloud/GPTQModel/tree/334a144c1c07907892ba92c1cc473db9193d7c13). Repository test helpers are described as **test tooling**, not as stable installed-package APIs. Historical validation artifacts retain the protocol and versions from their own run; they are not evidence that a benchmark was rerun on this revision.

## 🧭 Pick a question, then a measurement

| Your question | Start with | What a pass does **not** establish |
| --- | --- | --- |
| Did quantization break my prompts? | Dense-versus-quantized rendered prompts, input IDs, masks, template versions | A benchmark score or kernel accuracy bound |
| Did task accuracy change? | Same downstream task/protocol on dense and quantized checkpoints | Universal quality across tasks or backend/device qualification |
| How much did next-token predictions move? | [`model.measure()`](#measure-quantization-divergence) against the matching dense checkpoint | Downstream task accuracy |
| Did language modeling drift? | Same-tokenization perplexity on held-out text | Reasoning/chat quality or a score comparable across different window/token protocols |
| Is this implementation numerically faithful? | Independent reference/oracle and tensor-level kernel checks | Full-model task acceptance |
| Does save/reload preserve behavior? | Lifecycle test, packed-state checks, then saved-checkpoint evaluation | Performance at production batch/context sizes |

**Prerequisites:** a reproducible dense baseline, a saved quantized checkpoint, separate evaluation data, compatible runtime dependencies, and a fixed prompt/scoring protocol. Evalution is a separate public package. Repository test helpers require a source checkout; do not assume `tests.eval` ships as an installed public API.

## 🚀 Use it: one controlled comparison

1. Run one small downstream task on the dense source first. Keep the task version, dataset revision/split/row IDs, few-shot examples, template, tokenizer, generation settings, and metric key.
2. Reload the **saved** quantized model and repeat that protocol without changing the prompt to make a result look better. Keep calibration examples out of evaluation unless the protocol explicitly calls for overlap.
3. Compare the exact metric and inspected responses, then increase the sample budget. Use the first compact [Evalution example](#evalution-the-current-benchmark-path); the [CLI](#cli-helper) is another source-checkout route.
4. Record differences as both raw scores and deltas. A tiny smoke run is for wiring, not an accuracy claim; do not invent an acceptance threshold from it.

| Record for each result | Why it matters |
| --- | --- |
| Dense/quantized checkpoint revisions and source revision | Same model name can resolve to different files |
| Backend, device family, activation dtype, dependency versions | NVIDIA CUDA, AMD ROCm, CPU and external engines can follow different arithmetic/runtime paths |
| Exact metric key, parser, sample count, seed, protocol | `acc`, normalized log-likelihood, exact match, and perplexity are not interchangeable |
| Rendered prompts and token IDs for a few shared rows | Separates tokenizer/template issues from weight-quantization effects |

If dense and quantized both fail similarly, investigate tokenization/template or evaluator configuration first. Reusable tokenizer normalization lives in `gptqmodel_torch.tokenization`.


Public source for this guide: [tests/eval.py](https://github.com/ModelCloud/GPTQModel/blob/334a144c1c07907892ba92c1cc473db9193d7c13/tests/eval.py) · [tests/models/model_test.py](https://github.com/ModelCloud/GPTQModel/blob/334a144c1c07907892ba92c1cc473db9193d7c13/tests/models/model_test.py) · [scripts/eval_model.py](https://github.com/ModelCloud/GPTQModel/blob/334a144c1c07907892ba92c1cc473db9193d7c13/scripts/eval_model.py) · [gptqmodel/utils/calibration.py](https://github.com/ModelCloud/GPTQModel/blob/334a144c1c07907892ba92c1cc473db9193d7c13/gptqmodel/utils/calibration.py). Examples and declarations target [revision `334a144c1`](https://github.com/ModelCloud/GPTQModel/tree/334a144c1c07907892ba92c1cc473db9193d7c13); historical validation artifacts retain their original run scope.

<!-- workflow:start -->
## Workflow at a glance

![Task scores versus perplexity. These answer different quality questions and need matched protocols.](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/evaluation.svg)

**Reading the diagram:** Independent measurements. CLI JSON contains aggregated metrics, not RunResult; disjoint windows omit cross-window transitions.

<details>
<summary>Text version of the workflow</summary>

- **Evalution task scoring:** Fix the protocol → Build the session → Score each task → Close and report.
- **Compact perplexity:** Tokenize held-out text → Slice disjoint windows → Sum next-token loss → Compute perplexity.

</details>

[Open full-size SVG](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/evaluation.svg)
<!-- workflow:end -->

## Measure quantization divergence

Use `model.measure(MeasureConfig(...))` to compare a loaded quantized model with its dense reference on the same token windows. The reference must use the same vocabulary and token IDs. Pass a loaded causal language model in evaluation mode or a checkpoint string, which GPT-QModel loads in BF16 through `AutoModelForCausalLM`. Use a preloaded reference if you need to choose its dtype or loader options.

```python
from gptqmodel import GPTQModel
from gptqmodel.measure import MeasureConfig

model = GPTQModel.load("/models/quantized-checkpoint")
report = model.measure(MeasureConfig(
    reference="/models/dense-checkpoint",
    dataset=["Replace this with representative held-out text."],
))
print(report.markdown())
```

Both `dataset` and `reference` are required. Pass a Hugging Face `datasets.Dataset` split directly, or supply rows as strings, token-ID lists or tuples, token tensors, or mappings. Each mapping needs `input_ids` (a tensor, list, or tuple of token IDs) or `text` (a string). If both keys are present, `input_ids` takes precedence. Pretokenized rows can supply an `attention_mask` as a tensor, list, or tuple with one entry per token. Before forming windows, the runner drops tokens with a zero mask and keeps every nonzero entry, including fractional values such as `0.5`. These values select tokens without weighting their scores. Text is tokenized once with the candidate's tokenizer. Each model receives the same input IDs and attention masks. By default, inputs go to each model's own device. Set `device` only when both models can accept inputs there.

| Metric | What it measures | Options |
| --- | --- | --- |
| `PPL` | Next-token perplexity over the scored windows. The candidate value is in `report.values` and dense perplexity in `report.reference`. | `PPLConfig(window=2048, stride=1024)`. Use `stride=0` for the minimum overlap of one context token between windows. |
| `KLD` | KL divergence from the reference to the quantized next-token distribution. | `KLDConfig(positions=64, temperature=1.0)` |
| `TOP_K` | Fraction of reference top-k tokens also in the candidate's top k. | `MeasureConfig()` uses widths `(1, 5)`. Standalone `TOPKConfig()` uses `(1,)`. |
| `RMSE` | Root-mean-square logit difference at sampled positions. | `RMSEConfig(normalize=False)`. Set `normalize=True` to divide by the reference logit RMS. |

`metrics` accepts one or more metric configs, `Metric` members, or metric names such as `"KLD"`. All four metrics share one forward per batch per model. `MeasureConfig.positions` sets the sample budget per window for KLD, top-k overlap, and RMSE. When it is `None`, the runner uses `KLDConfig.positions` if KLD is selected, or 64 otherwise. Without PPL, `model.measure()` uses 512-token windows with a one-token overlap. By default, `max_batches=4` caps the number of windows and `batch=1` sends one window per forward. Larger batches pad and mask the same windows. Use `report.batches` and `report.positions` for the forward-batch and sampled-logit counts.

Each window samples logit positions up to its own unpadded length. KLD and top-k overlap give each sampled position equal weight across all batches, including a shorter final batch. RMSE pools squared errors across all sampled logit elements before taking the square root, and normalized RMSE uses the reference RMS over those same elements. For the same set of windows, changing `batch` preserves `report.positions` and the metric weighting. Batch shape can still affect forward numerics, especially in BF16. Direct callers of `measure_models()` should also account for `max_batches` capping the number of forward batches, which can change how many supplied windows get scored. [Measurement runner](https://github.com/ModelCloud/GPTQModel/blob/334a144c1c07907892ba92c1cc473db9193d7c13/gptqmodel/measure/runner.py)

The runner stores sampled logits on the CPU in the dtype each model returns. It releases the full batch logits before the next forward pass. Top-k overlap ranks the stored values directly. This preserves top-token changes between close FP32 logits and keeps finite BF16 values above the FP16 limit from overflowing during capture. Stored samples use four bytes per FP32 logit and two bytes per BF16 or FP16 logit. Top-1 overlap compares token IDs directly. For larger `k`, overlap compares pairs when `k²` fits within the vocabulary size and uses a vocabulary-sized membership mask otherwise. [Top-k overlap](https://github.com/ModelCloud/GPTQModel/blob/334a144c1c07907892ba92c1cc473db9193d7c13/gptqmodel/measure/metrics.py)

Logit RMSE widens both inputs to FP64 before subtraction and accumulates squared errors in chunks of up to 262,144 elements. This avoids overflow for large finite FP32 differences and underflow for tiny ones. Normalized RMSE uses the same precision for the reference sum of squares.

PPL scores each next-token transition in a dataset row once when all of that row's windows fit within the window cap. With an attention mask, both the source and target must be unmasked. This excludes the step from left padding to the first real token. Each window scores only its new targets, and the step is capped at `window - 1` so a token from the previous window supplies context at the boundary. Changing `window` or `stride` can still change the context available for each prediction. KLD, top-k overlap, and logit RMSE continue to sample positions within each window.

Perplexity scoring computes negative log-likelihood in row tiles to reduce temporary memory for long windows and large batches. It sizes each tile for a 32 MiB budget for FP32 logits and log-softmax, with a minimum of one vocabulary row. Account for the model's forward-pass logits separately when sizing batches. [Loss implementation](https://github.com/ModelCloud/GPTQModel/blob/334a144c1c07907892ba92c1cc473db9193d7c13/gptqmodel/measure/metrics.py#L111)

When calling the tensor metrics directly, pass a non-empty batch. `mean_negative_log_likelihood()` requires at least two token positions. KLD, top-k overlap, and logit RMSE require at least one already-scored logit position. Invalid extents raise `ValueError`. [Metric input checks](https://github.com/ModelCloud/GPTQModel/blob/334a144c1c07907892ba92c1cc473db9193d7c13/gptqmodel/measure/metrics.py)

If exponentiating the mean negative log-likelihood exceeds the floating-point range, the report uses positive infinity and can still grade it against the configured threshold.

KLD computes log probabilities in FP32. A reference log probability of `-inf` contributes zero. A finite reference log probability paired with a candidate log probability of `-inf` contributes `+inf`, even if exponentiating the reference value underflows to zero. Invalid reference distributions such as a row of all `-inf` logits propagate `NaN`. [Measurement metrics](https://github.com/ModelCloud/GPTQModel/blob/334a144c1c07907892ba92c1cc473db9193d7c13/gptqmodel/measure/metrics.py) · [Perplexity reporting](https://github.com/ModelCloud/GPTQModel/blob/334a144c1c07907892ba92c1cc473db9193d7c13/gptqmodel/measure/runner.py)

For direct callers, `gptqmodel.measure.build_token_rows()` returns `TokenWindow` objects with `input_ids` and a target-aligned `score_mask`, both shaped `[1, tokens]`. It stops building windows at `max_rows`, even within a long row. Pass those objects directly to `measure_models()` to preserve target coverage across overlaps. Plain `[1, tokens]` tensors are also accepted and score every transition within each supplied tensor.

Metrics are report-only by default, so `report.overall` and `report.passed` are `None`. To grade a metric, attach a `GradedThresholdConfig` to its `threshold` field. Supply a mapping from `MetricGrades.PASS` and/or `MetricGrades.WARN` to comparisons such as `"<=0.05"`. The first matching bound in PASS-then-WARN order wins and unmatched values receive FAIL. Top-k grading uses the lowest overlap across the requested widths. The report keeps the worst configured grade, and `strict=True` raises `MeasurementError` with the report on FAIL. Use `report.to_json()` for structured values and grades.

[Measurement guide](https://github.com/ModelCloud/GPTQModel/blob/334a144c1c07907892ba92c1cc473db9193d7c13/docs/measurement.md) · [Public API](https://github.com/ModelCloud/GPTQModel/tree/334a144c1c07907892ba92c1cc473db9193d7c13/gptqmodel/measure)

### Reuse a reference capture

Use `capture_reference()` once when comparing several quantized candidates against the same dense model. The returned `ReferenceCapture` holds the prepared batches and the signals required by the selected metrics. You can release the dense model before loading the candidates. `measure_against()` reuses those batches and accepts any metric whose required signals were captured. PPL needs negative log-likelihood totals. KLD, top-k overlap, and RMSE need sampled logits and must use the same requested `positions` budget as the capture. To change the windows, batching, captured signals, or sample budget, create a new capture.

Reference capture applies `max_batches` before allocating padded batches. When `measure_against()` requests only PPL, it collects only negative log-likelihood from the candidate, even if the reference capture includes sampled logits. [Measurement runner](https://github.com/ModelCloud/GPTQModel/blob/334a144c1c07907892ba92c1cc473db9193d7c13/gptqmodel/measure/runner.py)

```python
from gptqmodel import GPTQModel
from gptqmodel.measure import (
    MeasureConfig,
    build_token_rows,
    capture_reference,
    measure_against,
)

reference = GPTQModel.load("/models/dense-checkpoint", device="cpu")
config = MeasureConfig(metrics=("KLD", "RMSE"), positions=64)
rows = build_token_rows(
    reference.tokenizer,
    ["Replace this with representative held-out text."],
    max_rows=config.max_batches,
)
capture = capture_reference(
    reference.model.eval(), rows, config, pad_token_id=reference.tokenizer.pad_token_id
)
del reference

for path in ("/models/quantized-a", "/models/quantized-b"):
    candidate = GPTQModel.load(path)
    report = measure_against(candidate.model.eval(), capture, config)
    print(path, report.values)
    del candidate
```

## Run a checkpoint comparison from the CLI

Pass the quantized checkpoint with `--model` and its matching dense checkpoint with `--reference`. The CLI loads both through `GPTQModel.load()`, including checkpoints supported by GPT-QModel's bundled definitions. Repeat `--text FILE` to use several text files, or pipe text to stdin. Each file is read as one text row and split into token windows using the candidate tokenizer.

```bash
python -m gptqmodel.measure \
  --model /models/quantized-checkpoint --reference /models/dense-checkpoint \
  --device cuda:0 --reference-device cpu --text held-out.txt \
  --ppl --kld --kld-pass '<=0.05' --json-out report.json
```

| Options | Behavior |
| --- | --- |
| `--device`, `--reference-device` | The candidate uses normal loader placement when `--device` is omitted. The reference defaults to `--device` if supplied and `cpu` otherwise. |
| `--ppl`, `--kld`, `--rmse`, `--topk K[,K]` | Select metrics. With no metric selectors, all four run, with top-k width `1`. Use `--topk 1,5` for two widths. |
| `--window`, `--stride` | PPL window length and step, defaulting to `512` and `256`. Without PPL, windows have length `512` and a one-token overlap. |
| `--positions`, `--batch`, `--max-batches` | Default to `64` sampled positions per window for logits metrics, `1` row per forward, and at most `4` windows. |
| `--ppl-pass`, `--kld-pass`, `--rmse-pass`, `--topk-pass` | Each quoted bound selects and grades its metric. A result outside the bound receives FAIL. Metrics without a bound are report-only. |
| `--json`, `--json-out FILE` | Choose one. `--json` prints the report as JSON in place of the table, and library logs may precede it. `--json-out` writes a clean JSON file and keeps the table on stdout. |

Exit status is `0` when no configured grade fails, including report-only runs, `1` on a failing grade, and `2` for invalid arguments, measurement errors, or failure to write the report. `--fail-on` defaults to `fail`. With `--fail-on warn`, a WARN grade would also exit `1`. The CLI's `--*-pass` bounds produce only PASS or FAIL. [CLI source](https://github.com/ModelCloud/GPTQModel/blob/334a144c1c07907892ba92c1cc473db9193d7c13/gptqmodel/measure/__main__.py)

## Evalution: the current benchmark path

### Relationship to the external repository

The package is spelled **Evalution**, imported as `evalution`, and maintained at [ModelCloud/Evalution](https://github.com/ModelCloud/Evalution). GPT-QModel's README points users there for post-quantization benchmarking. Evalution owns its benchmark factories, engines, sessions, results, and most task-specific prompting/scoring. GPT-QModel's repository adds a compatibility/test adapter and a local ARC-Challenge loglikelihood suite; it does not vendor the entire benchmark library.

Evalution 0.0.21 passes `device` to `GPTQModel.load()` for single-device evaluation. When the engine receives `device_map="auto"`, it translates that setting to `placement="accel:auto"` on GPT-QModel versions that expose `placement`. [Evalution engine source](https://github.com/ModelCloud/Evalution/blob/v0.0.21/evalution/engines/gptqmodel_engine.py)

The README's native-engine usage is:

```python
import evalution as eval

run = (
    eval.GPTQModel(
        backend="marlin",
        device="cuda:0",
    )
    .model(eval.Model(path="ModelCloud/Llama-3.2-1B-Instruct-gptqmodel-4bit-vortex-v2.5"))
    .run(eval.benchmarks.gsm8k_platinum(apply_chat_template=True, batch_size=16))
)
print(run.to_dict()["tests"][0]["metrics"])
```

Those explicit backend/device/batch values are an example, not defaults for every task or machine. This example selects **Marlin on NVIDIA CUDA**; it is not an AMD ROCm recipe. On AMD, choose an explicitly ROCm-compatible backend for the saved layout and confirm the evaluator's installed adapter accepts it. Consult the installed Evalution version for its broader benchmark API.

### Repository `evaluate()` signature

The current compatibility helper lives in `tests/eval.py`, **not** `gptqmodel/utils/eval.py`:

```python
def evaluate(
        model_or_id_or_path: Any = None,
        tokenizer: Any = None,
        tasks: Any = None,
        batch_size: int | str = 1,
        trust_remote_code: bool = False,
        output_path: Optional[str] = None,
        llm_backend: str = "gptqmodel",
        backend: BACKEND | str | None = BACKEND.AUTO,
        model_args: Optional[Dict[str, Any]] = None,
        **args,
):
```

| Parameter | Default | Meaning |
|---|---|---|
| `model_or_id_or_path` | `None` | Model path/ID or supported loaded model/wrapper. `None` is not a valid evaluation target. |
| `tokenizer` | `None` | Used to resolve tokenizer-path configuration; a live-model session still requires a tokenizer attached to the model. |
| `tasks` | `None` | Defaults to `("arc_challenge",)`; list/tuple or one task identifier accepted. |
| `batch_size` | `1` | Engine batch policy. String `"auto"` is resolved to a conservative integer before Evalution runs: an estimated batch of 1–16, or fallback 8 when memory/config information is unavailable. Explicit sizes are preserved. |
| `trust_remote_code` | `False` | Model/config custom-code permission. |
| `output_path` | `None` | Result writing only occurs for a path whose suffix is `.json`. A directory path does not automatically create a result filename. |
| `llm_backend` | `"gptqmodel"` | Only `gptqmodel`, `vllm`, `sglang`, normalized case/whitespace. Chooses the Evalution engine family. |
| `backend` | `BACKEND.AUTO` | GPT-QModel inference backend for the native-engine path; distinct from `llm_backend`. |
| `model_args` | `None` | Split into known engine options and remaining model-load kwargs. |
| `gen_kwargs` in `**args` | `None` | Mapping or comma-separated `key=value` settings, interpreted by the suite builder. |
| `apply_chat_template` in `**args` | `False` | Requested chat formatting for suites that consume it. |
| `suite_kwargs` in `**args` | `{}` | Passed to the selected benchmark factory/local suite, with task-specific defaults filled via `setdefault`. |

Any other top-level `**args` cause `TypeError`. This helper is not a drop-in implementation of every old lm-eval option.

`evaluate(batch_size="auto")`, also used by `scripts/eval_model.py --batch-size auto`, estimates per-request logits, KV-cache, and activation storage from a live model's config or a local checkpoint's `config.json`. It budgets 25% of the smaller of total and positive free accelerator memory, applies a 2× per-request allowance, and caps the initial batch at 16 with a minimum of 1. The sequence estimate uses 512 prompt tokens plus `suite_kwargs["max_new_tokens"]` (default 256); dtype sizing uses `model_args["dtype"]` (default two bytes). Missing accelerator-memory data, config, or vocabulary size selects 8, including a Hub ID without a live/local config. This is a heuristic rather than a guarantee that the batch fits; pass an explicit size when needed. Benchmark-specific `suite_kwargs` can override a suite's batch setting independently.

The repository’s `ModelTest.evaluate_model()` harness retries after an out-of-memory error. Standalone `evaluate()` leaves retries to the caller. It halves the last effective request batch for the failing task, accounting for the suite’s batch limit. For a string model path or ID with an explicit `max_batch_tokens` above 1, it also halves that token budget. This shrinks the paged cache’s static buffers even when the request batch is already 1. The harness allows up to six retries by default (`EVAL_OOM_MAX_RETRIES`). See the [batch resolver](https://github.com/ModelCloud/GPTQModel/blob/334a144c1c07907892ba92c1cc473db9193d7c13/tests/eval.py) and [model-test harness](https://github.com/ModelCloud/GPTQModel/blob/334a144c1c07907892ba92c1cc473db9193d7c13/tests/models/model_test.py).

```python
# Run from a checkout where the repository's tests package is importable.
from tests.eval import evaluate, format_eval_result_table

result = evaluate(
    model_or_id_or_path="/path/to/quantized-checkpoint",
    tasks=["arc_challenge"],
    batch_size=1,
    apply_chat_template=True,
    model_args={"device": "cuda:0", "dtype": "bfloat16", "seed": 42},
    suite_kwargs={"max_rows": 32, "stream": True},
    output_path="results/arc-smoke.json",
)
print(format_eval_result_table(result))
```

A `max_rows=32` result is a smoke check, not the full benchmark score.

### Tasks, suites, and defaults

`SUPPORTED_TASKS` exposes these identifiers to the CLI:

| Listed task identifiers | Special behavior in `tests/eval.py` |
|---|---|
| `arc_challenge` | Local multiple-choice loglikelihood suite; removes `num_fewshot`. |
| `arc_easy`, `boolq`, `gpqa`, `hellaswag`, `openbookqa` | Generic callable lookup on `evalution.benchmarks`; default suite batch size is supplied. |
| `gsm8k_cot` | `benchmarks.gsm8k(variant="cot", ...)`. |
| `gsm8k_platinum_cot` | `benchmarks.gsm8k_platinum(variant="cot", ...)`. |
| `mmlu`, `mmlu_stem` | `benchmarks.mmlu`; STEM sets `subsets="stem"`; both default `stream=True`. |
| `mmlu_pro`, `mmlu_pro:math` | `benchmarks.mmlu_pro`; colon suffix becomes `subsets`. |

The Python builder also accepts nonempty `mmlu_pro:<subset>` values and callable generic benchmark names. The CLI's fixed supported-task list is narrower; for example, an arbitrary colon subset is not automatically allowed by its `_resolve_task()`.

| Setting | Builder behavior |
|---|---|
| Generative GSM8K/MMLU-Pro defaults | `max_new_tokens=256`, `do_sample=False`, `temperature=0.0`, unless provided through the relevant settings/suite kwargs. |
| Explicit `suite_kwargs` | Usually win because task defaults use `setdefault`. Do not accidentally specify contradictory generation settings in two places. |
| `streaming` | Normalized to `stream` when `stream` is absent; removed when both appear. Here this means **dataset streaming**, not token streaming. |
| Local MMLU/GSM8K fixtures | The source-checkout helper can prefer configured local fixtures when present; otherwise it leaves normal dataset defaults. Record the actual source/revision used. No maintainer-specific directory is required. |
| `gen_kwargs` string | Comma-separated items containing `=`; scalar coercion handles booleans, null/none, integers, floats, otherwise strings. Items without `=` are ignored. Prefer a mapping for complex values. |

The builder does not forward every parsed `gen_kwargs` field to every task. Its explicit generative defaults read `max_new_tokens`, `do_sample`, and `temperature`; additional task-specific settings should be supplied through an appropriate `suite_kwargs` field supported by that factory. Generic suites do not automatically inherit all chat/generation flags.

The separate source-checkout script [`scripts/gsm8k_eval.py`](https://github.com/ModelCloud/GPTQModel/blob/334a144c1c07907892ba92c1cc473db9193d7c13/scripts/gsm8k_eval.py) defaults `--max-prompt-tokens` to `4096`. It truncates overlong prompts from the front so the question and answer prefix at the end take priority over demonstrations, retaining a leading BOS token when the budget allows. It prints a warning when truncation happens and reports `truncated_prompts` and `max_prompt_tokens` with the result; record them when comparing runs.

The script reports `correct` and `accuracy` with `metric="strict-match"`. It scores the last `#### N` answer marker and counts an unmarked response as incorrect. `flexible_correct` and `flexible_accuracy` report the metric that falls back to the final number in unmarked text. Use the matching metric when comparing with earlier runs.

### Engine and live-model behavior

| Target/engine | Construction |
|---|---|
| Path + native `gptqmodel` | Builds `evalution.GPTQModel` with backend, device/map, dtype, attention policy, seed, batch size, trust, padding side (default left), and supported graph settings; then builds an `evalution.Model`. |
| Loaded Transformers/PEFT model or GPT-QModel-like wrapper | Requires a resolvable model path and attached tokenizer; builds a `TransformersCompatSession` retaining the wrapper so composite-model forward shims remain active. |
| `vllm` | Builds Evalution's VLLM engine; wrapper defaults include tensor parallel size 1 and GPU memory utilization 0.9, unless supplied. This is separate from GPT-QModel's `utils/vllm.py` Python-generation adapter. |
| `sglang` | Builds Evalution's SGLang engine with translated engine options. This is also separate from the direct GPT-QModel runtime wrapper. |

Known engine options include device/map, dtype, attention implementation/backend, seed/random seed, padding side, tensor/pipeline/data parallel settings, memory/context limits, tokenizer configuration, quantization/load format, and engine-specific kwargs. Reserved model-identity/backend/tokenizer entries are dropped rather than blindly passed as loader kwargs. `safe_kwargs_call()` is used for selected engine constructors to tolerate changed optional signatures.

For continuous batching with `llm_backend="gptqmodel"` and a string model path or ID, pass engine settings in `model_args`. Use `max_batch_tokens` to limit the token budget independently of the request count (`batch_size`). The helper also forwards `max_blocks_per_request`, `allow_block_sharing`, `manual_eviction`, `kv_padding_interval_size`, `q_padding_interval_size`, `max_cached_graphs`, and `use_async_batching` when the installed Evalution engine accepts them.

Native Llama passes attention arguments to the cache update so the paged cache can supply per-layer metadata to the attention backend. [Llama attention](https://github.com/ModelCloud/GPTQModel/blob/334a144c1c07907892ba92c1cc473db9193d7c13/gptqmodel/models/ports/native/llama/modeling_llama.py)

For live models, tokenizer preparation uses Evalution's `_clone_prepare_tokenizer`; the requested padding side is applied to both tokenizers and missing pad IDs are filled from EOS IDs when available. Sessions are closed in `finally`, with `session.gc()` between tasks. Results use Evalution's `RunResult` structure with model, engine/execution metadata, and `tests`.

### ARC-Challenge scoring and metric aliases

The local `_ArcChallengeLoglikelihoodSuite` defaults to `allenai/ai2_arc`, configuration `ARC-Challenge`, split `test`, `stream=True`, no row cap, and optional chat formatting. Each choice is scored as a continuation, with a leading space added when it lacks whitespace. It selects both the maximum total logprob and maximum token-normalized logprob:

| Metric | Definition |
|---|---|
| `accuracy,loglikelihood` | Correctness of the choice with greatest continuation logprob. |
| `accuracy,loglikelihood_norm` | Correctness of the choice with greatest `logprob / max(token_count, 1)`. |

Per-sample results retain prompts, choice scores, gold index, raw/normalized predicted indices, and normalized-choice text. This is not free-form letter-generation accuracy. The chat-render helper falls back to the original prompt if template rendering fails; inspect saved prompts instead of assuming a requested template was necessarily used.

`get_eval_task_results()` extracts task metrics from `result["tests"]`; `get_eval_task_metrics()` also resolves colon MMLU-Pro names to underscore result names. `resolve_eval_metric_alias()` preserves these legacy metric spellings:

| Legacy metric | Current lookup |
|---|---|
| `acc`, `acc,none` | `accuracy,loglikelihood` |
| `acc_norm`, `acc_norm,none` | `accuracy,loglikelihood_norm` |

### CLI helper

Run from the checkout with its imports available:

```shell
PYTHONPATH=. python scripts/eval_model.py --list-tasks
mkdir -p results
PYTHONPATH=. python scripts/eval_model.py \
  --model /path/to/quantized-checkpoint \
  --tasks arc_challenge \
  --chat-template-tasks arc_challenge \
  --batch-size 1 \
  --output results/arc.json
```

| Flag | Default/behavior |
|---|---|
| `--model` | Required unless listing tasks. |
| `--backend` | `auto`; parsed from lowercase `BACKEND` member names. |
| `--tasks` | `arc_challenge`, comma-separated. |
| `--chat-template-tasks` | None; comma-separated task subset. |
| `--batch-size` | `auto`; integer or `auto`. |
| `--dtype` | `auto`, passed to model loading. |
| `--gen-kwargs` | None; generation settings for evaluation. |
| `--model-arg KEY=VALUE` | Repeatable evaluation model arguments. |
| `--load-arg KEY=VALUE` | Repeatable `GPTQModel.load()` kwargs. |
| `--trust-remote-code` | Opt-in boolean. |
| `--output` | `evalution_results.json`; `-` disables saving. |
| `--table-format` | `github`. |

The CLI does not create output parent directories; the example creates `results/` first. In contrast, the Python helper creates parent directories when writing a `.json` `output_path`.

The script loads a `BaseQModel` first, then evaluates selected tasks and prints metrics. Unlike direct `evaluate(..., output_path="results.json")`, this CLI saves **aggregated task metrics only**, not the complete Evalution `RunResult` with per-row samples and execution metadata. Use the Python helper or Evalution directly when those records are required. The CLI evaluates its live wrapper with the helper's default `llm_backend="gptqmodel"`; `--backend` controls checkpoint loading and is not a switch to Evalution's VLLM/SGLang engine classes. For external-engine evaluation, call `evaluate()` with a model path, suitable `model_args`, and either `llm_backend="vllm"` or `llm_backend="sglang"` instead.

The script sets CUDA device ordering and allocator defaults; on Darwin it sets MPS fallback if unset. Do not infer that every model/backend in the test suite works on MPS from that convenience setting.

## Choose the appropriate measurement

| Measurement | What it establishes | Relevant implementation |
|---|---|---|
| Downstream benchmark accuracy | Correctness on a named task, prompt protocol, dataset, and answer parser. | Evalution; `tests/eval.py`; `scripts/eval_model.py`. |
| Quantization divergence | Change in next-token predictions relative to a matching dense checkpoint on the same input windows. | `model.measure()` and `python -m gptqmodel.measure`. |
| Perplexity | Average next-token prediction loss on a fixed token corpus/windowing protocol. | `scripts/benchmark_vptq.py::_perplexity`. |
| Calibration quality/data fidelity | What examples and token/mask distributions the quantizer actually consumed. | `utils/calibration.py`; `utils/data.py`. |
| Numerical kernel validation | Packed-format decoding, arithmetic, dtype, and layout correctness against an independent reference. | Kernel tests and `.agents/skills/gptqmodel-torch-oracle-numerics/SKILL.md`. |
| Model lifecycle regression | Source load, quantize, save, reload, generation, and expected task metrics. | `tests/models/model_test.py` and model-specific subclasses. |
| Paired same-weight activation experiment | Effect of activation policy while controlling the saved GPTQ weights and prompt protocol. | `tests/models/w4a_quality_regression.py` and W4A evidence artifacts. |

Do not substitute one row for another. A kernel can pass numerical tests while downstream accuracy regresses; a short perplexity run is not a full reasoning benchmark; a metadata-only runtime comparison is not fresh quantization validation.

## Dependencies, devices, and reproducibility

| Component | Requirement/boundary at this revision |
|---|---|
| Python | `>=3.11` in `pyproject.toml`. |
| Evalution | The optional `eval` extra requires `Evalution>=0.0.22`. Older Evalution releases can import at the package level but fail to load their Transformers engine with `tokenicer>=0.1.7`. The affected repository tests skip if the engine cannot import. [Evaluation extra](https://github.com/ModelCloud/GPTQModel/blob/334a144c1c07907892ba92c1cc473db9193d7c13/pyproject.toml) · [Test guard](https://github.com/ModelCloud/GPTQModel/blob/334a144c1c07907892ba92c1cc473db9193d7c13/tests/eval_stack.py) |
| Core tokenizer/data dependencies | Tokenicer supplies tokenizer engines and chat-template rendering. The package requires `tokenicer>=0.1.14`, `datashoal==0.1.5`, and `pypcre>=0.9.2`. [Runtime requirements](https://github.com/ModelCloud/GPTQModel/blob/334a144c1c07907892ba92c1cc473db9193d7c13/requirements.txt) |
| Torch and Transformers | The runtime requires `torch>=2.15.0`. The optional parity tests use `transformers[chat-template]>=5.26.0` from `requirements/test.txt`. Historical artifact versions below differ intentionally. |
| Model tests | `test` extra includes `pytest>=9.1.1`, `pytest-timeout>=2.4.0`, `parameterized>=0.9.0`. Large model fixtures and dataset access are separate requirements. |
| Engine evaluations | vLLM/SGLang optional environments and accepted checkpoint formats apply; see [Serving](Serving). |
| CUDA/ROCm/MLX | Use a backend supported by the actual hardware/build. No single CUDA/ROCm minimum belongs to the generic evaluation helper. Standalone MMLU-Pro counts prompt tokens on CPU and moves generation batches to `model.device`; the VPTQ comparison script still explicitly requires a CUDA device. Neither establishes blanket device/backend support. |

```shell
pip install 'gptqmodel[eval]' --no-build-isolation
# For repository regression tests as well:
pip install 'gptqmodel[test]' --no-build-isolation
```

Record at least checkpoint revision/hashes, runtime revision, dependency versions, device/backend, dtype, tokenizer/template version, dataset revision/split/hash, selected rows, seed, batch size, prompt limits, few-shot construction, generation settings, answer parser, and exact metric key. Seeded greedy generation does not remove every protocol or floating-point dependency.

## 🔬 Go deeper: metrics, data, and regression evidence

For perplexity, the usual definition is $\operatorname{PPL}=\exp(-\frac{1}{N}\sum_{i=1}^{N}\log p_\theta(t_i\mid t_{<i}))$, where $t_i$ is a scored token, $N$ is the number of scored targets, and log is natural log. Tokenization, window context, masking, and which targets count in $N$ all matter. The compact helper below scores shifted targets within **non-overlapping** windows, so it is not interchangeable with a sliding-window protocol. Lower perplexity is better under the same protocol, not a guarantee of better task accuracy.

Use the data-helper sections when debugging calibration/evaluation input boundaries. The historical W4A section is evidence about its recorded run, not a fresh qualification of this revision.

## Perplexity and compact quality comparisons

There is no current generic `tests/perplexity.py` harness in this checkout. The concrete compact implementation is `scripts/benchmark_vptq.py`, alongside task-driven model tests. Its default comparison covers dense, VPTQ, and GPTQ at nominal 2/4/8 bits.

```shell
PYTHONPATH=. python scripts/benchmark_vptq.py \
  --model /path/to/source-model \
  --output-root /path/to/benchmark-artifacts \
  --configs dense,gptq4 \
  --device cuda:0
```

This can quantize and save models; it is not a read-only evaluation command. Choose writable output storage and a workload appropriate for the GPU. Its important defaults are:

| Flag | Default |
|---|---|
| `--configs` | `dense,vptq2,vptq4,vptq8,gptq2,gptq4,gptq8` |
| `--device` | `cuda:0`; non-CUDA device types rejected |
| `--calibration-rows` | `128` |
| `--calibration-concat-size` | `512` |
| `--eval-tokens` | `8192` |
| `--eval-seq-len` | `1024` |
| `--decode-tokens` | `32` |
| `--warmup`, `--trials` | `1`, `1` |
| `--arc-batch-size`, `--arc-tasks` | `32`, `arc_easy` |
| `--with-speed`, `--with-arc` | False; opt-in additional work |

Calibration takes deterministic complete blocks from the beginning of WikiText-2 raw **train**, joining text with `"\n\n"`, disabling added special tokens, and truncating to the calibration budget. Evaluation uses the **test** split with the same join and special-token policy, capped by `--eval-tokens`. The script uses `AutoTokenizer.from_pretrained()` directly; record that tokenizer path/version when comparing it with Tokenicer-normalized model-test results.

`_perplexity(model, tokens, args)` moves tokens to the requested device, iterates non-overlapping windows of `eval_seq_len`, disables KV cache, computes FP32 next-token cross entropy with summed reduction, accumulates scored token counts, and returns:

```math
\operatorname{PPL} = \exp\!\left(\frac{\text{total next-token negative log likelihood}}{\text{total scored tokens}}\right).
```

Windows shorter than two tokens are skipped. This is **not** a sliding-window full-context likelihood: each window's first token is unscored and cross-window transitions are omitted. Changing sequence length, token budget, tokenizer, BOS/EOS behavior, or corpus concatenation changes the measurement. Empty/insufficient token input leaves the scored-token count zero and raises division by zero; it does not return a sentinel perplexity. Compare only matched protocols.

## Data preparation helpers: `utils/data.py`

These are lower-level block/batch helpers, not complete accuracy or perplexity scorers.

### `make_data_block`

```python
def make_data_block(
    samples: Dict[str, List[str]],
    prompt_col_name: str,
    label_col_name: str,
    tokenizer: PreTrainedTokenizer,
    preprocess_fn: Optional[Callable] = None,
    sample_max_len: int = 1024,
    block_max_len: int = 2048,
    add_eos_token: bool = False,
    truncate_prompt: bool = True,
    merge_prompt_label: bool = False,
) -> Dict[str, List[LongTensor]]:
```

| Option | Behavior |
|---|---|
| `samples`, column names | Batched prompt/label strings, optionally transformed by `preprocess_fn`. |
| `sample_max_len=1024` | Combined prompt/label length budget. |
| `truncate_prompt=True` | Removes excess tokens from the **front** of the prompt. False removes from the end of the label. Empty labels are dropped. |
| `add_eos_token=False` | When true, appends tokenizer EOS to each label before length handling. |
| `merge_prompt_label=False` | False keeps prompt inputs and separate label targets. True concatenates prompt+label and masks prompt/pad targets with `-100`. |
| `block_max_len=2048` | Budget based on padded rows in each block, not a count of independent text examples. |

Rows are sorted by input length, packed into blocks, and left-padded internally. The actual return keys are `input_ids`, `attention_mask`, and **`labels`** with nested Python lists, despite the broad return annotation and an older singular-label docstring. With prompt truncation, an overlong label is capped first and the remaining budget keeps the prompt tail, so combined length cannot exceed `sample_max_len`. Any packed row exceeding `block_max_len` raises `ValueError` with guidance to raise that limit or lower the sample limit; it is not silently split. Block flushing never appends an empty block.

### `collate_data`

```python
def collate_data(
    batch: List[Dict[str, List[List[int]]]],
    pad_token_id: int,
    padding_side: str = "right",
) -> Dict[str, Tensor]:
```

It flattens rows across outer items, validates ID/mask lengths, pads globally on the requested side, and returns `input_ids` as long tensors and `attention_mask` as boolean tensors. If any item contains `labels`, every input row must have one label row. The collator returns long `labels` padded on the requested side with `-100` to the longest label row in the batch, independently of input width. Tensor-backed label columns are accepted, and label padding stays on the label tensor’s device. Empty input produces `(0, 0)` tensors. [Collator](https://github.com/ModelCloud/GPTQModel/blob/334a144c1c07907892ba92c1cc473db9193d7c13/gptqmodel/utils/data.py)

### `get_dataloader`

```python
def get_dataloader(
    data_path_or_name: str,
    prompt_col_name: str,
    label_col_name: str,
    tokenizer: PreTrainedTokenizer,
    load_fn: Optional[Callable] = None,
    preprocess_fn: Optional[Callable] = None,
    num_samples: int = 128,
    sample_max_len: int = 1024,
    block_max_len: int = 2048,
    add_eos_token: bool = False,
    truncate_prompt: bool = True,
    merge_prompt_label: bool = False,
    load_fn_kwargs: Optional[dict] = None,
    preprocess_fn_kwargs: Optional[dict] = None,
    **kwargs,
) -> DataLoader:
```

The loader uses a caller-supplied `load_fn` or defaults to `datashoal.hf_compat.load_dataset()` via `gptqmodel.utils.dataset_loader`. The default loader uses local files and the local Hub cache. Pass `load_fn_kwargs={"local_only": False}` to allow a Hub download. A split mapping chooses `evaluation`, then `test`, otherwise `train`. The loader randomly selects up to `num_samples` with Python `random.sample`, maps the entire selection through `make_data_block` with one process and cache reuse disabled, and sets DataLoader `batch_size=1`, `shuffle=False`, and its own collator. One outer item can contain many padded rows.

Implementation caveats:

- Seed Python's RNG yourself for repeatable selection; there is no seed argument.
- `preprocess_fn=None` is supported; a supplied callable alone is wrapped with `preprocess_fn_kwargs`.
- It requires random access (`len()`, `.select()`, `.map()`) and raises `TypeError` for unsized inputs, including a streaming split selected from a dataset dictionary.
- Sampling, mapping, and block materialization are in memory; block/sample limits are enforced by `make_data_block`.
- Its collator preserves labels. With the default `merge_prompt_label=False`, those labels contain only the targets, so their width can differ from `input_ids`.

## Calibration normalization: `utils/calibration.py`

```python
def prepare_calibration_dataset(
    qmodel,
    calibration_dataset: CalibrationInputType,
    calibration_dataset_concat_size: Optional[int] = None,
    calibration_dataset_sort: Optional[str] = None,
    batch_size: int = 1,
    calibration_data_min_length: int = 10,
    calibration_concat_separator: Optional[str] = None,
    logger=None,
):
```

This is the normalization path used by model calibration preparation, not a downstream task metric. It materializes finite incoming iterables, rejects empty datasets and a single dataset string, and uses `qmodel.tokenizer` and `qmodel.support_batch_quantize`. Top-level mappings may describe one example or columns of examples, including a batched tokenizer `BatchEncoding`; recognized columns must have equal row counts. A Hugging Face split mapping such as `DatasetDict` is rejected: select `dataset["train"]` first.

| Input/policy | Behavior |
|---|---|
| List/iterable of raw strings | Requires a tokenizer; tokenizes with added special tokens and PT tensors. A bare string is not the whole dataset. |
| Dictionary with `messages` | Prefers callable `apply_template`; otherwise requires an actual chat template for `apply_chat_template`. The latter is requested with `tokenize=False, add_generation_prompt=False`; `apply_template` is requested with `tokenize=False` only. On `TypeError`, the helper retries with messages alone. Rendered template text is tokenized with `add_special_tokens=False`, avoiding duplicate BOS. |
| `messages` without a usable template | Falls back to that row's `text` if present, with a warning; otherwise fails. |
| Dictionary with `text` | Raw-text tokenization. |
| Dictionary with `input_ids` | Normalizes integer IDs of rank 1 or 2 and optional masks; rejects boolean, floating, complex, scalar, or empty IDs. |
| Integer sequence/tensor | Normalizes IDs; absent attention mask becomes all ones. |
| Attention masks | Normalized into sequence keep masks, including 3D/4D causal grids and additive masks. Causal query axes collapse with `any` so a token attended by any query is kept; incompatible shapes raise. |
| Position limits | Uses `qmodel.model.config.max_position_embeddings` and supported fallback names (`max_sequence_length`, `max_seq_len`, `n_positions`, `seq_length`). Without concatenation, trims IDs/masks together according to `tokenizer.truncation_side` (default `right`), independently of padding side. With concatenation, preserves long source documents for packing and rejects a window size above the resolved positional limit. |
| Minimum length | Requires more than `CalibrationConfig.min_length` non-padding tokens (default 10), checked per source row without concatenation or per packed window with concatenation. |
| Concatenation size | Optional target-size token blocks, spanning source examples/chunks; final partial buffer is padded. A nonempty separator can force an earlier short block to flush without padding. Requires tokenizer access. |
| Concatenation separator | `None` means empty string, not automatic newline or EOS. A nonempty separator is tokenized with `add_special_tokens=False` and inserted by the concatenation loop. |
| Sort | `asc`, `desc`, `shuffle`, or `None` (preserve order); other values raise. Shuffle uses Python RNG. |
| Batch-quantization support | Uses `collate_data` with tokenizer padding side and logs padded/nonpadded totals. Otherwise returns individual blocks with `input_ids` only. |

`GPTQMODEL_LOG_CALIBRATION_SAMPLES` is an integer count (default `0`), not `env_flag` boolean syntax. Positive values preview the exact sorted token rows before batching, decode up to 128 IDs, and limit displayed text. Previewing can reveal calibration text; avoid it for sensitive datasets. Invalid noninteger values fail integer parsing.

The optional concatenation loop consumes **every row** of each normalized example, stripping padding before packing. Short source rows are not filtered out and long documents are not position-trimmed before windowing. Minimum-length filtering applies to the resulting windows, including the tail; no usable windows raises `ValueError`. With batch quantization enabled, use a positive `batch_size` and a valid integer pad ID when rows need padding. See [calibration processing order](Quantization-Lifecycle#2-calibration-data-ingestion).

HF datasets are read with Python-row formatting without changing the caller's display format; Arrow table slices normalize through `to_pydict()`. Shared chat rendering forwards a row's `tools`/`documents` when present, with messages-only compatibility fallbacks as described in [calibration ingestion](Quantization-Lifecycle#2-calibration-data-ingestion). Decision Transformer instead opts into already-batched [named tensor calibration](Quantization-Lifecycle#tensor-input-models-decision-transformer), with no tokenizer or token-length policies.

Calibration and evaluation must remain separate. Changing concatenation, separators, truncation, tokenizer/template, or ordering changes the quantization input distribution. A dataset described as streaming can still be materialized by this helper, so bound the iterable and memory budget before calling it.

`GPTQMODEL_RESUME=1` is retired and raises at quantization entry; unset it and use explicit `CheckpointConfig` for checkpoint resumption. AWQ/Paro receive `CalibrationConfig.batch_size` explicitly; `AWQ_BATCH_SIZE` is no longer a supported control. Evaluation batch sizes remain separate from calibration. See [Quantization Lifecycle](Quantization-Lifecycle).

## Standalone MMLU-Pro utility

`gptqmodel/utils/mmlupro.py` is a separate chain-of-thought runner; it is not the same code path as Evalution's `mmlu_pro` factory.

```python
def mmlupro(model: PreTrainedModel,
            tokenizer: PreTrainedTokenizerBase,
            ntrain: int = 5,
            selected_subjects: str = "all",
            save_dir: str = "results",
            global_record_file: str="eval_record_collection.csv",
            batch_size: int = 1,
            seed: int = 12345,
            max_samples: int | None = None):
```

| Parameter/constant | Behavior |
|---|---|
| `model`, `tokenizer` | Native-compatible model/generation API and tokenizer. Caller should use the intended evaluation state/device. |
| `ntrain=5` | First category-matched validation examples for few-shot CoT prompting, reduced when the prompt is too long. |
| `selected_subjects="all"` | Otherwise comma-separated substring matching after space/underscore normalization; categories are sorted. |
| `save_dir="results"` | Default is redirected to `logs/mmlupro/results`. |
| `global_record_file` | Bare relative filename is placed under `logs/`; CSV rows are appended. |
| `batch_size=1` | Static DataLoader batch size. String `"auto"` is replaced by 4 with a warning, not measured auto-batching. |
| `seed=12345` | Calls Python `random.seed`, not a full Torch/CUDA deterministic setup. |
| `max_samples=None` | Optional cap **per selected subject**. |
| `max_model_length` / `max_new_tokens` | Module constants 4096 / 2048. |
| `stop_string` | `"Question:"`. |

It loads the test and validation splits of `TIGER-Lab/MMLU-Pro` through DataShoal with `local_only=False`, removes `"N/A"` options, builds CoT demonstrations from validation, and asks the model to finish with `the answer is (X)`. The length-check loop counts tokens on CPU and reduces few-shot count until prompt length is strictly below `4096-2048`. If the zero-shot prompt still does not fit, it raises `ValueError` naming the subject and budget instead of retrying below zero. The batch tokenizer also enables truncation at 4096 and left padding.

Generation uses `do_sample=False`, `temperature=0.0`, 2048 new tokens, and `stop_strings=["Question:"]`, passing `tokenizer=` to generation. Both `input_ids` and `attention_mask` move to `model.device` and are forwarded. Only tokens after padded prompt width are decoded; the stop marker is removed from returned text.

Answer extraction tries, in order, `answer is (A-J)`, an answer-line pattern, then the last standalone A-J letter. Although the option-label list goes through P, the extraction regexes only accept A-J. An unparsed response is scored using a random option, not automatically marked wrong. `eval_cot()` now calls `save_res()` once and reuses that accuracy/count result for logging and return, avoiding inconsistent random fallback draws. This utility's scores still need their own parser/protocol identification.

Other important limits:

- A larger model context length does not change these fixed module constants automatically.
- Output consists of per-subject result JSON (including predictions and raw model outputs), summary text, and appended CSV records. `mmlupro()` returns the summary **string**, not an Evalution result dictionary.
- Results are not directly interchangeable with Evalution MMLU-Pro or lm-eval MMLU-Pro scores without matching prompts, row set, parser, generation, and fallback policy.

## lm-eval compatibility and migration

Current `tests/eval.py` evaluates through Evalution; it does not call `lm_eval.simple_evaluate()` or export the old lm-eval harness schema. Legacy model tests and metric names still appear in the tree, but names alone do not establish which engine actually ran.

`models/auto.py` retains `_hide_unsupported_quantization_config_for_eval(model)` and the compatibility alias `_hide_unsupported_quantization_config_for_lm_eval(model)`. The context manager tries Transformers' `AutoQuantizationConfig.from_dict()`. If that metadata is unsupported, it temporarily clears `config.quantization_config` and restores the original value in `finally`. It changes metadata visibility, not tensors or quantization math; it is a private helper, not blanket lm-eval support for all quantization formats/models.

Composite-model compatibility also exists in `utils/hf.py` and model definitions such as `base_qwen2_5_omni.py` for text-only tooling. That does not mean a text-only benchmark evaluates audio/vision behavior. Check [Multimodal and MoE Models](Multimodal-and-MoE-Models) and record whether the task used the composite wrapper or a text submodel.

When migrating old scripts:

1. Choose Evalution's engine and benchmark factory, or the repository helper's supported arguments.
2. Translate exact metric names rather than comparing arbitrary `acc` fields.
3. Verify chat rendering and token IDs against the old protocol.
4. Preserve few-shot examples, row order, generation cap, padding, batch size, and parser.
5. Save per-row results and execution metadata, not only the final scalar.

## How maintainers validate quantization accuracy

`tests/models/model_test.py::ModelTest` is a lifecycle and quality harness. Model-specific subclasses define source model/fixtures, quantization settings, backend, calibration policy, expected generation, and task metrics.

| Harness control | Base declaration |
|---|---|
| `EVAL_BATCH_SIZE`, `QUANT_BATCH_SIZE` | `"auto"`, `1` |
| `EVAL_SINGLE_GPU` | `True`. During evaluation, the harness resolves `device="cuda"` to `"cuda:0"` only when the checkpoint passes the single-GPU memory check and both `placement` and `device_map` are unset. |
| `LOAD_BACKEND`, `QUANT_BACKEND` | `BACKEND.MARLIN`, `BACKEND.AUTO` |
| `INPUTS_MAX_LENGTH`, `MODEL_MAX_LEN` | `2048`, `4096` |
| `DATASET_SIZE`, `DATASET_SORT` | `512`, `"desc"` |
| `BITS`, `GROUP_SIZE`, `SYM`, `DESC_ACT` | `4`, `128`, `True`, `False` |
| `APPLY_CHAT_TEMPLATE` | `False`; per-task/model overrides are important. |
| `GPTQMODEL_MODEL_TEST_MODE` | `fast` by default; accepts `fast`/`slow`; empty selects fast and `full` aliases slow. |
| `EVAL_TASKS_FAST`, `EVAL_TASKS_SLOW` | Model-specific task/baseline policies, not a universal score table. |

`evaluate_model()` delegates tasks to Evalution, supports per-task chat, suite kwargs, engine args, batch size, and path-based evaluation, and aggregates exact metric keys. Old `USE_VLLM=True` model-test routing now raises and directs evaluation to Evalution; select an appropriate Evalution engine rather than toggling that obsolete switch.

`check_results()` requires configured baselines, validates task/metric presence, resolves metric aliases, and compares relative ranges:

```math
100(1-\text{floor\_pct}) \le 100\frac{\text{observed}}{\text{expected}} \le 100(1+\text{ceil\_pct}).
```

These are **relative fractions of the baseline**, not percentage-point deltas. The harness also has a current-native-baseline fallback path; inspect the printed diffs and effective baseline before treating a passing test as proof of an unchanged frozen score.

Model-specific protocol matters. For example, `tests/models/test_llama3_2.py` explicitly enables chat templates for its instruct-model task policies; its fast and slow baselines and generation/evaluation settings differ. Fast runs are useful compatibility checks, not automatically full-model/full-protocol acceptance. Many tests reference maintainer-local model paths; provision the intended model rather than treating a missing fixture as an accuracy result.

### Recommended validation sequence

1. Establish a non-quantized baseline and compare exact tokenizer/template outputs before diagnosing quantization.
2. Run independent numerical packed-format/kernel checks for the chosen dtype and device.
3. Quantize with recorded settings and, for calibration-based methods, recorded calibration data. Weight-only quantization does not require calibration forwarding. Save and reload through the intended inference backend.
4. Check generation and a bounded task subset for gross errors.
5. Run the full acceptance task with a frozen row set/protocol and matched baseline.
6. Preserve checkpoint hashes, per-row outputs, parser results, statistical comparisons, and memory observations. Do not hide expanded weight caches or swap/OOM behavior to make a run pass.

## W4A GSM8K evidence: what the artifact does and does not prove

`docs/gptq-w4a-gsm8k-validation.json` records an **October 7, 2026** campaign at runtime commit `e088f0d2309d04fd8fca90d1c381706277dd4ac6`. Its scope explicitly says saved full-model GPTQ checkpoints, **no fresh weight quantization**. It is historical evidence, not a claim that all experimental policies remain supported by current loading code.

| Protocol item | Recorded value |
|---|---|
| Model | Llama-3.2-1B-Instruct |
| Dataset | `madrylab/gsm8k-platinum`, `main`, `test`, 1209 rows |
| Dataset fingerprint | `056daafd03ad723e` |
| Canonical rows SHA-256 | `8a0fdfe240dcc009ae774af302535ec8066db56e77bf4248957fac30faf0a593` |
| Seed / model dtype / padding | 42 / BF16 / left |
| Few-shot / rendering | Eight-shot, few-shot as multiturn, chat template enabled |
| Generation | Greedy, `max_new_tokens=256` |
| Runs | Four, 1209 rows each |
| Versions | Torch `2.11.0+cu130`, Transformers `5.17.0`, Triton `3.6.0`, Tokenicer `0.0.14`, Evalution `0.0.17`, datasets `5.0.1` |

Each activation lane has its **own same-weight W4A16 control**. The lanes are not a direct A4-versus-A8 comparison:

| Lane | W4A16 correct | Activation correct | Delta | Paired 95% interval | Recorded verdict |
|---|---:|---:|---:|---|---|
| A4, batch 8 | 502/1209 (41.5219%) | 474/1209 (39.2060%) | -2.3160 pp | [-4.7289, 0.0970] pp | `inconclusive`, budget 2.32 pp |
| A8, batch 32 | 432/1209 (35.7320%) | 438/1209 (36.2283%) | +0.4963 pp | [-1.6182, 2.6107] pp | `within_budget`, budget 2 pp |

The A4 historical point score was reproduced, but its statistical budget test remained inconclusive; “not a statistically detectable drop” is not the same as proving noninferiority. The A8 lane was within its matched-control budget. Report each lane's frozen protocol, not a combined headline implying identical controls.

The artifact additionally records weight hashes, activation policy, answer/correctness flips, exact McNemar p-values, historical-result comparisons, full-coverage dtype/transport audits, 75 passed audit tests, and artifact hashes. Its memory record includes a 2 GiB reserve, minimum observed available memory of 109,536,626,688 bytes, zero observed swap, and no increment in the recorded OOM/memory-limit counters.

The named full artifacts live under a maintainer host directory recorded in the JSON. That path is provenance, not a downloadable file included in every checkout. The checked-in JSON and explanatory notes are the portable evidence summary.

### Related tools and historical notes

| Source | Role/limits |
|---|---|
| `tests/models/w4a_quality_regression.py` | Constructs same-weight reference views, checks tokenizer/protocol alignment, evaluates full rows, compares paired per-row results, and enforces task-specific acceptance. |
| `tests/models/w4a_quality_regression.py::compare_adapted` | Distinguishes frozen/candidate controls for adapted checkpoints rather than conflating weight changes with activation policy. |
| `tests/models/w4a_dtype_audit.py` | Runtime dtype/transport audit tooling; complement with numerical kernel tests and full task evaluation. |
| `tests/models/run_w4a_gb10_safe.sh` | GB10-specific guarded campaign entry point. Use `--check-only` as the first argument to validate a command. |
| `docs/gptq-w4a-gb10.md` | Historical architecture/campaign guide with the linked evidence summary. |
| `docs/gptq-w4a-accuracy-notes.md` | Detailed experiment log, including failed recipes and unresolved/continuation work. Not every experiment is an accepted production recipe. |

From the source checkout, validate the wrapper arguments for the checkpoint-only GPTAQ experiment, then run it on GB10 with the memory guard.

```bash
tests/models/run_w4a_gb10_safe.sh --check-only tests/models/test_w4a_nvfp4_gptaq_experiment.py
GPTQMODEL_W4A_TEST_PHASE=quant-save tests/models/run_w4a_gb10_safe.sh tests/models/test_w4a_nvfp4_gptaq_experiment.py
```

`--check-only` exits before taking the lock, creating the memory scope, or running pytest. The actual experiment saves a checkpoint. The archived run has no A4 accuracy result. [GB10 wrapper](https://github.com/ModelCloud/GPTQModel/blob/334a144c1c07907892ba92c1cc473db9193d7c13/tests/models/run_w4a_gb10_safe.sh) · [Experiment notes](https://github.com/ModelCloud/GPTQModel/blob/334a144c1c07907892ba92c1cc473db9193d7c13/docs/gptq-w4a-accuracy-notes.md)

The paired tool labels full GSM8K Platinum as an acceptance task; other diagnostic tasks do not automatically become acceptance gates. Passing an operator audit, reproducing old outputs, and satisfying a statistical budget are separate statements. Historical descriptions of expanded inference-weight operands must not be generalized into current storage policy: current inference rules require weights to remain quantized between operations.

## Pitfalls and troubleshooting

- **Bad prompt versus bad quantization:** establish the dense/native baseline first; reusable tokenizer normalization lives in `gptqmodel_torch.tokenization`.
- **Calibration leakage:** do not use held-out task questions for calibration/adaptation and then present those task scores as held-out accuracy.
- **Batch/protocol mismatch:** preserve padding side, mask behavior, few-shot messages, model dtype, token limits, batch size, and prompt dates when comparing frozen artifacts.
- **Wrong metric:** distinguish free-form generated-answer accuracy, total loglikelihood choice accuracy, token-normalized accuracy, and perplexity.
- **Silent differences:** ARC chat rendering can fall back; generic suite factories do not receive every global generation flag; inspect saved prompts/results.
- **Legacy runner quirks:** MMLU-Pro still uses random fallback for unparsed answers and A-J-only extraction. Mask forwarding, CPU prompt counting, bounded zero-shot retries, and single scoring are fixed in the current source; identify the revision used for older results.
- **Memory:** bound materialized calibration/evaluation inputs, release large models/tensors between comparisons, and record OOM/swap observations. Full-corpus logits can dominate memory even for a small quantized model.
- **Test fixtures/network:** dataset downloads, gated models, optional engines, and maintainer-local paths are prerequisites, not evidence of a quantization regression when absent.

## Source files

| Path | Key responsibilities |
|---|---|
| `README.md` | Public Evalution relationship and native-engine example. |
| `tests/eval.py` | Current repository evaluator, task factories, ARC scoring, session construction, result/metric compatibility. |
| `scripts/eval_model.py` | CLI around loading and Evalution-backed evaluation. |
| `tests/test_eval.py`, `tests/test_eval_runtime.py` | Model/path evaluation smoke/regression examples. |
| `tests/test_eval_loader_args.py`, `tests/test_evalution_suite_stream_defaults.py` | Engine-argument and dataset-streaming compatibility tests. |
| `tests/models/model_test.py` | Lifecycle, evaluation configuration, expected-metric gates, current-native fallback. |
| `tests/models/test_llama3_2.py` | Concrete fast/slow task and chat-template policies. |
| `scripts/benchmark_vptq.py` | CUDA compact quality comparison and non-overlapping-window perplexity. |
| `gptqmodel/utils/data.py` | Prompt/label block packing, collator, dataset loader. |
| `gptqmodel/utils/calibration.py` | Calibration normalization, masks, trimming, concatenation, sorting, batching/previews. |
| `gptqmodel/utils/mmlupro.py` | Standalone MMLU-Pro CoT prompting, generation, extraction, result files. |
| `gptqmodel/models/auto.py`, `gptqmodel/utils/hf.py` | Quantization-metadata evaluation compatibility and composite/text-only compatibility helpers. |
| `tests/models/w4a_quality_regression.py` | Same-weight paired accuracy validation. |
| `docs/gptq-w4a-gsm8k-validation.json` | Machine-readable historical scores/protocol/audit/provenance. |
| `docs/gptq-w4a-gb10.md`, `docs/gptq-w4a-accuracy-notes.md` | Campaign explanation and experiment history. |
| `pyproject.toml`, `requirements.txt` | Evaluation/test/core dependencies and Python requirements. |

## See also

- [Loading and Inference](Loading-and-Inference)
- [Quantization Lifecycle](Quantization-Lifecycle)
- [QuantizeConfig Reference](QuantizeConfig-Reference)
- [Developer Guide](Developer-Guide)
- [Hugging Face Integration](HuggingFace-Integration)
- [Serving](Serving)
- [Multimodal and MoE Models](Multimodal-and-MoE-Models)
- [GPTQ](GPTQ)
- [VPTQ](VPTQ)
- [FP8 and NVFP4](FP8-and-NVFP4)
- [Troubleshooting and FAQ](Troubleshooting-and-FAQ)
