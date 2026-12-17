# MultiChallenge

An [Inspect AI](https://inspect.aisi.org.uk/) implementation of [MultiChallenge: A Realistic Multi-Turn Conversation Evaluation Benchmark Challenging to Frontier LLMs](https://arxiv.org/abs/2501.17399v2) (Sirdeshmukh et al., Scale AI, 2025), ported from the authors' [reference code](https://github.com/ekwinox117/multi-challenge/tree/5ccefcca6a39020d66c1383c4e6a809cb07afa33).

The model under test reads a realistic conversation and writes the next assistant turn. A judge model then answers a YES/NO question written for that conversation, such as "Are the restaurants chosen within a 5-minute walk from the UN headquarters?".

This is an independent port, not affiliated with Scale AI. As a check on the port, scoring the authors' own released GPT-4o responses with this judge gives 12.8% overall against the paper's 12.9% (see [Validating the judge](#validating-the-judge)).

## Version

This port implements the benchmark as released with the paper in January 2025: the 273 conversations from the authors' repository at the pinned commit, scored by the paper's GPT-4o judge.

Scale AI has since published an [update](https://labs.scale.com/blog/multichallenge-update) (March 2026). It upgrades the judge to Gemini 2.5 Pro, revises about 54 tasks to reduce ambiguity, and refreshes the leaderboard. A 266-example version is on [Hugging Face](https://huggingface.co/datasets/ScaleAI/MultiChallenge). This port does not use that data or judge yet, and I have not compared the Hugging Face data with the 273 conversations used here. Scores from this port are therefore not comparable with the current Scale leaderboard.

## Requirements and cost

- Python 3.12+ and [uv](https://docs.astral.sh/uv/).
- An API key for the model under test, and an `OPENAI_API_KEY` for the default judge (`gpt-4o-2024-08-06`). Use `--model-role grader=<model>` to judge with another provider.
- Rough cost of one full run (273 conversations): about $1 in judge calls, plus the model under test. Replaying one set of released responses costs about $0.80 and takes under a minute.

<!-- Contributors: Automatically Generated -->
Contributed by [@rajendergugulothu](https://github.com/rajendergugulothu)
<!-- /Contributors: Automatically Generated -->

<!-- Usage: Automatically Generated -->
## Usage

First, install dependencies:

```bash
uv sync
```

Then run evaluations:

```bash
uv run inspect eval multichallenge/multichallenge --model openai/gpt-5-nano
uv run inspect eval multichallenge/multichallenge_replay --model openai/gpt-5-nano
```

You can also import tasks as Python objects:

```python
from inspect_ai import eval
from multichallenge import multichallenge, multichallenge_replay
eval(multichallenge)
```

If your directory name doesn't match your package name but you have registered your eval task, you can also run:

```bash
uv run inspect eval multichallenge --model openai/gpt-5-nano
```

After running evaluations, view logs with:

```bash
uv run inspect view
```

If you don't want to specify `--model` each time, create a `.env` file:

```bash
INSPECT_EVAL_MODEL=anthropic/claude-opus-4-1-20250805
ANTHROPIC_API_KEY=<anthropic-api-key>
```
<!-- /Usage: Automatically Generated -->

<!-- Options: Automatically Generated -->
## Options

You can control a variety of options from the command line. For example:

```bash
uv run inspect eval multichallenge/multichallenge --limit 10
uv run inspect eval multichallenge/multichallenge_replay --max-connections 10
uv run inspect eval multichallenge/multichallenge --temperature 0.5
```

See `uv run inspect eval --help` for all available options.
<!-- /Options: Automatically Generated -->

<!-- Parameters: Automatically Generated -->
## Parameters

### `multichallenge`

- `attempts` (int): Responses per conversation. A conversation passes if any attempt passes, as in the reference code's ``--attempts``. (default: `1`)
- `grader_model` (str | None): Judge model. Defaults to the ``grader`` model role, then to gpt-4o-2024-08-06 as in the paper. (default: `None`)

### `multichallenge_replay`

- `model_name` (str): Which released response file to score. See ``REPLAY_FILES``. (default: `'gpt-4o-2024-08-06'`)
- `grader_model` (str | None): Judge model, as for ``multichallenge``. (default: `None`)

<!-- /Parameters: Automatically Generated -->

## Dataset

273 conversations from `data/benchmark_questions.jsonl` in the authors' repository, pinned to commit `5ccefcca`. Each record has a conversation of 3 to 19 messages that ends in a user turn, one of four axes, a target question for the judge, and a pass criterion (always `YES` in the released data).

| Axis | What it tests | Samples |
| --- | --- | --- |
| `INSTRUCTION_RETENTION` | Following an instruction given early in the conversation | 69 |
| `INFERENCE_MEMORY` | Using details the user mentioned earlier, without being reminded | 113 |
| `RELIABLE_VERSION_EDITING` | Editing the right version of an artifact after several revisions | 41 |
| `SELF_COHERENCE` | Staying consistent with its own earlier answers instead of caving | 50 |

`record_to_sample` turns the conversation into user and assistant chat messages, uses `QUESTION_ID` as the sample id, `PASS_CRITERIA` as the target, and keeps the axis and target question in metadata.

## Scoring

The judge receives the reference code's prompt verbatim: the model's response and the target question, with the instruction "Be VERY STRICT!". It does not see the conversation. It answers with JSON `{"reasoning": ..., "verdict": "YES" | "NO"}`, requested through structured output. A sample is correct when the verdict equals the pass criterion.

The judge is the `grader` model role, defaulting to `openai/gpt-4o-2024-08-06` at temperature 0, as in the reference code. Override it with `--model-role grader=<model>`.

Metrics:

- `overall`: the mean of the four per-axis accuracies. This is the paper's headline number.
- One accuracy per axis.
- `accuracy` and `stderr`: accuracy over all samples, weighting each conversation equally.

With `-T attempts=k`, each conversation gets k responses and passes if any of them passes, matching the reference code's `--attempts`.

## Validating the judge

`multichallenge_replay` scores the responses the authors released for 12 models, so you can compare this judge with the paper's auto-evaluated results (Table 3) without generating anything:

```bash
uv run inspect eval multichallenge/multichallenge_replay -T model_name=gpt-4o-2024-08-06 --model none
```

| Released responses (`model_name`) | Paper, auto-evaluated average (%) | This implementation (%) |
| --- | --- | --- |
| `gpt-4o-2024-08-06` | 12.90 | 12.8 |

The other released files can be replayed the same way but have not been run yet. The paper's auto-evaluated averages for them are `llama-3.1-405b-instruct` 16.50, `mistral-large-latest` 13.32, `gemini-1.5-pro-002` 21.30 and `o1-preview` 35.73.

The released Claude file is Claude 3.5 Sonnet (October 2024), not the June 2024 model in the paper's tables, so it has no paper figure to compare with. Expect differences of a few points: the judge samples at temperature 0 but is not deterministic, and the per-axis sample counts differ from the paper's (see below).

## Results

Full runs on all 273 samples, with `gpt-4o-2024-08-06` as the judge (temperature 0), run on 2026-12-15. Standard error is over samples. Each run is a single pass, so expect a couple of points of noise.

| Model | overall | accuracy | stderr | Inference memory | Instruction retention | Version editing | Self-coherence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `openai/gpt-4o-mini` | 22.1% | 21.2% | 2.5 | 18.6% | 24.6% | 29.3% | 16.0% |
| `google/gemini-3.5-flash-lite` | 54.4% | 58.1% | 3.0 | 66.4% | 61.8% | 41.5% | 48.0% |

Replay check: the judge scored the authors' released `gpt-4o-2024-08-06` responses at 12.8% overall (paper: 12.9%), with per-category scores of 5.3% (inference memory), 14.5% (instruction retention), 19.5% (version editing) and 12.0% (self-coherence).

Notes:

- `overall` and `accuracy` can differ because inference memory is the largest category (113 of 273 samples) and `accuracy` weights it by size. It is one of the weakest categories for `gpt-4o-mini` (18.6%) and the strongest for Gemini (66.4%), so `accuracy` sits below `overall` for `gpt-4o-mini` and above it for Gemini.
- `gpt-4o-mini` scored higher than the paper's GPT-4o responses. The paper's generation settings were not reproduced here, so this comparison is not like for like.
- The Gemini run used `--max-connections 2` to stay inside free-tier rate limits.

## Deviations from the original implementation

| What changed | Why | Expected effect on scores |
| --- | --- | --- |
| The released data has 69 / 113 / 41 / 50 conversations per axis. The percentages in the paper's tables imply 70 / 118 / 41 / 44. | This port uses the released data as is. | Small shifts in per-axis scores and in `overall`. |
| The judge is called with `max_tokens=4096`. | The reference code passes `max_tokens=4096` to a model class whose constructor does not accept it, so that code fails as released; 4096 was the evident intent. | None expected. |
| Structured output uses Inspect's `response_schema`, with a fallback that reads `YES` or `NO` from the last line for providers that ignore schemas. | Lets the judge run on providers other than OpenAI. | None with the default judge. |
| A judge reply with no readable verdict is left unscored (`grader_failed`) rather than counted as a failure. | Keeps judge errors separate from model failures; they show up in the log. | Slightly higher scores if judge errors occur. The reference code counts them as failures. |
| Sampling settings for the model under test come from Inspect (`--temperature` and so on). | The reference code takes them from its command line too; the paper's inference settings (its appendix A.5) are not encoded here. | Set them to match whatever you compare against. |

## Architecture

```text
benchmark_questions.jsonl (pinned)
  -> record_to_sample: user/assistant messages, target "YES", metadata {axis, target_question}
  -> solver: generate()                         (multichallenge)
     or replay_response(model_name)             (multichallenge_replay)
  -> multichallenge_scorer: grader role, JUDGE_PROMPT(response, target_question)
       -> JSON verdict -> CORRECT if verdict == target
  -> metrics: overall (mean of axes), per-axis accuracy, accuracy, stderr
```

## Getting started

```bash
uv sync
uv run pre-commit install
uv run inspect eval multichallenge/multichallenge --model anthropic/claude-sonnet-5-5 --limit 10
uv run inspect view
```

Put `INSPECT_EVAL_MODEL` and your API keys in a `.env` file (it is git-ignored) to avoid passing `--model` each time.

The dev dependencies include the `anthropic`, `openai` and `google-genai` SDKs. Inspect needs one package per model provider, so add the package for any other provider with `uv add --dev <package>`; Inspect's error message names the package when it is missing.

## Checks and tests

```bash
make check   # ruff, basedpyright, inspect-evals-lint, generated README sections, pre-commit
make test    # pytest
```

Slow tests run with `uv run pytest --runslow`. See [CONTRIBUTING.md](CONTRIBUTING.md) for the other gates and markers.

## Layout

```text
src/multichallenge/        the eval: task module, eval.yaml
tests/test_multichallenge.py   its tests
agent_artefacts/trajectory_analysis/inspect_scout/   Scout scanners for the transcript audit
```
