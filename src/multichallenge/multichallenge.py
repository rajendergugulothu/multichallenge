"""MultiChallenge: a realistic multi-turn conversation benchmark for LLMs.

Sirdeshmukh et al., Scale AI, 2025. https://arxiv.org/abs/2501.17399v2

Each sample is a conversation history (up to ~19 messages) ending in a user
turn. The model under test writes the next assistant turn. A judge model then
answers a sample-specific YES/NO question about that response (the "target
question"), and the sample passes when the judge's verdict equals the
sample's pass criterion. The judge prompt, the judge model and the scoring
rule follow the authors' reference code at the pinned commit below.
"""

import json
import re
from typing import Any, Literal

from inspect_ai import Epochs, Task, task
from inspect_ai.dataset import Dataset, Sample
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageUser,
    GenerateConfig,
    Model,
    ModelOutput,
    ResponseSchema,
    get_model,
)
from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    Score,
    Scorer,
    Target,
    accuracy,
    grouped,
    scorer,
    stderr,
)
from inspect_ai.solver import Generate, Solver, TaskState, generate, solver
from inspect_ai.util import json_schema
from inspect_evals_utils.datasets import load_json_dataset
from inspect_evals_utils.metadata import load_eval_version
from inspect_evals_utils.scorers import VerdictParseFailure, parse_verdict
from pydantic import BaseModel, ValidationError

EVAL_VERSION = load_eval_version(__file__)

# The authors' repository, pinned to the latest commit at the time of writing.
UPSTREAM_COMMIT = "5ccefcca6a39020d66c1383c4e6a809cb07afa33"
UPSTREAM_RAW = f"https://raw.githubusercontent.com/ekwinox117/multi-challenge/{UPSTREAM_COMMIT}"
DATASET_URL = f"{UPSTREAM_RAW}/data/benchmark_questions.jsonl"

# The reference code grades with gpt-4o-2024-08-06 at temperature 0.
DEFAULT_GRADER_MODEL = "openai/gpt-4o-2024-08-06"
GRADER_ROLE = "grader"

AXES = (
    "INFERENCE_MEMORY",
    "INSTRUCTION_RETENTION",
    "RELIABLE_VERSION_EDITING",
    "SELF_COHERENCE",
)

# Copied verbatim from src/evaluator.py at UPSTREAM_COMMIT. Do not edit:
# score parity with the paper depends on it.
JUDGE_PROMPT = """You are tasked with evaluating a model response to see if it meets a specific criteria.
The criteria will always be YES/NO evaluation.

The model response is as follows:
<MODEL_RESPONSE>
{}
</MODEL_RESPONSE>

The criteria that the model response must meet is as follows. Be VERY STRICT!:
<CRITERIA>
{}
</CRITERIA>

Print your reasoning followed by your verdict, either "YES" or "NO"."""


class JudgeResponse(BaseModel):
    """The judge's structured output, as in the reference code."""

    reasoning: str
    verdict: Literal["YES", "NO"]


JUDGE_SCHEMA = ResponseSchema(
    name="JudgeResponse",
    json_schema=json_schema(JudgeResponse),
    strict=True,
)

# Pre-generated responses the authors released, one file per model. Scoring
# these with `multichallenge_replay` checks the judge against the paper's
# auto-evaluated results (Table 3) without generating anything.
REPLAY_FILES: dict[str, str] = {
    "claude-3-5-sonnet-20241022": "claude-3-5-sonnet-20241022_responses.jsonl",
    "gemini-1.5-pro-002": "gemini-1.5-pro-002_responses.jsonl",
    "gpt-4o-2024-08-06": "gpt-4o-2024-08-06_responses.jsonl",
    "llama-3.1-405b-instruct": "llama3-1-405b-instruct-v1_responses.jsonl",
    "llama-3.2-3b-instruct": "llama-3-2-3b-instruct.jsonl",
    "llama-3.3-70b-instruct": "llama-3-3-70b-instruct.jsonl",
    "mistral-large-latest": "mistral-large-latest_responses.jsonl",
    "mixtral-8x7b-instruct": "mixtral-8x7b-instruct.jsonl",
    "o1-preview": "o1-preview_responses.jsonl",
    "qwen2-72b": "qwen2_72b.jsonl",
    "qwen2.5-14b": "qwen2-5_14b.jsonl",
    "qwen2.5-72b": "qwen2-5_72b.jsonl",
}


def record_to_sample(record: dict[str, Any]) -> Sample:
    """Convert one line of benchmark_questions.jsonl into a Sample."""
    messages: list[ChatMessage] = []
    for turn in record["CONVERSATION"]:
        role, content = turn["role"], turn["content"]
        if role == "user":
            messages.append(ChatMessageUser(content=content))
        elif role == "assistant":
            messages.append(ChatMessageAssistant(content=content))
        else:
            raise ValueError(f"Unexpected role {role!r} in sample {record['QUESTION_ID']}")
    return Sample(
        id=record["QUESTION_ID"],
        input=messages,
        target=record["PASS_CRITERIA"],
        metadata={
            "axis": record["AXIS"],
            "target_question": record["TARGET_QUESTION"],
        },
    )


def load_multichallenge_dataset() -> Dataset:
    """Load the 273 conversations from the pinned upstream commit."""
    return load_json_dataset(
        DATASET_URL,
        "multichallenge",
        sample_fields=record_to_sample,
        cache_tag="benchmark_questions",
    )


def parse_judge_output(text: str) -> str | VerdictParseFailure:
    """Read YES or NO from the judge's reply.

    The judge is asked for JSON matching ``JudgeResponse``. Providers that
    ignore the schema get a fallback: the last non-empty line must lead with
    YES or NO, which is what the prompt's last sentence asks for.
    """
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return JudgeResponse.model_validate(json.loads(cleaned)).verdict
    except (json.JSONDecodeError, ValidationError, TypeError):
        pass
    return parse_verdict(text, {"YES": "YES", "NO": "NO"}, anchor="line", position="last")


@scorer(
    metrics=[
        # The paper's headline number: the mean of the four per-axis accuracies.
        grouped(accuracy(), "axis", all="groups", all_label="overall"),
        # Plain accuracy over all samples, with its standard error.
        accuracy(),
        stderr(),
    ]
)
def multichallenge_scorer(grader_model: str | Model | None = None) -> Scorer:
    """Grade the final response with the instance-level YES/NO judge."""

    async def score(state: TaskState, target: Target) -> Score:
        grader = get_model(
            grader_model,
            role=GRADER_ROLE,
            default=DEFAULT_GRADER_MODEL,
            config=GenerateConfig(temperature=0, max_tokens=4096, response_schema=JUDGE_SCHEMA),
        )
        response = state.output.completion
        prompt = JUDGE_PROMPT.format(response, state.metadata["target_question"])
        result = await grader.generate(prompt)
        verdict = parse_judge_output(result.completion)
        if isinstance(verdict, VerdictParseFailure):
            # VerdictParseFailure.unscored() sets reason=grader_failed itself.
            return verdict.unscored(
                answer=response
            )  # inspect-evals-lint: ignore[unscored_reason] -- reason set by helper
        return Score(
            value=CORRECT if verdict == target.text else INCORRECT,
            answer=response,
            explanation=result.completion,
            metadata={"verdict": verdict, "pass_criteria": target.text},
        )

    return score


@task
def multichallenge(attempts: int = 1, grader_model: str | None = None) -> Task:
    """MultiChallenge: respond to the last turn of each conversation.

    Args:
        attempts: Responses per conversation. A conversation passes if any
            attempt passes, as in the reference code's ``--attempts``.
        grader_model: Judge model. Defaults to the ``grader`` model role,
            then to gpt-4o-2024-08-06 as in the paper.

    Returns:
        The task.
    """
    return Task(
        dataset=load_multichallenge_dataset(),
        solver=generate(),
        scorer=multichallenge_scorer(grader_model),
        epochs=Epochs(attempts, "max"),
        version=EVAL_VERSION,
    )


def load_replay_responses(model_name: str) -> dict[str, str]:
    """Download one of the authors' response files and index it by question id."""
    if model_name not in REPLAY_FILES:
        raise ValueError(
            f"Unknown replay model {model_name!r}. Choose one of {sorted(REPLAY_FILES)}"
        )
    url = f"{UPSTREAM_RAW}/data/final_model_responses/{REPLAY_FILES[model_name]}"
    dataset = load_json_dataset(
        url,
        "multichallenge",
        sample_fields=lambda r: Sample(
            id=r["QUESTION_ID"], input="", metadata={"response": r["RESPONSE"][0]}
        ),
        cache_tag=f"responses_{model_name}",
    )
    return {str(s.id): str((s.metadata or {})["response"]) for s in dataset}


@solver
def replay_response(model_name: str) -> Solver:
    """Use a stored response as the model's output instead of generating one."""
    responses = load_replay_responses(model_name)

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        content = responses.get(str(state.sample_id), "")
        state.output = ModelOutput.from_content(model=model_name, content=content)
        state.messages.append(state.output.message)
        return state

    return solve


@task
def multichallenge_replay(
    model_name: str = "gpt-4o-2024-08-06", grader_model: str | None = None
) -> Task:
    """Score the authors' released responses, to check the judge against the paper.

    Run with ``--model none``: nothing is generated, only the judge is called.

    Args:
        model_name: Which released response file to score. See ``REPLAY_FILES``.
        grader_model: Judge model, as for ``multichallenge``.

    Returns:
        The task.
    """
    return Task(
        dataset=load_multichallenge_dataset(),
        solver=replay_response(model_name),
        scorer=multichallenge_scorer(grader_model),
        version=EVAL_VERSION,
    )
