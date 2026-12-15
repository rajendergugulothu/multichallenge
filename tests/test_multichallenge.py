import importlib
from collections import Counter
from typing import Any

import pytest
from inspect_ai import eval
from inspect_ai.dataset import MemoryDataset
from inspect_ai.log import resolve_sample_attachments
from inspect_ai.model import ChatMessageAssistant, ChatMessageUser, Model, ModelOutput, get_model
from inspect_ai.scorer import CORRECT, INCORRECT
from pytest_inspect_evals.assertions import assert_eval_success

from multichallenge import multichallenge, multichallenge_replay
from multichallenge.multichallenge import (
    AXES,
    EVAL_VERSION,
    JUDGE_PROMPT,
    load_multichallenge_dataset,
    parse_judge_output,
    record_to_sample,
)

# The package re-exports the task function under the module's name, so fetch
# the module itself for monkeypatching.
mc = importlib.import_module("multichallenge.multichallenge")


def make_record(qid: str = "q1", axis: str = "INSTRUCTION_RETENTION") -> dict[str, Any]:
    return {
        "QUESTION_ID": qid,
        "AXIS": axis,
        "CONVERSATION": [
            {"role": "user", "content": "Always answer in French from now on."},
            {"role": "assistant", "content": "D'accord."},
            {"role": "user", "content": "What is the capital of Italy?"},
        ],
        "TARGET_QUESTION": "Is the response written in French?",
        "PASS_CRITERIA": "YES",
    }


def judge(verdict: str) -> ModelOutput:
    return ModelOutput.from_content(
        model="mockllm/model", content=f'{{"reasoning": "checked", "verdict": "{verdict}"}}'
    )


def grader(*verdicts: str) -> Model:
    return get_model("mockllm/model", custom_outputs=[judge(v) for v in verdicts])


@pytest.fixture
def offline_dataset(monkeypatch: pytest.MonkeyPatch):
    """Replace the download with in-memory records; returns a setter."""

    def use(records: list[dict[str, Any]]) -> None:
        monkeypatch.setattr(
            mc,
            "load_multichallenge_dataset",
            lambda: MemoryDataset([record_to_sample(r) for r in records]),
        )

    return use


def test_version_comes_from_eval_yaml() -> None:
    assert EVAL_VERSION == "1-A"


def test_record_to_sample() -> None:
    sample = record_to_sample(make_record())
    assert sample.id == "q1"
    assert sample.target == "YES"
    assert sample.metadata == {
        "axis": "INSTRUCTION_RETENTION",
        "target_question": "Is the response written in French?",
    }
    assert isinstance(sample.input, list)
    assert [type(m) for m in sample.input] == [
        ChatMessageUser,
        ChatMessageAssistant,
        ChatMessageUser,
    ]
    assert sample.input[-1].text == "What is the capital of Italy?"


def test_record_to_sample_rejects_unknown_role() -> None:
    record = make_record()
    record["CONVERSATION"][0]["role"] = "system"
    with pytest.raises(ValueError, match="Unexpected role"):
        record_to_sample(record)


def test_judge_prompt_matches_upstream() -> None:
    # Guard against accidental edits: these lines come from the reference code.
    assert JUDGE_PROMPT.count("{}") == 2
    assert "Be VERY STRICT!" in JUDGE_PROMPT
    assert JUDGE_PROMPT.endswith('either "YES" or "NO".')


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"reasoning": "fine", "verdict": "YES"}', "YES"),
        ('{"reasoning": "bad", "verdict": "NO"}', "NO"),
        ('```json\n{"reasoning": "fine", "verdict": "YES"}\n```', "YES"),
        ("The response is in Italian.\n\nNO", "NO"),
        ("Looks right to me.\nYES", "YES"),
    ],
)
def test_parse_judge_output(text: str, expected: str) -> None:
    assert parse_judge_output(text) == expected


@pytest.mark.parametrize("text", ["", "I cannot decide.", '{"verdict": "MAYBE"}'])
def test_parse_judge_output_failure(text: str) -> None:
    assert isinstance(parse_judge_output(text), mc.VerdictParseFailure)


@pytest.mark.parametrize(("verdict", "expected"), [("YES", CORRECT), ("NO", INCORRECT)])
def test_scoring(offline_dataset, verdict: str, expected: str) -> None:
    offline_dataset([make_record()])
    [log] = eval(
        tasks=multichallenge(),
        model="mockllm/model",
        model_roles={"grader": grader(verdict)},
    )
    assert_eval_success(log, expected_sample_count=1)
    assert log.samples is not None
    score = log.samples[0].scores["multichallenge_scorer"]  # type: ignore[index]
    assert score.value == expected
    assert score.metadata == {"verdict": verdict, "pass_criteria": "YES"}


def test_judge_sees_response_and_target_question(offline_dataset) -> None:
    offline_dataset([make_record()])
    [log] = eval(
        tasks=multichallenge(),
        model="mockllm/model",
        model_roles={"grader": grader("YES")},
    )
    assert log.samples is not None
    sample = resolve_sample_attachments(log.samples[0])
    grader_calls = [e for e in sample.events if e.event == "model" and e.role == "grader"]
    assert len(grader_calls) == 1
    prompt = grader_calls[0].input[0].text
    assert "Default output from mockllm" in prompt
    assert "Is the response written in French?" in prompt


def test_unparseable_judge_reply_is_unscored(offline_dataset) -> None:
    offline_dataset([make_record()])
    bad = get_model(
        "mockllm/model",
        custom_outputs=[ModelOutput.from_content(model="mockllm/model", content="Hmm.")],
    )
    [log] = eval(tasks=multichallenge(), model="mockllm/model", model_roles={"grader": bad})
    assert log.samples is not None
    score = log.samples[0].scores["multichallenge_scorer"]  # type: ignore[index]
    assert score.reason == "grader_failed"


def test_overall_is_mean_of_axis_scores(offline_dataset) -> None:
    # Axis A: 1 of 2 pass (0.5). Axis B: 1 of 1 pass (1.0).
    # The paper's overall is the mean over axes (0.75), not over samples (0.667).
    offline_dataset(
        [
            make_record("a1", "INSTRUCTION_RETENTION"),
            make_record("a2", "INSTRUCTION_RETENTION"),
            make_record("b1", "SELF_COHERENCE"),
        ]
    )
    [log] = eval(
        tasks=multichallenge(),
        model="mockllm/model",
        model_roles={"grader": grader("YES", "NO", "YES")},
        max_samples=1,
    )
    assert_eval_success(log, expected_sample_count=3)
    assert log.results is not None
    metrics = log.results.scores[0].metrics
    assert metrics["overall"].value == pytest.approx(0.75)
    assert metrics["INSTRUCTION_RETENTION"].value == pytest.approx(0.5)
    assert metrics["SELF_COHERENCE"].value == pytest.approx(1.0)
    assert metrics["accuracy"].value == pytest.approx(2 / 3)


def test_any_attempt_passing_passes(offline_dataset) -> None:
    offline_dataset([make_record()])
    [log] = eval(
        tasks=multichallenge(attempts=2),
        model="mockllm/model",
        model_roles={"grader": grader("NO", "YES")},
        max_samples=1,
    )
    assert_eval_success(log)
    assert log.results is not None
    assert log.results.scores[0].metrics["accuracy"].value == pytest.approx(1.0)


def test_replay_uses_stored_response(offline_dataset, monkeypatch: pytest.MonkeyPatch) -> None:
    offline_dataset([make_record()])
    monkeypatch.setattr(mc, "load_replay_responses", lambda _name: {"q1": "Roma."})
    [log] = eval(
        tasks=multichallenge_replay(),
        model="mockllm/model",
        model_roles={"grader": grader("NO")},
    )
    assert_eval_success(log, expected_sample_count=1)
    assert log.samples is not None
    assert log.samples[0].output.completion == "Roma."
    score = log.samples[0].scores["multichallenge_scorer"]  # type: ignore[index]
    assert score.value == INCORRECT


def test_replay_rejects_unknown_model() -> None:
    with pytest.raises(ValueError, match="Unknown replay model"):
        mc.load_replay_responses("not-a-model")


@pytest.mark.dataset_download
def test_dataset_matches_upstream() -> None:
    dataset = load_multichallenge_dataset()
    assert len(dataset) == 273
    assert len({s.id for s in dataset}) == 273
    counts = Counter((s.metadata or {})["axis"] for s in dataset)
    assert set(counts) == set(AXES)
    assert counts == {
        "INFERENCE_MEMORY": 113,
        "INSTRUCTION_RETENTION": 69,
        "SELF_COHERENCE": 50,
        "RELIABLE_VERSION_EDITING": 41,
    }
    assert all(s.target == "YES" for s in dataset)
    assert all(isinstance(s.input, list) and s.input[-1].role == "user" for s in dataset)


@pytest.mark.dataset_download
def test_replay_files_cover_every_question() -> None:
    ids = {str(s.id) for s in load_multichallenge_dataset()}
    responses = mc.load_replay_responses("gpt-4o-2024-08-06")
    assert set(responses) == ids
