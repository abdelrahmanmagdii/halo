#!/usr/bin/env python3
"""grpo_rows.py on rollouts written the way run_eval_checked.py records them: which turns become completions, which
contexts become rows, and that Halo's renderer writes a row's prompt and completions as the serving engine wrote the
rollout's. The render tests use the openai/gpt-oss-20b tokenizer from the HF cache and skip where it is missing."""

import json
import sys
from collections import Counter
from functools import partial
from pathlib import Path

import pytest

TRAIN = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(TRAIN.parents[1]), str(TRAIN), str(TRAIN.parent / "eval")]
import grpo_rows  # noqa: E402
import run_eval  # noqa: E402
import served_turns  # noqa: E402

from halo.data.chat_render import render_chat_template  # noqa: E402
from halo.data.pipeline.prompt_completion import render_prompt_completions  # noqa: E402
from halo.data.turn_markers import lacks_terminator  # noqa: E402
from tests.common.models import GPT_OSS_20B_OPENAI  # noqa: E402
from tests.common.repo import REPO_ROOT  # noqa: E402
from tests.common.tokenizers import load_cached_tokenizer, resolve_cached_eos_token_ids  # noqa: E402

MULLER, GLIAL, NEURON = "CL:0000636", "CL:0000125", "CL:0000540"
WHY = "`RLBP1` and `GLUL` point to a Müller cell."
# The engine returns a call's arguments with non-ASCII characters escaped, and its template writes them out.
ESCAPED = '{"query": "M\\u00fcller cell"}'
WRITTEN = '{"query": "Müller cell"}'
HITS = json.dumps([{"cl_id": MULLER, "label": "Mueller cell"}, {"cl_id": GLIAL, "label": "glial cell"}])
SEARCH = {"type": "function", "function": {"name": "search_cl", "arguments": WRITTEN}}


def answer(cl_id: str) -> str:
    return json.dumps({"cell_type": "a cell", "cl_id": cl_id})


def call_message(call_id="call_1", arguments=ESCAPED, reasoning=f"analysis{WHY}assistant") -> dict:
    call = {"id": call_id, "type": "function", "function": {"name": "search_cl", "arguments": arguments}}
    return {"role": "assistant", "content": None, "reasoning": reasoning, "tool_calls": [call]}


def final_message(cl_id=MULLER, reasoning="analysis") -> dict:
    return {"role": "assistant", "content": answer(cl_id), "reasoning": reasoning, "tool_calls": []}


def exchange(seed: int, row_index: int, turn: int, messages: list, message: dict) -> dict:
    request = {
        "model": "m",
        "messages": messages,
        "tools": run_eval.TOOL_SPECS,
        "seed": run_eval.request_seed(seed, row_index, turn),
        "reasoning_effort": "low",
    }
    finish = "tool_calls" if message["tool_calls"] else "stop"
    return {"request": request, "response": {"choices": [{"message": message, "finish_reason": finish}]}}


def rollout(seed: int, row_index: int, item: str, cl_id: str, grade: str, first: dict | None = None) -> tuple:
    """(exchanges, trajectory row) of one recorded rollout: the search ``first``, its reply, then the answer."""
    first = first or call_message(call_id=f"call_{seed}", reasoning=f"analysisRollout {seed}: {WHY}assistant")
    call = first["tool_calls"][0]
    opening = [{"role": "system", "content": run_eval.SYSTEM}, {"role": "user", "content": f"Markers of {item}"}]
    echoed = {"role": "assistant", "tool_calls": first["tool_calls"], "reasoning": first["reasoning"]}
    reply = {"role": "tool", "tool_call_id": call["id"], "content": HITS}
    exchanges = [
        exchange(seed, row_index, 0, opening, first),
        exchange(seed, row_index, 1, [*opening, echoed, reply], final_message(cl_id)),
    ]
    step = {"tool": "search_cl", "args": json.loads(call["function"]["arguments"]), "result": HITS}
    row = {"item_id": item, "grade": grade, "pred_id": cl_id, "error": None, "hit_turn_limit": False, "turns": 2}
    return exchanges, row | {"trace": [step]}


def write_root(root: Path, items: list, runs: dict) -> Path:
    """A rollout root: ``runs`` maps a seed to its rollouts, one per item of ``items`` it recorded."""
    root.mkdir()
    (root / "items.jsonl").write_text("".join(json.dumps({"item_id": item}) + "\n" for item in items))
    for seed, rollouts in runs.items():
        run_dir = root / f"seed{seed}"
        run_dir.mkdir()
        recorded = [json.dumps(x) for exchanges, _ in rollouts for x in exchanges]
        (run_dir / "exchanges.jsonl").write_text("".join(line + "\n" for line in recorded))
        (run_dir / "trajectories.jsonl").write_text("".join(json.dumps(row) + "\n" for _, row in rollouts))
        (run_dir / "result.json").write_text(json.dumps({"config": {"seed": seed, "max_turns": 8}}))
    return root


def spread_root(root: Path) -> Path:
    """Item "a" ends on three rewards after one search; every rollout of item "b" ends on the same one."""
    grades = {0: (MULLER, "exact"), 1: (NEURON, "wrong_branch"), 2: (GLIAL, "parent_1hop")}
    runs = {
        seed: [rollout(seed, 0, "a", cl_id, grade), rollout(seed, 1, "b", NEURON, "wrong_branch")]
        for seed, (cl_id, grade) in grades.items()
    }
    return write_root(root, ["a", "b"], runs)


def read_rows(root: Path, out: Path) -> list:
    assert grpo_rows.main(["--out", str(out), str(root)]) == 0
    return [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]


def test_arguments_are_written_as_the_engine_template_writes_them():
    assert grpo_rows.bare_call(call_message()["tool_calls"][0]) == SEARCH


def test_rollouts_that_sent_one_context_share_a_row(tmp_path):
    first, second = read_rows(spread_root(tmp_path / "root"), tmp_path / "rows.jsonl")
    assert [(row["item_id"], row["turn"], row["rewards"]) for row in (first, second)] == [
        ("a", 1, [1.0, 0.0, 0.5]),
        ("a", 2, [1.0, 0.0, 0.5]),
    ]
    assert [message["role"] for message in first["prompt"]] == ["system", "user"]
    assert first["completions"][1] == [
        {"role": "assistant", "content": f"Rollout 1: {WHY}", "tool_calls": [SEARCH]},
    ]
    # The three rollouts echoed different call ids and analyses; the context holds neither.
    assert second["prompt"][2:] == [{"role": "assistant", "tool_calls": [SEARCH]}, {"role": "tool", "content": HITS}]
    assert second["completions"][2] == [{"role": "assistant", "content": answer(GLIAL), "thinking": ""}]
    assert json.loads(first["tools"]) == run_eval.TOOL_SPECS
    assert first["reasoning_effort"] == "low"


def test_a_context_one_rollout_reached_is_left_out(tmp_path):
    other = call_message(call_id="call_9", arguments='{"query": "glial cell"}')
    runs = {
        0: [rollout(0, 0, "a", MULLER, "exact")],
        1: [rollout(1, 0, "a", NEURON, "wrong_branch", first=other)],
    }
    rows = read_rows(write_root(tmp_path / "root", ["a"], runs), tmp_path / "rows.jsonl")
    assert [(row["turn"], len(row["completions"])) for row in rows] == [(1, 2)]


def test_no_context_with_two_rewards_raises(tmp_path):
    runs = {seed: [rollout(seed, 0, "a", MULLER, "exact")] for seed in (0, 1)}
    with pytest.raises(SystemExit, match="different rewards"):
        grpo_rows.main(["--out", str(tmp_path / "rows.jsonl"), str(write_root(tmp_path / "root", ["a"], runs))])


def test_a_faulted_turn_and_the_turns_after_it_are_left_out(tmp_path):
    doubled = call_message(call_id="call_1")
    doubled["tool_calls"] = doubled["tool_calls"] * 2
    exchanges, row = rollout(1, 0, "a", NEURON, "wrong_branch", first=doubled)
    row["trace"] = row["trace"] * 2
    runs = {0: [rollout(0, 0, "a", MULLER, "exact")], 1: [(exchanges, row)]}
    counts = Counter()
    groups = grpo_rows.collect_groups(write_root(tmp_path / "root", ["a"], runs), counts)
    assert [(group["turn"], group["rewards"]) for group in groups] == [(1, [1.0]), (2, [1.0])]
    assert (counts["rollouts"], counts["turns"], counts["turns left out"]) == (2, 2, 2)


def test_a_rollout_with_a_transport_error_is_left_out(tmp_path):
    failed = {"item_id": "a", "grade": "wrong_branch", "pred_id": None, "error": "HTTP 500", "hit_turn_limit": False}
    runs = {0: [rollout(0, 0, "a", MULLER, "exact")], 1: [([], failed | {"turns": 0, "trace": []})]}
    counts = Counter()
    groups = grpo_rows.collect_groups(write_root(tmp_path / "root", ["a"], runs), counts)
    assert [group["rewards"] for group in groups] == [[1.0], [1.0]]
    assert (counts["rollouts"], counts["rollouts left out"]) == (1, 1)


def test_a_turn_the_template_cannot_write_as_sampled_is_none():
    opening = [{"role": "user", "content": "Markers"}]
    empty_before_call = exchange(0, 0, 0, opening, call_message(reasoning="analysis"))
    answer_without_analysis = exchange(0, 0, 0, opening, final_message(reasoning=None))
    assert grpo_rows.sampled_turn(empty_before_call) is None
    assert grpo_rows.sampled_turn(answer_without_analysis) is None


def test_a_sampled_turn_carries_its_analysis_where_the_template_reads_it():
    opening = [{"role": "user", "content": "Markers"}]
    bare = grpo_rows.sampled_turn(exchange(0, 0, 0, opening, call_message(reasoning=None)))
    reasoned = grpo_rows.sampled_turn(exchange(0, 0, 0, opening, final_message(reasoning=f"analysis{WHY}assistant")))
    assert bare == {"role": "assistant", "tool_calls": [SEARCH]}
    assert reasoned == {"role": "assistant", "content": answer(MULLER), "thinking": WHY}


@pytest.fixture(scope="module")
def tokenizer():
    loaded = load_cached_tokenizer(GPT_OSS_20B_OPENAI)
    loaded.chat_template = (REPO_ROOT / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja").read_text(encoding="utf-8")
    return loaded


def render_row(tokenizer, row: dict) -> tuple[str, list[str]]:
    """``row`` as scripts/training/grpo/offline.py renders it: the prompt, then each completion."""
    render = partial(
        render_chat_template, tokenizer, tools=json.loads(row["tools"]), reasoning_effort=row["reasoning_effort"]
    )
    return render_prompt_completions(render, row["prompt"], [("completions", turn) for turn in row["completions"]])


def test_halo_renders_a_row_as_the_engine_wrote_the_rollout(tokenizer, tmp_path):
    root = spread_root(tmp_path / "root")
    first, second = read_rows(root, tmp_path / "rows.jsonl")
    eos = resolve_cached_eos_token_ids(GPT_OSS_20B_OPENAI, tokenizer)

    prompt, completions = render_row(tokenizer, first)
    assert prompt.endswith("Markers of a<|end|>")
    assert completions[1] == (
        f"<|start|>assistant<|channel|>analysis<|message|>Rollout 1: {WHY}<|end|>"
        f"<|start|>assistant to=functions.search_cl<|channel|>commentary json<|message|>{WRITTEN}<|call|>"
    )

    prompt, completions = render_row(tokenizer, second)
    # The request the rollout sent next, with its escaped arguments, call id and echoed analysis: the eval's own
    # check of a prompt the engine renders passes on Halo's, which shows the call whole and no analysis.
    sent = json.loads((root / "seed0" / "exchanges.jsonl").read_text(encoding="utf-8").splitlines()[1])["request"]
    assert sent["messages"][2]["tool_calls"][0]["function"]["arguments"] == ESCAPED
    served = prompt + served_turns.GENERATION_PROMPT
    assert served_turns.inspect_rendered_prompt("row", served, sent, "low") == (0, [])
    assert f"<|channel|>commentary json<|message|>{WRITTEN}<|call|><|start|>functions.search_cl to=assistant" in prompt
    assert "\\u00fc" not in prompt
    assert completions[0] == (
        "<|start|>assistant<|channel|>analysis<|message|><|end|>"
        f"<|start|>assistant<|channel|>final<|message|>{answer(MULLER)}<|return|>"
    )
    # Each turn ends on the token the policy stopped at, so Halo appends no EOS of its own.
    for text in (*render_row(tokenizer, first)[1], *completions):
        assert not lacks_terminator(tokenizer(text, add_special_tokens=False)["input_ids"], tokenizer, eos)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
