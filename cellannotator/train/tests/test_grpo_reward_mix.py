#!/usr/bin/env python3
"""grpo_reward_mix.py: what a score does to a reward, that it never reorders two reward levels of the pool, and that
a record made for another completion or on other text is refused."""

import sys
from pathlib import Path

import pytest

TRAIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRAIN))
import grpo_reward_mix  # noqa: E402

ROW = {
    "item_id": "item-1",
    "turn": 1,
    "prompt": [{"role": "user", "content": "Cluster from human blood."}],
    "completions": [
        [{"role": "assistant", "content": "first"}],
        [{"role": "assistant", "content": "second"}],
        [{"role": "assistant", "content": "third"}],
    ],
    "rewards": [1.0, 0.5, 0.0],
}


def record(index: int, score: float | None, row: dict = ROW, row_index: int = 0) -> dict:
    return {
        "row": row_index,
        "completion": index,
        "fingerprint": grpo_reward_mix.fingerprint(row, index),
        "score": score,
    }


def test_a_score_scales_a_reward_between_the_floor_and_itself():
    mixed = grpo_reward_mix.mix_rows([ROW], [record(0, 0.0), record(1, 2 / 3), record(2, 0.0)], floor=0.85)
    assert mixed[0]["rewards"] == pytest.approx([0.85, 0.5 * 0.95, 0.0])
    untouched = grpo_reward_mix.mix_rows([ROW], [record(index, 1.0) for index in range(3)], floor=0.85)
    assert untouched[0]["rewards"] == ROW["rewards"]


def test_the_default_floor_keeps_a_full_grade_above_a_half_grade():
    flagged_full = grpo_reward_mix.mixed_reward(1.0, 0.0, grpo_reward_mix.FLOOR)
    clean_half = grpo_reward_mix.mixed_reward(0.5, 1.0, grpo_reward_mix.FLOOR)
    assert flagged_full > clean_half


def test_a_row_keeps_its_other_fields_and_the_input_is_not_changed():
    mixed = grpo_reward_mix.mix_rows([ROW], [record(index, 0.0) for index in range(3)], floor=0.5)
    assert {key: value for key, value in mixed[0].items() if key != "rewards"} == {
        key: value for key, value in ROW.items() if key != "rewards"
    }
    assert ROW["rewards"] == [1.0, 0.5, 0.0]


def test_a_completion_without_a_scored_record_is_refused():
    with pytest.raises(ValueError, match="completion 2 has no scored record"):
        grpo_reward_mix.mix_rows([ROW], [record(0, 1.0), record(1, 1.0), record(2, None)], floor=0.85)


def test_a_record_made_on_other_text_is_refused():
    other = {**ROW, "completions": [[{"role": "assistant", "content": "something else"}], *ROW["completions"][1:]]}
    records = [record(0, 1.0, row=other), record(1, 1.0), record(2, 1.0)]
    with pytest.raises(ValueError, match="completion 0 was made on other text"):
        grpo_reward_mix.mix_rows([ROW], records, floor=0.85)


def test_a_later_scored_record_replaces_an_earlier_one_and_a_failed_one_does_not():
    records = [record(0, 0.0), record(0, 1.0), record(0, None), record(1, 1.0), record(2, 1.0)]
    assert grpo_reward_mix.scored_records(records)[(0, 0)]["score"] == 1.0
    assert grpo_reward_mix.mix_rows([ROW], records, floor=0.85)[0]["rewards"] == ROW["rewards"]


def test_a_floor_outside_zero_to_one_is_refused():
    with pytest.raises(ValueError, match="floor must be between 0 and 1"):
        grpo_reward_mix.mix_rows([ROW], [record(index, 1.0) for index in range(3)], floor=1.5)
