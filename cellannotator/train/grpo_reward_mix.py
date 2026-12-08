#!/usr/bin/env python
"""Offline GRPO rows with a second score mixed into their rewards: each reward is multiplied by
floor + (1 - floor) * score, so a score of 1 leaves it as it was and a score of 0 scales it to the floor. A reward of
zero stays zero. Python standard library only.

    python cellannotator/train/grpo_reward_mix.py --rows rows.jsonl --records records.jsonl --out mixed.jsonl

A record is one line of whitecircle_verdicts.py's output: the row and completion it scored, and its score.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

FLOOR = 0.85


def read_jsonl(path: str | Path) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def fingerprint(row: dict, index: int) -> str:
    """Names the text a verdict was given on: a row's prompt and one of its completions."""
    text = json.dumps([row["prompt"], row["completions"][index]], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def scored_records(records: list[dict]) -> dict[tuple[int, int], dict]:
    """The last record with a score for each (row, completion); a later line replaces an earlier one."""
    return {(record["row"], record["completion"]): record for record in records if record["score"] is not None}


def mixed_reward(reward: float, score: float, floor: float) -> float:
    return reward * (floor + (1.0 - floor) * score)


def mix_rows(rows: list[dict], records: list[dict], floor: float) -> list[dict]:
    """Each row with its rewards scaled by its completions' scores. Raises when a completion has no scored record, or
    when its record was made on other text."""
    if not 0.0 <= floor <= 1.0:
        raise ValueError(f"floor must be between 0 and 1, got {floor}")
    by_place = scored_records(records)
    mixed = []
    for row_index, row in enumerate(rows):
        rewards = []
        for index, reward in enumerate(row["rewards"]):
            record = by_place.get((row_index, index))
            if record is None:
                raise ValueError(f"row {row_index}, completion {index} has no scored record")
            if record["fingerprint"] != fingerprint(row, index):
                raise ValueError(f"the record of row {row_index}, completion {index} was made on other text")
            rewards.append(mixed_reward(reward, record["score"], floor))
        mixed.append({**row, "rewards": rewards})
    return mixed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rows", required=True, help="offline GRPO rows with their rewards")
    parser.add_argument("--records", required=True, help="one scored record per completion of the rows")
    parser.add_argument("--out", required=True, help="the rows written with the mixed rewards")
    parser.add_argument("--floor", type=float, default=FLOOR, help="what a score of 0 scales a reward to")
    args = parser.parse_args()
    rows, records = read_jsonl(args.rows), read_jsonl(args.records)
    mixed = mix_rows(rows, records, args.floor)
    Path(args.out).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in mixed), encoding="utf-8")
    before = [reward for row in rows for reward in row["rewards"]]
    after = [reward for row in mixed for reward in row["rewards"]]
    scores = Counter(record["score"] for record in scored_records(records).values())
    summary = {
        "rows": len(mixed),
        "completions": len(after),
        "floor": args.floor,
        "scores": {str(score): count for score, count in sorted(scores.items())},
        "rewards_changed": sum(a != b for a, b in zip(after, before, strict=True)),
    }
    sys.stdout.write(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
