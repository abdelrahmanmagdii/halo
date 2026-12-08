#!/usr/bin/env python
"""White Circle verdicts on the completions of offline GRPO rows. Each completion goes through the one whitecircle
term of a rewards YAML, the file ``halo run score-offline-grpo`` reads, with Halo's scorer, and one record is appended
for it: its score and the policies that flagged it. A rerun sends only the completions that have no score yet.

    WHITECIRCLE_API_KEY=wc-... python cellannotator/train/whitecircle_verdicts.py rewards.yaml \\
        --rows rows.jsonl --records records.jsonl

Needs Halo and the whitecircle SDK importable. The term lists its policies, so every verdict is recorded by policy.
"""

import argparse
import asyncio
import json
import sys
import time

from grpo_reward_mix import fingerprint, read_jsonl, scored_records

from halo.entrypoints.offline_reward_scoring import build_reward_functions
from halo.log import configure_cli_logging
from halo.rewards.samples import samples_from_completions
from halo.rewards.scorers.base import Scorer, ScoreResult
from halo.rewards.terms import WhiteCircleTerm, metric_key
from halo.rewards.trl_reward_functions import ScorerRewardFunction

COMPLETIONS_PER_BATCH = 32


def whitecircle_scorer(config: str) -> Scorer:
    """The scorer of the config's one reward term. Raises when the config holds anything but one whitecircle term
    that lists its policies."""
    functions, _ = build_reward_functions(config, with_reference=False)
    scorers = [function.scorer for function in functions if isinstance(function, ScorerRewardFunction)]
    if len(functions) != 1 or len(scorers) != 1 or not isinstance(scorers[0].term, WhiteCircleTerm):
        raise SystemExit(f"{config} must hold exactly one reward term, with source whitecircle")
    if not scorers[0].term.policies:
        raise SystemExit(f"the whitecircle term of {config} must list its policies")
    return scorers[0]


def record_of(rows: list[dict], place: tuple[int, int], result: ScoreResult, term: WhiteCircleTerm) -> dict:
    row_index, index = place
    row = rows[row_index]
    flagged = [policy for policy in term.policies if result.metrics.get(metric_key(term, policy))]
    return {
        "row": row_index,
        "completion": index,
        "item_id": row.get("item_id"),
        "turn": row.get("turn"),
        "fingerprint": fingerprint(row, index),
        "score": result.score,
        "flagged": flagged,
        "detail": result.detail,
        "error": result.error,
    }


async def score_rows(config: str, rows_path: str, records_path: str) -> int:
    """Appends a record for every completion without a score and returns how many still have none. Raises when a
    scored record was made on other text than the rows hold."""
    scorer = whitecircle_scorer(config)
    rows = read_jsonl(rows_path)
    try:
        done = scored_records(read_jsonl(records_path))
    except FileNotFoundError:
        done = {}
    places = [(row_index, index) for row_index, row in enumerate(rows) for index in range(len(row["completions"]))]
    for place in places:
        if place in done and done[place]["fingerprint"] != fingerprint(rows[place[0]], place[1]):
            raise SystemExit(f"{records_path} holds a record of row {place[0]}, completion {place[1]} on other text")
    pending = [place for place in places if place not in done]
    sys.stdout.write(f"{len(places)} completions, {len(done)} already scored, {len(pending)} to send\n")
    if not pending:
        return 0
    await scorer.verify()
    started = time.monotonic()
    unscored = 0
    try:
        with open(records_path, "a", encoding="utf-8") as out:
            for start in range(0, len(pending), COMPLETIONS_PER_BATCH):
                batch = pending[start : start + COMPLETIONS_PER_BATCH]
                samples = samples_from_completions(
                    [rows[row_index]["prompt"] for row_index, _ in batch],
                    [rows[row_index]["completions"][index] for row_index, index in batch],
                )
                results = await scorer.score(samples)
                for place, result in zip(batch, results, strict=True):
                    out.write(json.dumps(record_of(rows, place, result, scorer.term), ensure_ascii=False) + "\n")
                    unscored += result.score is None
                out.flush()
                sent = start + len(batch)
                sys.stdout.write(
                    f"{sent}/{len(pending)} sent, {unscored} without a score, {time.monotonic() - started:.0f} s\n"
                )
                sys.stdout.flush()
    finally:
        await scorer.aclose()
    return unscored


def main() -> None:
    configure_cli_logging()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("config", help="YAML whose 'rewards' list is one whitecircle term with its policies")
    parser.add_argument("--rows", required=True, help="offline GRPO rows: 'prompt' and 'completions' per row")
    parser.add_argument("--records", required=True, help="JSONL the records are appended to")
    args = parser.parse_args()
    unscored = asyncio.run(score_rows(args.config, args.rows, args.records))
    if unscored:
        raise SystemExit(f"{unscored} completion(s) got no score; run again to send them once more")


if __name__ == "__main__":
    main()
