#!/usr/bin/env python
"""Offline GRPO rows from recorded rollouts. A row is one context that several rollouts of a policy reached: its
completions are the turns they sampled there, its rewards the grades their trajectories ended on. A context whose
rollouts all ended on one reward is left out. Python standard library only.

    python cellannotator/train/grpo_rows.py --out rows.jsonl <rollout root> [<rollout root> ...]

A rollout root holds items.jsonl and one run_eval_checked.py output directory per sampling seed.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
import ontology  # noqa: E402
import run_eval_checked  # noqa: E402
import served_turns  # noqa: E402
from grading import read_jsonl  # noqa: E402


def bare_call(call: dict) -> dict:
    """A tool call as the serving engine's template writes it: no id, which differs between rollouts, and the
    arguments as their object's JSON text with the non-ASCII characters a response escapes written out."""
    function = call["function"]
    arguments = json.dumps(json.loads(function["arguments"]), ensure_ascii=False)
    return {"type": "function", "function": {"name": function["name"], "arguments": arguments}}


def context_messages(messages: list) -> list:
    """A request's messages as the chat template writes a context: without the call ids and without the analysis
    an earlier turn echoes, so rollouts that sent the same context compare equal."""
    return [
        {"role": message["role"], "tool_calls": [bare_call(call) for call in message["tool_calls"]]}
        if message.get("tool_calls")
        else {"role": message["role"], "content": message["content"]}
        for message in messages
    ]


def sampled_turn(exchange: dict) -> dict | None:
    """The assistant message the chat template writes as the turn a response sampled: the analysis is the content
    beside a call and the thinking before an answer. None where the template cannot write the turn as sampled: an
    empty analysis segment before a call, or an answer with no analysis segment."""
    message = served_turns.response_message(exchange)
    state, analysis, _ = served_turns.resolve_analysis(message)
    if message.get("tool_calls"):
        if state == "empty":
            return None
        spoken = {"content": analysis} if state == "text" else {}
        return {"role": "assistant", **spoken, "tool_calls": [bare_call(call) for call in message["tool_calls"]]}
    if state == "none":
        return None
    return {"role": "assistant", "content": message["content"], "thinking": analysis}


def collect_groups(root: Path, counts: Counter) -> list:
    """One group per context the rollouts under ``root`` reached, in the order first reached: the context, its
    template columns, and a sampled turn and a reward per rollout. A rollout whose row disagrees with its recorded
    responses is left out, and so are a turn served_turns.py faults and every later turn of its rollout."""
    items = read_jsonl(root / "items.jsonl")
    groups = {}
    for run_dir in sorted(path.parent for path in root.glob("*/exchanges.jsonl")):
        config = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))["config"]
        attempts = run_eval_checked.group_last_attempts(
            read_jsonl(run_dir / "exchanges.jsonl"), items, config["seed"], config["max_turns"]
        )
        counts["run directories"] += 1
        for row in read_jsonl(run_dir / "trajectories.jsonl"):
            exchanges = attempts.get(row["item_id"], [])
            mismatches = [f for f in served_turns.inspect_trajectory(row, exchanges) if f.kind == "parse"]
            if not exchanges or mismatches:
                counts["rollouts left out"] += 1
                continue
            counts["rollouts"] += 1
            reward = ontology.WEIGHT.get(row["grade"], 0.0)
            for turn_index, exchange in enumerate(exchanges):
                request = exchange["request"]
                tool_names = {tool["function"]["name"] for tool in request["tools"]}
                where = f"{run_dir.name} item {row['item_id']} turn {turn_index + 1}"
                faults = served_turns.inspect_response(where, exchange, tool_names)[2]
                turn = None if faults else sampled_turn(exchange)
                if turn is None:
                    counts["turns left out"] += len(exchanges) - turn_index
                    break
                counts["turns"] += 1
                context = context_messages(request["messages"])
                tools = json.dumps(request["tools"])
                effort = request.get("reasoning_effort")
                key = json.dumps([row["item_id"], tools, effort, context], sort_keys=True)
                group = groups.setdefault(
                    key,
                    {
                        "item_id": row["item_id"],
                        "turn": turn_index + 1,
                        "prompt": context,
                        "completions": [],
                        "rewards": [],
                        "tools": tools,
                        "reasoning_effort": effort,
                    },
                )
                group["completions"].append([turn])
                group["rewards"].append(reward)
    return list(groups.values())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roots", nargs="+", type=Path, help="rollout roots, each one policy's rollouts")
    parser.add_argument("--out", required=True, type=Path, help="the JSONL scripts/training/grpo/offline.py reads")
    a = parser.parse_args(argv)
    summary = {}
    rows = []
    for root in a.roots:
        counts = Counter()
        groups = collect_groups(root, counts)
        kept = [group for group in groups if len(set(group["rewards"])) > 1]
        counts["contexts"] = len(groups)
        counts["contexts with one rollout"] = sum(len(group["rewards"]) == 1 for group in groups)
        counts["rows"] = len(kept)
        counts["completions"] = sum(len(group["rewards"]) for group in kept)
        for group in kept:
            counts[f"rows at turn {group['turn']}"] += 1
        rows += kept
        summary[str(root)] = dict(counts)
    if not rows:
        raise SystemExit(f"no context under {[str(root) for root in a.roots]} holds rollouts with different rewards")
    a.out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    summary["written"] = {"path": str(a.out), "rows": len(rows)}
    sys.stdout.write(json.dumps(summary, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
