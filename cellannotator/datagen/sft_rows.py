"""Assemble training JSONL and verify every row against Halo's Harmony loss mask.

Use Halo's conversation_field: messages, tools_field: tools,
reasoning_effort_field: reasoning_effort, the vendored
gpt-oss-harmony.jinja template, train_on_completions_only: true,
train_on_last_assistant_only: true and assistant_message_template: <|start|>assistant.
The gpt-oss generation terminators must include both <|return|> and <|call|>.
The tools field is JSON text so the dataset reader preserves heterogeneous schemas.

Run with Halo and its CPU dependencies on PYTHONPATH. --tokenizer can point at
a local directory containing the gpt-oss-20b tokenizer files.
"""

import argparse
import json
import random
from collections import Counter
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

from ..eval.run_eval import TOOL_RESULT_CHARS, USER
from .anchors import anchor_sources
from .sft_views import (
    ITEMS,
    OUTPUT,
    REPO,
    cluster_id,
    exclude_heldout_marker_matches,
    load_views,
    read_jsonl,
    write_jsonl,
)

TEMPLATE = REPO / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
TOKENIZER = "openai/gpt-oss-20b"
TOKENIZER_REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
RESPONSE_MARKER = "<|start|>assistant"


def assistant_rows(trajectory):
    messages = trajectory["messages"]
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("trajectory must end with an assistant message")
    pending = None
    history = []
    trained = trajectory.get("trained_assistant_turns")
    assistant_turn = 0
    allowed_tools = {tool["function"]["name"] for tool in trajectory["tools"] or []}
    tools_json = json.dumps(trajectory["tools"], ensure_ascii=False, separators=(",", ":"))
    for index, message in enumerate(messages):
        role = message["role"]
        if pending is not None and role != "tool":
            raise ValueError("a nonfinal tool call needs an immediate tool response")
        if role == "tool":
            if pending is None or pending != message["tool_call_id"]:
                raise ValueError("tool result has no matching tool call")
            pending = None
            # Match the eval wire payload before Harmony renders it.
            preserved = trajectory.get("real_miss_retry") or trajectory.get("parent_context_only")
            content = (
                message["content"]
                if preserved and index == 3
                else json.dumps(json.loads(message["content"]))[:TOOL_RESULT_CHARS]
            )
            message = {**message, "content": content}
        if role != "assistant":
            history.append(message)
            continue
        calls = message.get("tool_calls")
        if calls is not None:
            if len(calls) != 1:
                raise ValueError("Harmony renders exactly one call per assistant message")
            call = calls[0]
            function = call["function"]
            if function["name"] not in allowed_tools or not isinstance(json.loads(function["arguments"]), dict):
                raise ValueError("tool call must name a declared function and use JSON object arguments")
            pending = call["id"]
            turn = function["name"]
        else:
            if not message["content"].strip():
                raise ValueError("empty assistant answer")
            turn = "answer"
        assistant_turn += 1
        if trained is None or assistant_turn in trained:
            yield {
                "row_id": f"{trajectory['source']}:{trajectory['item_id']}:{index}",
                "source": trajectory["source"],
                "turn": turn,
                "messages": [*history, message],
                "tools": tools_json,
                "reasoning_effort": "low",
            }
        # The rationale is a training target only at the turn that produced it.
        history.append({key: value for key, value in message.items() if key != "content"} if calls else message)


def assemble(trajectories, anchor_sets):
    cell_rows = list(chain.from_iterable(map(assistant_rows, trajectories)))
    if not cell_rows:
        raise ValueError("no accepted CellAnnotator trajectories to assemble")
    # a/(n+a) = 0.12, so a = 3*n/22, rounded to the nearest row.
    anchor_count = (3 * len(cell_rows) + 11) // 22
    rows = cell_rows.copy()
    ultra, hermes = (chain.from_iterable(map(assistant_rows, source)) for source in anchor_sets)
    for index in range(anchor_count):
        preferred, alternate = (ultra, hermes) if index % 2 == 0 else (hermes, ultra)
        row = next(preferred, None)
        if row is None:
            row = next(alternate, None)
        if row is None:
            raise ValueError(f"only {index} usable anchor rows, need {anchor_count}")
        rows.append(row)
    if len({row["row_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate SFT row IDs")
    return rows


class HarmonyVerifier:
    def __init__(self, tokenizer_path):
        # Halo and its stack load only here, so the steps that build no rows run without them.
        from transformers import AutoTokenizer  # noqa: PLC0415

        from halo.data.completion_spans import resolve_span_bounds  # noqa: PLC0415

        options = {} if tokenizer_path != TOKENIZER else {"revision": TOKENIZER_REVISION}
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, **options)
        self.tokenizer.chat_template = TEMPLATE.read_text()
        self.marker = self.encode(RESPONSE_MARKER)
        self.eos = frozenset(self.encode(token)[0] for token in ("<|return|>", "<|call|>"))
        self.bounds = resolve_span_bounds(self.tokenizer, RESPONSE_MARKER, self.eos)

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def inspect(self, row, *, include_render=False):
        import torch  # noqa: PLC0415

        from halo.data.completion_spans import (  # noqa: PLC0415
            PACKED_SPAN_POLICY,
            PADDED_SPAN_POLICY,
            mask_batch_to_completion_spans,
        )
        from halo.data.pipeline.text_rows import (  # noqa: PLC0415
            render_row_conversation,
            tokenize_training_row,
        )

        render = lambda record: render_row_conversation(  # noqa: E731
            record,
            self.tokenizer,
            conversation_field="messages",
            tools_field="tools",
            reasoning_effort_field="reasoning_effort",
        )
        text = render(row)
        history = render({**row, "messages": row["messages"][:-1]})
        ids = tokenize_training_row(
            row,
            self.tokenizer,
            self.eos,
            conversation_field="messages",
            tools_field="tools",
            reasoning_effort_field="reasoning_effort",
        )["input_ids"]
        if ids != self.encode(text):
            raise ValueError(f"{row['row_id']}: Halo tokenization differs from the Harmony render")
        prefix = self.encode(history)
        start = len(prefix)
        if not text.startswith(history + RESPONSE_MARKER) or ids[:start] != prefix or ids[-1] not in self.eos:
            raise ValueError(f"{row['row_id']}: template did not render a distinct terminal assistant message")
        input_ids = torch.tensor([ids])
        expected = [-100] * start + ids[start:]
        for span_policy in (PADDED_SPAN_POLICY, PACKED_SPAN_POLICY):
            result = mask_batch_to_completion_spans(
                {"input_ids": input_ids, "labels": input_ids.clone()},
                self.marker,
                self.eos,
                train_on_last_assistant_only=True,
                response_prompt_template=RESPONSE_MARKER,
                tokenizer=self.tokenizer,
                span_policy=span_policy,
                span_bounds=self.bounds,
            )
            if result["labels"][0].tolist() != expected:
                raise ValueError(f"{row['row_id']}: Halo's loss mask differs from the final message boundary")
        if include_render:
            return {
                "row_id": row["row_id"],
                "source": row["source"],
                "turn": row["turn"],
                "rendered": text,
                "masked": {"range": [0, start], "token_ids": ids[:start], "text": history},
                "unmasked": {"range": [start, len(ids)], "token_ids": ids[start:], "text": text[len(history) :]},
                "labels": expected,
            }
        return None


def representatives(rows):
    selected = []
    has_recovery_answer = any(
        row["source"] == "cellannotator" and row["turn"] == "answer" and len(row["messages"]) == 7 for row in rows
    )
    for predicate in (
        lambda row: row["source"] == "cellannotator" and row["turn"] == "search_cl" and len(row["messages"]) == 3,
        lambda row: row["source"] == "cellannotator" and row["turn"] != "answer" and len(row["messages"]) == 5,
        lambda row: row["source"] == "cellannotator"
        and row["turn"] == "answer"
        and (not has_recovery_answer or len(row["messages"]) == 7),
        lambda row: row["source"].endswith("/ultrachat_200k"),
        lambda row: row["source"].endswith("/hermes-function-calling-v1"),
    ):
        first = next((row for row in rows if predicate(row)), None)
        if first is not None:
            selected.append(first["row_id"])
    for row in rows:
        if len(selected) >= 5:
            break
        if row["row_id"] not in selected:
            selected.append(row["row_id"])
    return set(selected)


def audit_leakage(trajectories, views, items=ITEMS):
    by_id = {row["item_id"]: row for row in views}
    accepted_ids = {row["item_id"] for row in trajectories}
    if len(accepted_ids) != len(trajectories) or accepted_ids - by_id.keys():
        raise ValueError("trajectories contain duplicate IDs or IDs outside the frozen training views")
    for trajectory in trajectories:
        view = by_id[trajectory["item_id"]]
        prompt = USER.format(tissue=view["tissue"], genes=", ".join(view["genes"]))
        if trajectory["messages"][1] != {"role": "user", "content": prompt}:
            raise ValueError(f"{trajectory['item_id']}: training prompt differs from the frozen view")

    train = {"collections": {row["collection_id"] for row in views}, "clusters": {cluster_id(row) for row in views}}
    report = {}
    for split in ("dev", "eval"):
        heldout = read_jsonl(items / f"{split}_items_all.jsonl")
        report[split] = {
            "collections": len(train["collections"] & {row["collection_id"] for row in heldout}),
            "clusters": len(train["clusters"] & {cluster_id(row) for row in heldout}),
            "near_duplicate_panels": len(views) - len(exclude_heldout_marker_matches(views, heldout)),
        }
        if any(report[split].values()):
            raise ValueError(f"training overlaps {split}: {report[split]}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--tokenizer", default=TOKENIZER)
    args = parser.parse_args()
    out = OUTPUT / ("full" if args.full else "dry_run")
    trajectories = read_jsonl(out / "trajectories.jsonl")
    leakage = None
    if args.full:
        views = load_views()
        decisions = read_jsonl(out / "teacher_decisions.jsonl")
        if {row["item_id"] for row in views} != {row["item_id"] for row in decisions} or len(views) != len(decisions):
            raise ValueError("full generation has not processed every frozen training view exactly once")
        if {row["item_id"] for row in decisions if row["status"] == "kept"} != {
            row["item_id"] for row in trajectories
        }:
            raise ValueError("accepted decisions do not match saved trajectories")
        leakage = audit_leakage(trajectories, views)
    rows = assemble(trajectories, anchor_sources(OUTPUT / "anchor_cache"))
    verifier = HarmonyVerifier(args.tokenizer)
    samples = representatives(rows)
    from datasets import load_dataset  # noqa: PLC0415

    inspections = []
    random.Random(0).shuffle(rows)
    with TemporaryDirectory(dir=out) as directory:
        temporary = Path(directory)
        output_file = temporary / "train.jsonl"
        write_jsonl(output_file, rows)
        dataset = load_dataset("json", data_files=str(output_file), split="train", cache_dir=str(temporary))
        for expected, row in zip(rows, dataset, strict=True):
            if row != expected:
                raise ValueError(f"{expected['row_id']}: JSON dataset loader changed the row schema")
            report = verifier.inspect(row, include_render=row["row_id"] in samples)
            if report:
                inspections.append(report)
        output_file.replace(out / "train.jsonl")
    write_jsonl(out / "mask_inspection.jsonl", inspections)
    counts = Counter(row["source"] for row in rows)
    summary = {
        "rows": len(rows),
        "verified_masks": len(rows),
        "inspected": len(inspections),
        "row_sources": dict(counts),
        "anchor_fraction": (len(rows) - counts["cellannotator"]) / len(rows),
        "leakage": leakage,
    }
    (out / "assembly_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
