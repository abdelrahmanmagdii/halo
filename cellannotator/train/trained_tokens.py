"""Which tokens of collated gpt-oss rows carry loss, decoded, and the faults a harmony training row must not show.
A trained span is a run of labels other than the ignore index. Each must be one whole assistant turn, the last of
its document: every segment the template wrote for it, from the first ``<|start|>assistant`` to the terminator.
The turns before it must read as the server's prompt does, which holds no analysis segment."""

import json
from collections import Counter
from itertools import accumulate, pairwise
from typing import Any, NamedTuple

IGNORE_INDEX = -100
OPENER = "<|start|>"
ASSISTANT = "<|start|>assistant"
DOCUMENT = "<|start|>system<|message|>"
ANALYSIS = "<|start|>assistant<|channel|>analysis<|message|>"
NO_CHANNEL = "no-channel"
# The segments the harmony template writes for an assistant turn, each as (name, how it opens, how it closes).
SEGMENTS = (
    ("analysis", ANALYSIS, "<|end|>"),
    ("call", "<|start|>assistant to=functions.", "<|call|>"),
    ("final", "<|start|>assistant<|channel|>final<|message|>", "<|return|>"),
    # What the template writes for a last message that has no thinking key.
    (NO_CHANNEL, "<|start|>assistant<|message|>", "<|return|>"),
)
TURN_SHAPES = frozenset({"analysis+call", "call", "analysis+final", "final"})


class TrainedSpan(NamedTuple):
    """One run of trained tokens: its token range, its decoded text, its turn shape and what is wrong with it."""

    start: int
    stop: int
    text: str
    shape: str
    problems: tuple[str, ...]


class RowReport(NamedTuple):
    """One collated row: how many documents it packs, its trained spans and the row's own faults."""

    documents: int
    spans: tuple[TrainedSpan, ...]
    problems: tuple[str, ...]


def find_trained_runs(input_ids: list[int], labels: list[int]) -> list[tuple[int, int]]:
    """``[start, stop)`` of every run of labels other than the ignore index; raises where a label is not its token,
    since the loss would then train a token the row does not hold."""
    runs, start = [], None
    for index, (token, label) in enumerate(zip(input_ids, labels, strict=True)):
        if label == IGNORE_INDEX:
            if start is not None:
                runs.append((start, index))
                start = None
            continue
        if label != token:
            raise ValueError(f"label {label} at position {index} is not the row's token {token}")
        if start is None:
            start = index
    if start is not None:
        runs.append((start, len(labels)))
    return runs


def resolve_turn_shape(text: str) -> str:
    """The turn's segments joined by ``+`` (``analysis+call``), ``other`` standing for a segment no rule matches."""
    names = []
    for segment in (OPENER + part for part in text.split(OPENER)[1:]):
        names.append(
            next(
                (name for name, opens, closes in SEGMENTS if segment.startswith(opens) and segment.endswith(closes)),
                "other",
            )
        )
    return "+".join(names) if names and text.startswith(OPENER) else "other"


def inspect_row(tokenizer: Any, input_ids: list[int], labels: list[int]) -> RowReport:
    """The trained spans of one row of real tokens (no padding) and every fault found in them."""
    runs = find_trained_runs(input_ids, labels)
    # Decoded once, cut at the runs' edges, so every second piece is a trained text.
    edges = [0, *(edge for run in runs for edge in run), len(input_ids)]
    pieces = [tokenizer.decode(input_ids[left:right]) for left, right in pairwise(edges)]
    row_text = "".join(pieces)
    trained_chars = list(pairwise(accumulate(map(len, pieces), initial=0)))[1::2]
    spans = []
    for (start, stop), (begin, end) in zip(runs, trained_chars, strict=True):
        text = row_text[begin:end]
        shape = resolve_turn_shape(text)
        problems = []
        if NO_CHANNEL in shape.split("+"):
            problems.append(
                "the trained answer has no channel, and the server returns such an answer as reasoning with no "
                "content; give the row's last message a thinking key, empty when it has no analysis"
            )
        elif shape not in TURN_SHAPES:
            problems.append(f"trained text is not one whole assistant turn (shape {shape})")
        turn_start = begin
        opened = row_text.rfind(OPENER, 0, begin)
        if opened >= 0 and row_text.startswith(ASSISTANT, opened):
            problems.append(f"an earlier segment of the same turn carries no loss: {row_text[opened:begin]!r}")
            turn_start = opened
        document_start = max(row_text.rfind(DOCUMENT, 0, begin), 0)
        replayed = row_text.count(ANALYSIS, document_start, turn_start)
        if replayed:
            first = row_text.find(ANALYSIS, document_start, turn_start)
            problems.append(
                f"{replayed} analysis segments in the turns before the trained one, where the server's prompt holds "
                f"none; drop the content of the row's earlier tool-call messages: {row_text[first : first + 120]!r}"
            )
        if end < len(row_text) and not row_text.startswith(DOCUMENT, end):
            problems.append(
                f"the trained turn is not the last of its document; next comes {row_text[end : end + 80]!r}"
            )
        spans.append(TrainedSpan(start, stop, text, shape, tuple(problems)))
    documents = row_text.count(DOCUMENT)
    row_problems = []
    if len(spans) != documents:
        row_problems.append(f"{documents} documents but {len(spans)} trained spans")
    return RowReport(documents, tuple(spans), tuple(row_problems))


def inspect_collated_rows(tokenizer: Any, collator: Any, dataset: Any) -> list[RowReport]:
    """:func:`inspect_row` on every row of ``dataset``, each collated alone by ``collator``, the labels the trainer
    would compute its loss on."""
    reports = []
    for index in range(len(dataset)):
        batch = collator([dataset[index]])
        input_ids, labels = batch["input_ids"][0].tolist(), batch["labels"][0].tolist()
        mask = batch.get("attention_mask")
        if mask is not None:
            kept = [position for position, real in enumerate(mask[0].tolist()) if real]
            input_ids, labels = [input_ids[p] for p in kept], [labels[p] for p in kept]
        reports.append(inspect_row(tokenizer, input_ids, labels))
    return reports


def collect_faults(reports: list[RowReport], required_shapes: tuple[str, ...]) -> list[str]:
    """Every fault in ``reports``, one line each, plus one for each of ``required_shapes`` no span has."""
    faults = []
    for row, report in enumerate(reports):
        faults.extend(f"row {row}: {problem}" for problem in report.problems)
        for number, span in enumerate(report.spans):
            faults.extend(f"row {row} span {number}: {problem}" for problem in span.problems)
    seen = {span.shape for report in reports for span in report.spans}
    faults.extend(f"no trained span has the shape {shape}" for shape in required_shapes if shape not in seen)
    return faults


def format_reports(reports: list[RowReport], print_rows: int) -> list[str]:
    """One line per trained span of the first ``print_rows`` rows holding its decoded text as JSON, then the count
    of spans by shape over every row."""
    lines = []
    for row, report in enumerate(reports[:print_rows]):
        for number, span in enumerate(report.spans):
            lines.append(
                f"row {row} span {number} [{span.shape}] tokens {span.start}:{span.stop} "
                f"{json.dumps(span.text, ensure_ascii=False)}"
            )
    shapes = Counter(span.shape for report in reports for span in report.spans)
    documents = sum(report.documents for report in reports)
    lines.append(f"{len(reports)} rows, {documents} documents, trained spans by shape: {dict(sorted(shapes.items()))}")
    return lines
