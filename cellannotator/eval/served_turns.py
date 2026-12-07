"""Checks on what a served model returned to run_eval.py: each response is a parsed tool call or a final answer
with no harmony channel text left in a field the eval reads, each trajectory row holds what the responses said,
and a prompt the server renders back shows the replayed calls whole. Python standard library only.
"""

import json
import re
from collections import Counter
from dataclasses import dataclass, field

TURN_SHAPES = frozenset({"analysis+call", "call", "analysis+final", "final"})
# With harmony parsing off the server splits plain text, so the channel's name and the next header's role word
# come back glued to the analysis: "analysis<text>assistant".
ANALYSIS_PREFIX, ANALYSIS_SUFFIX = "analysis", "assistant"
RESIDUE = re.compile(r"<\|[a-z_]+\|>|to=functions\.|assistant(?:final|commentary|analysis)|\Aanalysis")
CL_ID = re.compile(r"CL:\d{7}")
ANSWER_KEYS = {"cell_type", "cl_id"}
GENERATION_PROMPT = "<|start|>assistant"
PROMPT_ANALYSIS = re.compile(r"<\|start\|>assistant<\|channel\|>analysis<\|message\|>(.*?)<\|end\|>", re.S)
PROMPT_CALL = re.compile(
    r"<\|start\|>assistant to=functions\.([\w-]+)<\|channel\|>commentary json<\|message\|>(.*?)<\|call\|>", re.S
)
# Faults of these kinds fail a run: "parse" is a turn the server or the eval did not carry through whole,
# "coverage" a required turn shape the run never saw. "format" is the model leaving the asked format.
BLOCKING_KINDS = frozenset({"parse", "coverage"})


@dataclass(frozen=True)
class Fault:
    kind: str
    where: str
    text: str

    def __str__(self) -> str:
        return f"[{self.kind}] {self.where}: {self.text}"


@dataclass
class Report:
    shapes: Counter = field(default_factory=Counter)
    final_analysis: Counter = field(default_factory=Counter)
    examples: dict = field(default_factory=dict)
    context_analyses: dict = field(default_factory=dict)
    unrecorded_items: int = 0
    faults: list = field(default_factory=list)

    @property
    def blocking(self) -> list:
        return [fault for fault in self.faults if fault.kind in BLOCKING_KINDS]


def load_json(text):
    """The parsed value, or None when ``text`` is not a JSON string."""
    if not isinstance(text, str):
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def parse_arguments(raw):
    """A tool call's arguments as run_eval.py reads them: the parsed JSON, or the raw value when it is not JSON."""
    raw = raw or "{}"
    if not isinstance(raw, str):
        return raw
    parsed = load_json(raw)
    return raw if parsed is None else parsed


def find_answer(content: str):
    """The answer object when ``content`` is exactly the JSON the system prompt asks for, else None."""
    answer = load_json(content.strip())
    if isinstance(answer, dict) and set(answer) == ANSWER_KEYS and isinstance(answer["cl_id"], str):
        return answer if CL_ID.fullmatch(answer["cl_id"]) else None
    return None


def resolve_analysis(message: dict) -> tuple[str, str, int]:
    """(state, text, segments) of the analysis a response carries: state is "none" when the server returned no
    reasoning, "empty" when every analysis segment has nothing in it, "text" otherwise. ``text`` joins the
    segments without the glued channel words."""
    reasoning = (message.get("reasoning") or message.get("reasoning_content") or "").strip()
    if not reasoning:
        return "none", "", 0
    body = reasoning.removeprefix(ANALYSIS_PREFIX).removesuffix(ANALYSIS_SUFFIX)
    segments = [segment.strip() for segment in body.split(ANALYSIS_SUFFIX + ANALYSIS_PREFIX)]
    text = "\n".join(segment for segment in segments if segment)
    return ("text" if text else "empty"), text, len(segments)


def response_message(exchange: dict) -> dict:
    return exchange["response"]["choices"][0]["message"]


def inspect_response(where: str, exchange: dict, tool_names) -> tuple[str, str, list]:
    """(turn shape, analysis state, faults) of one recorded response."""
    message = response_message(exchange)
    finish = exchange["response"]["choices"][0].get("finish_reason")
    state, analysis, segments = resolve_analysis(message)
    content = (message.get("content") or "").strip()
    calls = message.get("tool_calls") or []
    faults = []

    def fault(kind, text):
        faults.append(Fault(kind, where, text))

    if RESIDUE.search(analysis):
        fault("parse", f"harmony channel text inside the analysis: {analysis[:120]!r}")
    if segments > 1:
        fault("format", f"{segments} analysis segments in one turn")
    if calls:
        if len(calls) != 1:
            fault("format", f"{len(calls)} tool calls in one turn")
        for call in calls:
            name, raw = call["function"].get("name"), call["function"].get("arguments")
            arguments = load_json(raw)
            if name not in tool_names:
                fault("parse", f"the tool call names {name!r}, not one of {sorted(tool_names)}")
            if not isinstance(arguments, dict):
                fault("parse", f"the arguments of {name} are not a JSON object: {str(raw)[:120]!r}")
            elif "_raw" in arguments:
                fault("format", f"the arguments of {name} were not JSON and the server wrapped them: {raw[:120]!r}")
        if content:
            fault("parse", f"text beside the tool call, so the turn ran past <|call|>: {content[:120]!r}")
        if finish != "tool_calls":
            fault("parse", f"finish_reason {finish!r} on a tool-call turn")
    else:
        if not content:
            held = f"; the analysis holds {analysis[:120]!r}" if analysis else ""
            fault("parse", f"no answer text{held}")
        elif RESIDUE.search(content):
            fault("parse", f"harmony channel text left in the answer: {content[:120]!r}")
        elif find_answer(content) is None:
            fault("format", f"the answer is not the bare JSON object: {content[:120]!r}")
        if finish != "stop":
            fault("format" if finish == "length" else "parse", f"finish_reason {finish!r} on a final answer")
    shape = ("analysis+" if state == "text" else "") + ("call" if calls else "final")
    return shape, state, faults


def inspect_trajectory(row: dict, exchanges: list) -> list:
    """Faults where run_eval.py's row for an item differs from the responses recorded for it."""
    where = f"item {row['item_id']}"
    if row["error"]:
        return [Fault("parse", where, f"transport error: {row['error'][:200]}")]
    faults = []
    calls = [call["function"] for exchange in exchanges for call in response_message(exchange).get("tool_calls") or []]
    returned = [(call.get("name"), parse_arguments(call.get("arguments"))) for call in calls]
    ran = [(step["tool"], step["args"]) for step in row["trace"]]
    if ran != returned:
        faults.append(Fault("parse", where, f"run_eval ran {ran} for the returned calls {returned}"))
    for step in row["trace"]:
        result = load_json(step["result"])
        if isinstance(result, dict) and "error" in result:
            faults.append(Fault("format", where, f"{step['tool']}({step['args']}) answered {result['error']!r}"))
    if row["hit_turn_limit"]:
        faults.append(Fault("format", where, f"no final answer within {row['turns']} turns"))
    else:
        answer = find_answer(response_message(exchanges[-1]).get("content") or "")
        if answer is not None and row["pred_id"] != answer["cl_id"]:
            text = f"run_eval read {row['pred_id']!r} from an answer giving {answer['cl_id']!r}"
            faults.append(Fault("parse", where, text))
    return faults


def inspect_rendered_prompt(where: str, prompt: str, request: dict, reasoning_effort: str) -> tuple[int, list]:
    """(analysis segments in the context, faults) of the prompt the server renders for a recorded request."""
    faults = []
    if not prompt.endswith(GENERATION_PROMPT):
        faults.append(Fault("parse", where, f"the prompt does not end on {GENERATION_PROMPT!r}: {prompt[-80:]!r}"))
    if reasoning_effort and f"Reasoning: {reasoning_effort}" not in prompt:
        text = (
            f"the prompt does not state 'Reasoning: {reasoning_effort}', so the template ignored the request's effort"
        )
        faults.append(Fault("parse", where, text))
    replayed = [
        (call["function"].get("name"), parse_arguments(call["function"].get("arguments")))
        for message in request["messages"]
        if message["role"] == "assistant"
        for call in message.get("tool_calls") or []
    ]
    shown = [(name, load_json(arguments)) for name, arguments in PROMPT_CALL.findall(prompt)]
    if shown != replayed:
        faults.append(Fault("parse", where, f"the prompt shows the calls {shown} for the replayed {replayed}"))
    analyses = PROMPT_ANALYSIS.findall(prompt)
    for text in analyses:
        if text.startswith(ANALYSIS_PREFIX) or text.endswith(ANALYSIS_SUFFIX) or RESIDUE.search(text):
            faults.append(Fault("parse", where, f"a replayed analysis carries channel words: {text[:120]!r}"))
    return len(analyses), faults


def inspect_run(attempts, rows, rendered, tool_names, reasoning_effort, required_shapes) -> Report:
    """The report of one run. ``attempts`` maps an item to the exchanges of its last attempt, ``rows`` to its
    trajectory row, ``rendered`` to the prompt the server rendered for its last request, or to the error
    that stopped the rendering."""
    report = Report()
    for item_id, row in rows.items():
        exchanges = attempts.get(item_id)
        if not exchanges:
            report.unrecorded_items += 1
            continue
        for turn, exchange in enumerate(exchanges, start=1):
            shape, state, faults = inspect_response(f"item {item_id} turn {turn}", exchange, tool_names)
            report.shapes[shape] += 1
            report.examples.setdefault(shape, response_message(exchange))
            report.faults += faults
            if shape.endswith("final"):
                report.final_analysis[state] += 1
        report.faults += inspect_trajectory(row, exchanges)
    for item_id, prompt in rendered.items():
        where = f"item {item_id} rendered prompt"
        if isinstance(prompt, Exception):
            report.faults.append(Fault("parse", where, f"the server did not render it: {prompt}"))
            continue
        request = attempts[item_id][-1]["request"]
        report.context_analyses[item_id], faults = inspect_rendered_prompt(where, prompt, request, reasoning_effort)
        report.faults += faults
    for shape in required_shapes:
        if not report.shapes[shape]:
            report.faults.append(Fault("coverage", "run", f"no response has the shape {shape}"))
    return report


def format_report(report: Report) -> list[str]:
    """The report as lines: counts, one returned message per turn shape, then every fault."""
    responses, items = sum(report.shapes.values()), sum(report.final_analysis.values())
    lines = [
        f"=== served turns: {responses} responses, {items} final answers ===",
        f"turn shapes: {dict(report.shapes)}",
        f"analysis returned with the final answers: {dict(report.final_analysis)}",
    ]
    lines += [f"[{shape}] {json.dumps(message)[:700]}" for shape, message in sorted(report.examples.items())]
    if report.context_analyses:
        lines.append(f"analysis segments in the rendered prompts, by item: {report.context_analyses}")
    if report.unrecorded_items:
        lines.append(f"{report.unrecorded_items} items were answered by an earlier run with no recorded exchanges")
    kinds = Counter(fault.kind for fault in report.faults)
    lines.append(f"faults: {dict(kinds) if kinds else 'none'}")
    lines += [str(fault) for fault in report.faults]
    return lines


def summarize(report: Report) -> dict:
    """The report as JSON-ready data."""
    return {
        "turn_shapes": dict(report.shapes),
        "final_analysis": dict(report.final_analysis),
        "context_analyses": report.context_analyses,
        "unrecorded_items": report.unrecorded_items,
        "faults": [{"kind": fault.kind, "where": fault.where, "text": fault.text} for fault in report.faults],
        "clean": not report.blocking,
    }
