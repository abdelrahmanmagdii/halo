#!/usr/bin/env python
"""run_eval.py with what the server returned recorded and checked. Every request and its response go to
<out_dir>/exchanges.jsonl, the server renders the last prompt of the first items back as text, and the run fails
when a tool call or a final answer did not come through whole (served_turns.py). The server must be a local vLLM.

    python cellannotator/eval/run_eval_checked.py [--render_items N] [--require SHAPES] <run_eval.py arguments>
"""

import argparse
import json
import sys
import threading
import urllib.error
import urllib.request

import grading
import run_eval
import served_turns

BLOCKING_EXIT_CODE = 3


def install_recorder(path) -> None:
    """Replaces ``run_eval.Client.post`` with one that appends each request and its response to ``path``."""
    post, lock = run_eval.Client.post, threading.Lock()

    def recorded(client, body):
        response = post(client, body)
        with lock, open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"request": body, "response": response}) + "\n")
        return response

    run_eval.Client.post = recorded


def group_last_attempts(exchanges: list, items: list, seed: int, max_turns: int) -> dict:
    """{item_id: the exchanges of its last attempt, in turn order}. Raises on a request no item of the run sent."""
    sent_by = {
        run_eval.request_seed(seed, row_index, turn): (x["item_id"], turn)
        for row_index, x in enumerate(items)
        for turn in range(max_turns)
    }
    attempts = {}
    for exchange in exchanges:
        request_seed = exchange["request"].get("seed")
        if request_seed not in sent_by:
            raise ValueError(
                f"exchanges.jsonl holds a request with seed {request_seed}, which no item of this run sends"
            )
        item_id, turn = sent_by[request_seed]
        if turn == 0:
            attempts[item_id] = []
        attempts.setdefault(item_id, []).append(exchange)
    return attempts


def post_json(url: str, body: dict, timeout: float) -> dict:
    data = json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def render_prompt(server: str, request: dict, reasoning_effort: str, timeout: float) -> str:
    """The text the server's chat template makes of a recorded request, special tokens kept."""
    body = {k: request[k] for k in ("model", "messages", "tools")} | {"add_generation_prompt": True}
    if reasoning_effort:
        body["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}
    tokens = post_json(f"{server}/tokenize", body, timeout)["tokens"]
    return post_json(f"{server}/detokenize", {"model": request["model"], "tokens": tokens}, timeout)["prompt"]


def render_prompts(a, items: list, attempts: dict, limit: int) -> dict:
    """{item_id: rendered prompt, or the error that stopped it} for the last request of the first ``limit`` items."""
    server = a.base_url.rstrip("/").removesuffix("/v1")
    rendered = {}
    for x in items[:limit]:
        exchanges = attempts.get(x["item_id"])
        if not exchanges:
            continue
        try:
            prompt = render_prompt(server, exchanges[-1]["request"], a.reasoning_effort, a.request_timeout)
        except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError, KeyError) as e:
            prompt = RuntimeError(f"{type(e).__name__}: {e}")
        rendered[x["item_id"]] = prompt
    return rendered


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, add_help=False)
    parser.add_argument("--render_items", type=int, default=3)
    parser.add_argument("--require", default="")
    own, eval_arguments = parser.parse_known_args(argv)
    required_shapes = tuple(shape for shape in own.require.split(",") if shape)
    unknown = sorted(set(required_shapes) - served_turns.TURN_SHAPES)
    if unknown:
        raise SystemExit(
            f"--require names no turn shape: {unknown}; the shapes are {sorted(served_turns.TURN_SHAPES)}"
        )
    a = run_eval.parse_args(eval_arguments)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    exchanges_path = a.out_dir / "exchanges.jsonl"
    install_recorder(exchanges_path)
    code = run_eval.main(eval_arguments)

    items, _ = run_eval.load_items(a.items, a.num_examples)
    exchanges = grading.read_jsonl(exchanges_path) if exchanges_path.exists() else []
    attempts = group_last_attempts(exchanges, items, a.seed, a.max_turns)
    rows = {row["item_id"]: row for row in grading.read_jsonl(a.out_dir / "trajectories.jsonl")}
    rows = {x["item_id"]: rows[x["item_id"]] for x in items}
    rendered = render_prompts(a, items, attempts, own.render_items)
    tool_names = {spec["function"]["name"] for spec in run_eval.TOOL_SPECS}
    report = served_turns.inspect_run(attempts, rows, rendered, tool_names, a.reasoning_effort, required_shapes)

    with open(a.out_dir / "rendered_prompts.jsonl", "w", encoding="utf-8") as f:
        for item_id, prompt in rendered.items():
            f.write(json.dumps({"item_id": item_id, "prompt": str(prompt)}) + "\n")
    with open(a.out_dir / "parse_check.json", "w", encoding="utf-8") as f:
        json.dump(served_turns.summarize(report), f, indent=1)
    sys.stderr.write("\n".join(served_turns.format_report(report)) + "\n")
    sys.stderr.flush()
    return code or (BLOCKING_EXIT_CODE if report.blocking else 0)


if __name__ == "__main__":
    sys.exit(main())
