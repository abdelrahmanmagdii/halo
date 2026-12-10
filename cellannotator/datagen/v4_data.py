"""SFT v4 rows: CellAnnotator turns replayed on run_eval's hybrid search_cl (each item's own collection left out)
and answered with the gold label, or with gold's direct parent when only that is shown. Search and parent-lookup turns
are SFT v2's teacher turns as they are. Answer turns come from three sources of search calls (SFT v2's rollouts on the
held-out GRPO pool, SFT v2's teacher trajectories, the base model's v3 rollouts on the training views), mixed to the
share each (gold's name-search rank, gold's marker rank) cell has among the pool rollouts. General rows are v3b's, a
random part of them repeated once so that they keep the share of the characters they have in v3b. Standard library
only; from the root of the checkout, with the dataset downloaded:

    python3 -m cellannotator.datagen.v4_data build --data <dataset> --v3-run <dataset>/sft/v4/base_rollouts_v3
        --v3b <dataset>/sft/v3b/train_v3b.jsonl --out <dir>
    python3 -m cellannotator.datagen.v4_data wire-parity --data <dataset> --build <dir> --n 300 --out <dir>
"""

import argparse
import hashlib
import json
import random
import subprocess
import sys
import tempfile
import threading
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ..eval import run_eval
from ..eval.run_eval import CL
from . import sft_rows
from .anchors import HERMES, ULTRACHAT
from .sft_views import cluster_id, exclude_heldout_marker_matches

ANSWER_ROWS = 7000
SEED = 0
NAME_CELLS = ("name1", "name2-5", "name-absent")
MARKER_CELLS = ("m1", "m2-5", "m-absent")
PARENT_CELL = "parent"
MARKER_PREFIX = "markers: "


def read_jsonl(path: Path) -> list:
    """The JSON objects of a JSONL file whose lines end at "\\n" only: sampled text can hold U+2028, at which
    str.splitlines also breaks a line."""
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]


def write_jsonl(path: Path, rows) -> None:
    Path(path).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def characters(row: dict) -> int:
    """A row's size as the trainer reads it, near enough: its messages and tools as JSON text."""
    return len(json.dumps(row["messages"])) + len(row["tools"])


def general_share(rows: list[dict]) -> float:
    """The share of the characters of ``rows`` in UltraChat and Hermes rows."""
    return sum(characters(r) for r in rows if r["source"] in (ULTRACHAT, HERMES)) / sum(map(characters, rows))


def search_call(call_id: str, args: dict) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": "search_cl", "arguments": json.dumps(args)}}


def tool_content(call: dict, item: dict) -> str:
    """The tool message run_eval sends back for ``call`` on ``item``, its own collection left out."""
    _, _, result = run_eval.run_tool(call, item_genes=item["genes"], leave_out=item["collection_id"])
    return json.dumps(result)[: run_eval.TOOL_RESULT_CHARS]


def shown(content: str) -> tuple[list[str], list[str]]:
    """(name matches, marker candidates) of a search_cl reply, as CL ids."""
    entries = json.loads(content)
    entries = entries if isinstance(entries, list) else []
    is_marker = [str(e.get("matched") or "").startswith(MARKER_PREFIX) for e in entries]
    return (
        [e["cl_id"] for e, marker in zip(entries, is_marker, strict=True) if not marker],
        [e["cl_id"] for e, marker in zip(entries, is_marker, strict=True) if marker],
    )


def rank_cell(gold: str, ids: list[str], first: str, later: str, absent: str) -> str:
    return first if ids[:1] == [gold] else later if gold in ids else absent


def outcome(gold: str, content: str) -> tuple[str, str | None]:
    """(cell, target) of one replayed search: the cell of gold's ranks, or PARENT_CELL when only a direct parent of
    gold is shown (that parent the target); target None when neither is shown."""
    names, markers = shown(content)
    if gold in names or gold in markers:
        cell = rank_cell(gold, names, *NAME_CELLS) + "|" + rank_cell(gold, markers, *MARKER_CELLS)
        return cell, gold
    parent = next((i for i in dict.fromkeys(names + markers) if CL.grade(gold, i) == "parent_1hop"), None)
    return (PARENT_CELL, parent) if parent else ("none", None)


def answer_message(target: str) -> dict:
    return {
        "role": "assistant",
        "content": json.dumps({"cell_type": CL.label(target), "cl_id": target}),
        "thinking": "",
    }


def first_search(trace: list) -> dict | None:
    """The arguments of a trajectory's first call when it is a search_cl with a text query."""
    if not trace or trace[0]["tool"] != "search_cl":
        return None
    args = trace[0]["args"]
    return args if isinstance(args, dict) and isinstance(args.get("query"), str) and args["query"].strip() else None


def context_key(item_id: str, args: dict) -> str:
    return item_id + "|" + json.dumps(args, sort_keys=True)


class Builder:
    def __init__(self, data: Path, v3_run: Path, v3b: Path):
        self.views = {x["item_id"]: x for x in read_jsonl(data / "sft/views.jsonl")}
        self.pool_dir = data / "grpo/rollouts_sftv2_602"
        self.pool_items = {x["item_id"]: x for x in read_jsonl(self.pool_dir / "items.jsonl")}
        self.train_v2 = read_jsonl(data / "sft/v2/train_v2.jsonl")
        self.v3_run = v3_run
        self.v3b = read_jsonl(v3b)
        self.items_dir = data / "items"
        self.inputs = {
            "train_v2": sha256(data / "sft/v2/train_v2.jsonl"),
            "views": sha256(data / "sft/views.jsonl"),
            "pool_items": sha256(self.pool_dir / "items.jsonl"),
            "train_v3b": sha256(v3b),
            "knn_reference": sha256(CL.REFERENCE_JSONL),
        }
        self.cache = {}

    def replay(self, source: str, item: dict, args: dict, call_id: str) -> dict:
        """One search call on ``item`` replayed on run_eval: its context record."""
        key = context_key(item["item_id"], args)
        if key not in self.cache:
            call = search_call(call_id, args)
            content = tool_content(call, item)
            self.cache[key] = (content, *outcome(item["cl_id"], content))
        content, cell, target = self.cache[key]
        return {
            "source": source,
            "item_id": item["item_id"],
            "args": args,
            "call_id": call_id,
            "content": content,
            "cell": cell,
            "target": target,
        }

    def teacher(self) -> tuple[list[dict], list[dict], list[dict]]:
        """(trajectories answered without a parent lookup, parent-path trajectories, the former's answer contexts):
        SFT v2's teacher trajectories with their first search replayed."""
        cell = [r for r in self.train_v2 if r["source"] == "cellannotator"]
        # A trained call keeps its analysis; the history of a later row has dropped it.
        calls = {r["row_id"]: r["messages"][-1] for r in cell if r["turn"] != "answer"}
        search, parents, contexts = [], [], []
        for row in (r for r in cell if r["turn"] == "answer"):
            view = self.views[row["row_id"].split(":")[1]]
            messages = list(row["messages"])
            for index in (2, 4):
                trained = calls.get(f"cellannotator:{view['item_id']}:{index}")
                if trained is not None:
                    if trained["tool_calls"] != messages[index]["tool_calls"]:
                        raise ValueError(f"{row['row_id']}: turn {index} differs from its own row")
                    messages[index] = trained
            call = messages[2]["tool_calls"][0]
            args = json.loads(call["function"]["arguments"])
            context = self.replay("teacher", view, args, call["id"])
            replayed = [*messages[:3], {**messages[3], "content": context["content"]}, *messages[4:]]
            trajectory = {"view": view, "messages": replayed, "context": context}
            if len(messages) == 5:
                if json.loads(messages[4]["content"])["cl_id"] != view["cl_id"]:
                    raise ValueError(f"{row['row_id']}: a teacher answer without a parent lookup is not gold")
                search.append(trajectory)
                contexts.append(context | {"answer": messages[4]})
            else:
                parents.append(trajectory)
        return search, parents, contexts

    def rollout_contexts(self, source: str, paths: list[Path], items: dict) -> tuple[list[dict], Counter]:
        """(distinct search contexts, rollouts per context) of one source's first search calls."""
        counts, first = Counter(), {}
        for path in paths:
            for t in read_jsonl(path):
                args = None if t.get("error") else first_search(t["trace"])
                if args is None:
                    continue
                key = context_key(t["item_id"], args)
                counts[key] += 1
                first.setdefault(key, (t["item_id"], args))
        contexts = []
        for key, (item_id, args) in sorted(first.items()):
            call_id = f"call_{source}_{hashlib.sha1(key.encode()).hexdigest()[:12]}"
            contexts.append(self.replay(source, items[item_id], args, call_id))
        return contexts, counts

    def build(self, out: Path) -> dict:
        rng = random.Random(SEED)
        search, parents, teacher = self.teacher()
        pool, pool_counts = self.rollout_contexts(
            "pool", sorted(self.pool_dir.glob("seed*/trajectories.jsonl")), self.pool_items
        )
        base, _ = self.rollout_contexts(
            "base", sorted(self.v3_run.glob("shard*/samples/seed*/trajectories.jsonl")), self.views
        )
        by_key = {context_key(c["item_id"], c["args"]): c for c in pool}
        weights = Counter()
        for key, n in pool_counts.items():
            weights[by_key[key]["cell"]] += n
        reachable = {cell: n for cell, n in weights.items() if cell != "none"}
        total = sum(reachable.values())
        quota = {cell: round(ANSWER_ROWS * n / total) for cell, n in reachable.items()}
        pools = {"pool": pool, "teacher": teacher, "base": base}
        chosen, fill = [], {}
        for cell in sorted(quota):
            order = (
                ("pool", "teacher", "base") if cell.startswith(("name1", "name2-5")) else ("pool", "base", "teacher")
            )
            taken = []
            for source in order:
                candidates = [c for c in pools[source] if c["cell"] == cell]
                rng.shuffle(candidates)
                taken += candidates[: quota[cell] - len(taken)]
            fill[cell] = dict(Counter(c["source"] for c in taken))
            chosen += taken
        answer_keys = {context_key(c["item_id"], c["args"]) for c in chosen if c["source"] == "teacher"}

        rows = []
        for t in search:
            trained = {1, 2} if context_key(t["view"]["item_id"], t["context"]["args"]) in answer_keys else {1}
            rows += self.rows(f"teacher:{t['view']['item_id']}", t["messages"], trained)
        for t in parents:
            rows += self.rows(f"teacher:{t['view']['item_id']}", t["messages"], {2, 3})
        for c in chosen:
            if c["source"] == "teacher":
                continue
            item = self.pool_items[c["item_id"]] if c["source"] == "pool" else self.views[c["item_id"]]
            messages = [
                {"role": "system", "content": run_eval.SYSTEM},
                {
                    "role": "user",
                    "content": run_eval.USER.format(tissue=item["tissue"], genes=", ".join(item["genes"])),
                },
                {"role": "assistant", "tool_calls": [search_call(c["call_id"], c["args"])]},
                {"role": "tool", "tool_call_id": c["call_id"], "content": c["content"]},
                answer_message(c["target"]),
            ]
            rows += self.rows(f"{c['source']}:{c['item_id']}:{c['call_id'][-12:]}", messages, {2})

        cell_rows = rows
        general = [r for r in self.v3b if r["source"] in (ULTRACHAT, HERMES)]
        target = general_share(self.v3b)
        order = list(general)
        rng.shuffle(order)
        cell_characters, general_characters, repeats = (
            sum(map(characters, cell_rows)),
            sum(map(characters, general)),
            [],
        )
        for row in order:
            if general_characters / (general_characters + cell_characters) >= target:
                break
            repeats.append({**row, "row_id": row["row_id"] + ":repeat"})
            general_characters += characters(row)
        all_rows = cell_rows + general + repeats
        if len({r["row_id"] for r in all_rows}) != len(all_rows):
            raise ValueError("row ids repeat")
        leakage = self.audit(search + parents, chosen)
        rng.shuffle(all_rows)
        out.mkdir(parents=True, exist_ok=True)
        write_jsonl(out / "train_v4.jsonl", all_rows)
        write_jsonl(out / "answer_contexts.jsonl", [{k: v for k, v in c.items() if k != "content"} for c in chosen])
        report = {
            "inputs": self.inputs,
            "train_v4_sha256": sha256(out / "train_v4.jsonl"),
            "rows": len(all_rows),
            "rows_by_turn": dict(Counter(r["turn"] for r in cell_rows)),
            "cell_rows": len(cell_rows),
            "general_rows": len(general),
            "general_repeats": len(repeats),
            "general_row_share": round((len(general) + len(repeats)) / len(all_rows), 4),
            "general_character_share": round(general_share(all_rows), 4),
            "v3b_general_character_share": round(target, 4),
            "characters": sum(map(characters, all_rows)),
            "pool_rollout_cells": dict(sorted(weights.items())),
            "answer_quota": dict(sorted(quota.items())),
            "answer_fill_by_source": fill,
            "answers_by_source": dict(Counter(c["source"] for c in chosen)),
            "answers_parent_target": sum(c["cell"] == PARENT_CELL for c in chosen),
            "contexts_available": {
                source: dict(sorted(Counter(c["cell"] for c in cs).items())) for source, cs in pools.items()
            },
            "truncated_tool_replies": sum(
                len(content) == run_eval.TOOL_RESULT_CHARS for content, _, _ in self.cache.values()
            ),
            "leakage": leakage,
        }
        (out / "build_report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        return report

    @staticmethod
    def rows(item_id: str, messages: list[dict], trained: set[int]) -> list[dict]:
        trajectory = {
            "item_id": item_id,
            "source": "cellannotator",
            "messages": messages,
            "tools": run_eval.TOOL_SPECS,
            "trained_assistant_turns": trained,
        }
        return list(sft_rows.assistant_rows(trajectory))

    def audit(self, teacher: list[dict], chosen: list[dict]) -> dict:
        """Overlap of every item a CellAnnotator row is built on with dev and eval: collections, clusters, prompts
        and near-duplicate panels. Raises on any."""
        items = {t["view"]["item_id"]: t["view"] for t in teacher}
        for c in chosen:
            items[c["item_id"]] = self.pool_items.get(c["item_id"]) or self.views[c["item_id"]]
        rows = list(items.values())
        prompts = {run_eval.USER.format(tissue=x["tissue"], genes=", ".join(x["genes"])) for x in rows}
        report = {"items": len(rows)}
        for split in ("dev", "eval"):
            heldout = read_jsonl(self.items_dir / f"{split}_items_all.jsonl")
            report[split] = {
                "collections": len({x["collection_id"] for x in rows} & {x["collection_id"] for x in heldout}),
                "clusters": len({cluster_id(x) for x in rows} & {cluster_id(x) for x in heldout}),
                "prompts": len(
                    prompts & {run_eval.USER.format(tissue=x["tissue"], genes=", ".join(x["genes"])) for x in heldout}
                ),
                "near_duplicate_panels": len(rows) - len(exclude_heldout_marker_matches(rows, heldout)),
            }
            if any(report[split].values()):
                raise ValueError(f"v4 rows overlap {split}: {report[split]}")
        return report


class Replay(BaseHTTPRequestHandler):
    """A chat endpoint that answers each request of an item with its row's assistant turn at the request's length,
    keeping the request that the row's trained answer follows: what run_eval sent for the answer turn."""

    script: dict = {}
    seen: dict = {}
    lock = threading.Lock()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        row = self.script[body["messages"][1]["content"]]
        message = row["messages"][len(body["messages"])]
        if len(body["messages"]) == len(row["messages"]) - 1:
            with self.lock:
                self.seen[row["row_id"]] = body
        reply = {
            "choices": [{"message": message, "finish_reason": "tool_calls" if "tool_calls" in message else "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0},
        }
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def wire_parity(data: Path, build: Path, n: int, out: Path) -> dict:
    """Runs run_eval.py itself (--leave_out_own_collection) against a replay endpoint for up to ``n`` answer rows, one
    per item, every (source, cell) stratum first, and compares the messages, tools and effort it sent for each answer
    turn with the row's history."""
    rows = [
        r for r in read_jsonl(build / "train_v4.jsonl") if r["source"] == "cellannotator" and r["turn"] == "answer"
    ]
    cells = {(c["source"], c["item_id"], c["call_id"]): c["cell"] for c in read_jsonl(build / "answer_contexts.jsonl")}
    random.Random(SEED).shuffle(rows)
    strata = defaultdict(list)
    for row in rows:
        _, source, item_id = row["row_id"].split(":")[:3]
        call_id = row["messages"][2]["tool_calls"][0]["id"]
        strata[(source, cells.get((source, item_id, call_id), "parent path"))].append((row, item_id))
    queue = [entry for key in sorted(strata) for entry in strata[key][:3]]
    queue += [entry for key in sorted(strata) for entry in strata[key][3:]]
    picked, items, prompts = [], {}, set()
    for row, item_id in queue:
        prompt = row["messages"][1]["content"]
        if len(picked) < n and prompt not in prompts and item_id not in items:
            picked.append(row)
            prompts.add(prompt)
            items[item_id] = row
    views = {x["item_id"]: x for x in read_jsonl(data / "sft/views.jsonl")}
    pool = {x["item_id"]: x for x in read_jsonl(data / "grpo/rollouts_sftv2_602/items.jsonl")}
    item_rows = [pool.get(i) or views[i] for i in items]
    Replay.script = {r["messages"][1]["content"]: r for r in picked}
    Replay.seen = {}
    server = ThreadingHTTPServer(("127.0.0.1", 0), Replay)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory() as tmp:
        items_file = Path(tmp) / "items.jsonl"
        write_jsonl(items_file, item_rows)
        run_dir = out / "wire_parity_run"
        code = subprocess.run(
            [
                sys.executable,
                run_eval.__file__,
                "--leave_out_own_collection",
                f"--base_url=http://127.0.0.1:{server.server_address[1]}/v1",
                "--model=replay",
                f"--items={items_file}",
                "--render_items=0",
                "--max_workers=8",
                f"--out_dir={run_dir}",
            ],
            check=False,
            capture_output=True,
            text=True,
        ).returncode
    server.shutdown()
    mismatches = []
    for row in picked:
        sent = Replay.seen.get(row["row_id"])
        if sent is None:
            mismatches.append({"row_id": row["row_id"], "why": "no answer-turn request"})
        elif sent["messages"] != row["messages"][:-1]:
            mismatches.append({"row_id": row["row_id"], "why": "messages differ"})
        elif sent["tools"] != json.loads(row["tools"]) or sent.get("reasoning_effort") != row["reasoning_effort"]:
            mismatches.append({"row_id": row["row_id"], "why": "tools or effort differ"})
    report = {
        "compared": len(picked),
        "equal": len(picked) - len(mismatches),
        "by_source": dict(Counter(r["row_id"].split(":")[1] for r in picked)),
        "strata": len(strata),
        "harness_exit_code": code,
        "mismatches": mismatches[:10],
    }
    (out / "wire_parity.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--data", type=Path, required=True)
    b.add_argument("--v3-run", type=Path, required=True)
    b.add_argument("--v3b", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    w = sub.add_parser("wire-parity")
    w.add_argument("--data", type=Path, required=True)
    w.add_argument("--build", type=Path, required=True)
    w.add_argument("--n", type=int, default=300)
    w.add_argument("--out", type=Path, required=True)
    a = parser.parse_args(argv)
    if a.command == "build":
        report = Builder(a.data, a.v3_run, a.v3b).build(a.out)
    else:
        report = wire_parity(a.data, a.build, a.n, a.out)
    sys.stdout.write(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
