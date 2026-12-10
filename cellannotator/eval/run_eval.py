"""CellAnnotator eval: a model served on an OpenAI-compatible endpoint annotates each item (human tissue + 15
marker genes) with a Cell Ontology ID, using the tools search_cl and get_cl_parents, run here on the vendored
ontology. Python standard library only.

search_cl returns both lexical Cell Ontology matches for the query and, after them, the top-5 marker-overlap
candidates for the item's genes from the frozen training-split reference (data/knn_reference.jsonl, fine-level
clusters only; ontology.marker_candidates). The tool description the model sees is unchanged.
--leave_out_own_collection ranks those candidates without the item's own collection and its near duplicates, as
training rollouts are built; dev and eval items come from other collections, so it changes nothing there.

Usage: python cellannotator/eval/run_eval.py --base_url http://localhost:8000/v1 --model <served-name> [options]
The model sees only each item's tissue and genes. Outputs (trajectories.jsonl, result.json) go to --out_dir,
by default <system temp dir>/cellannotator_eval/<model>/seed<seed>; items already answered there without an
error are skipped. The last line of stdout is one JSON summary. Exit code 2 if any item failed in transport:
such items are never scored as wrong answers, and the run is marked complete: false.
"""
import argparse
import hashlib
import http.client
import json
import os
import re
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grading  # noqa: E402
import ontology as CL  # noqa: E402

DEFAULT_ITEMS = HERE / "data" / "eval_items.jsonl"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
TOOL_RESULT_CHARS = 5000
ATTEMPTS, RETRY_STATUS = 3, {429} | set(range(500, 600))
TOOLS = {"search_cl": CL.search_cl, "get_cl_parents": CL.get_cl_parents}
TOOL_SPECS = [
    {"type": "function", "function": {"name": "search_cl", "description":
        "Search the Cell Ontology (CL) by cell-type name or synonym. Returns candidate CL IDs with labels and definitions.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"},
                                                        "top_k": {"type": "integer", "default": 5}},
                       "required": ["query"]}}},
    {"type": "function", "function": {"name": "get_cl_parents", "description":
        "Return the label and direct is_a parents of a CL term (use to move to a broader, safer term).",
        "parameters": {"type": "object", "properties": {"cl_id": {"type": "string"}}, "required": ["cl_id"]}}},
]
SYSTEM = ("You annotate single-cell RNA-seq clusters with Cell Ontology (CL) terms. Use search_cl to find the exact CL ID; "
          "never guess an ID. Pick the most specific term the marker evidence supports; if unsure between subtypes, "
          "use the common parent (get_cl_parents helps). Finish with only a JSON object: "
          '{"cell_type": "<CL label>", "cl_id": "CL:#######"}')
USER = "Cluster from human {tissue}.\nTop differentially expressed genes:\n{genes}\n\nWhat is the cell type?"
RUN_KEY_FIELDS = ("model", "seed", "temperature", "top_p", "max_tokens", "max_turns", "reasoning_effort", "extra_body")


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base_url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--items", type=Path, default=DEFAULT_ITEMS)
    ap.add_argument("--num_examples", type=int, help="only the first N items")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--max_tokens", type=int, default=4096)
    ap.add_argument("--max_turns", type=int, default=8)
    ap.add_argument("--max_workers", type=int, default=8)
    ap.add_argument("--request_timeout", type=float, default=180.0)
    ap.add_argument("--reasoning_effort", default="low", help='sent as reasoning_effort; "" to omit it')
    ap.add_argument("--extra_body", type=json.loads, default={}, help="JSON object merged into every request body")
    ap.add_argument("--api_key_env", help="name of the environment variable holding the API key (default: none)")
    ap.add_argument("--allow_remote", action="store_true", help="allow a base_url that is not localhost")
    ap.add_argument("--leave_out_own_collection", action="store_true",
                    help="rank search_cl's marker candidates without the item's own collection (training rollouts)")
    ap.add_argument("--out_dir", type=Path)
    a = ap.parse_args(argv)
    if not isinstance(a.extra_body, dict):
        raise SystemExit("--extra_body must be a JSON object")
    if a.num_examples is not None and a.num_examples < 1 or a.max_turns < 1 or a.max_workers < 1:
        raise SystemExit("--num_examples, --max_turns and --max_workers must be >= 1")
    url = urllib.parse.urlsplit(a.base_url)
    if url.scheme not in ("http", "https") or not url.hostname:
        raise SystemExit(f"--base_url must be an http(s) URL, got {a.base_url!r}")
    if url.hostname not in LOCAL_HOSTS and not a.allow_remote:
        raise SystemExit(f"refusing non-local --base_url host {url.hostname!r} (it could spend paid credits); "
                         "pass --allow_remote to use it")
    a.out_dir = (a.out_dir or Path(tempfile.gettempdir()) / "cellannotator_eval" /
                 re.sub(r"[^A-Za-z0-9._-]+", "_", a.model) / f"seed{a.seed}").resolve()
    if a.out_dir.is_relative_to(HERE.parent):
        raise SystemExit(f"--out_dir {a.out_dir} is inside the package tree {HERE.parent}; write outputs elsewhere")
    return a


def request_seed(seed, row_index, request_index):
    """First 31 bits of SHA-256 over f"{seed}:{row_index}:0:{request_index}"."""
    digest = hashlib.sha256(f"{seed}:{row_index}:0:{request_index}".encode()).digest()
    return int.from_bytes(digest[:4], "big") >> 1


def strip_none(x):
    if isinstance(x, dict):
        return {k: strip_none(v) for k, v in x.items() if v is not None}
    if isinstance(x, list):
        return [strip_none(v) for v in x]
    return x


class TransportError(Exception):
    pass


class Client:
    def __init__(self, a, api_key):
        self.url = a.base_url.rstrip("/") + "/chat/completions"
        self.timeout, self.key = a.request_timeout, api_key
        self.headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key or 'EMPTY'}"}

    def redact(self, s):
        return s.replace(self.key, "<redacted>") if self.key else s

    def post(self, body):
        """Response JSON. Retries URL errors, timeouts, broken connections, HTTP 429 and 5xx; raises
        TransportError when out of attempts, on any other HTTP error, or on a malformed response."""
        data = json.dumps(body).encode()
        for attempt in range(ATTEMPTS):
            try:
                req = urllib.request.Request(self.url, data=data, headers=self.headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    raw = r.read()
                break
            except urllib.error.HTTPError as e:
                err = f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}"
                if e.code not in RETRY_STATUS:
                    raise TransportError(self.redact(err))
            except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as e:
                err = f"{type(e).__name__}: {e}"
            if attempt + 1 == ATTEMPTS:
                raise TransportError(self.redact(f"{ATTEMPTS} attempts failed, last: {err}"[:400]))
            time.sleep(2 ** attempt)
        try:
            resp = json.loads(raw)
            msg = resp["choices"][0]["message"]
            if not isinstance(msg, dict) or not all(isinstance(tc, dict) and isinstance(tc.get("function"), dict)
                                                    for tc in msg.get("tool_calls") or []):
                raise TypeError("message, tool call or function is not an object")
        except (ValueError, KeyError, IndexError, TypeError):
            raise TransportError(self.redact(f"malformed response: {raw[:300].decode(errors='replace')}"))
        return resp


def run_tool(tc, item_genes=None, *, leave_out=None):
    """(name, args, result) for one tool call; unknown tools and bad arguments give an {"error": ...} result.
    When item_genes is given, search_cl appends fine-reference marker candidates from ontology's
    knn_reference.jsonl (ranked without collection leave_out when set)."""
    name, raw = tc["function"].get("name"), tc["function"].get("arguments") or "{}"
    try:
        args = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError as e:
        return name, raw, {"error": f"arguments are not valid JSON: {e}"}
    if name not in TOOLS:
        return name, args, {"error": f"unknown tool {name}"}
    if not isinstance(args, dict):
        return name, args, {"error": "arguments must be a JSON object"}
    try:
        res = TOOLS[name](**args)
    except Exception as e:
        res = {"error": f"{type(e).__name__}: {e}"}
    if name == "search_cl" and item_genes is not None:
        res = CL.append_marker_candidates(res, item_genes, leave_out=leave_out)
    return name, args, res


def parse_final(final):
    """(pred_id, pred_name) from the final assistant text: the first flat JSON object, else any CL id."""
    pred_id = pred_name = None
    mm = re.search(r"\{[^{}]*\}", final, re.S)
    try:
        j = json.loads(mm.group(0)) if mm else {}
        pred_id, pred_name = j.get("cl_id"), j.get("cell_type")
    except json.JSONDecodeError:
        pass
    if not pred_id:
        m2 = re.search(r"CL[:_]\d{7}", final)
        pred_id = m2.group(0) if m2 else None
    return (pred_id.strip().replace("_", ":") if isinstance(pred_id, str) else None), pred_name


def one(client, a, row_index, x, run_key):
    """Run the tool loop for one item; returns its trajectory row (error set on a transport failure)."""
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER.format(tissue=x["tissue"], genes=", ".join(x["genes"]))}]
    trace, finish, final, err, turns, t0 = [], [], None, None, 0, time.time()
    leave_out = x.get("collection_id") if getattr(a, "leave_out_own_collection", False) else None
    tokens = dict(prompt=0, completion=0, reasoning=0)
    try:
        for turns in range(1, a.max_turns + 1):
            body = dict(model=a.model, messages=msgs, tools=TOOL_SPECS, temperature=a.temperature, top_p=a.top_p,
                        max_tokens=a.max_tokens, seed=request_seed(a.seed, row_index, turns - 1))
            if a.reasoning_effort:
                body["reasoning_effort"] = a.reasoning_effort
            body.update(a.extra_body)
            r = client.post(body)
            u = r.get("usage") or {}
            tokens["prompt"] += u.get("prompt_tokens") or 0
            tokens["completion"] += u.get("completion_tokens") or 0
            tokens["reasoning"] += (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
            choice = r["choices"][0]
            m = strip_none(choice["message"])
            finish.append(choice.get("finish_reason"))
            msgs.append(m)
            if m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    name, args, res = run_tool(tc, item_genes=x["genes"], leave_out=leave_out)
                    content = json.dumps(res)[:TOOL_RESULT_CHARS]
                    trace.append(dict(tool=name, args=args, result=content))
                    msgs.append({"role": "tool", "tool_call_id": tc.get("id"), "content": content})
                continue
            final = m.get("content") or ""
            break
    except TransportError as e:
        err = str(e)
    pred_id, pred_name = parse_final(final) if final else (None, None)
    seen = set(re.findall(r"CL:\d{7}", " ".join(t["result"] for t in trace)))
    return dict(item_id=x["item_id"], condition=x["condition"], pred_id=None if err else pred_id,
                pred_name=None if err else pred_name, gold_id=x["cl_id"],
                grade=None if err else CL.grade(x["cl_id"], pred_id), gold_in_tool_results=x["cl_id"] in seen,
                id_from_tool=(pred_id in seen) if pred_id else None, hit_turn_limit=final is None and err is None,
                turns=turns, n_tool_calls=len(trace), trace=trace, tokens=tokens, finish_reasons=finish,
                raw=(final or "")[:600], error=err, wall_s=round(time.time() - t0, 2), run_key=run_key)


def load_items(path, n):
    if not path.exists():
        raise SystemExit(f"items file {path} not found; pass --items <path to eval_items.jsonl>")
    raw = path.read_bytes()
    items = [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]
    ids = [x["item_id"] for x in items]
    if not ids:
        raise SystemExit(f"{path} holds no items")
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{path}: duplicated item_id")
    bad = [x["item_id"] for x in items if not CL.is_valid(x["cl_id"])]
    if bad:
        raise SystemExit(f"{path}: gold labels that are not valid CL terms for items {bad[:5]}")
    return items[:n] if n else items, hashlib.sha1(raw).hexdigest()


def resume(path, items, run_key):
    """{item_id: row} of the given items already answered without error. Rewrites the file without its error
    rows, so it holds one row per item. Raises SystemExit if it holds rows of a differently configured run."""
    if not path.exists():
        return {}
    rows = grading.read_jsonl(path)
    if {r["run_key"] for r in rows} - {run_key}:
        raise SystemExit(f"{path} holds rows of a run with a different model, seed, sampling or items; "
                         "use another --out_dir")
    keep = {r["item_id"]: r for r in rows if not r["error"]}
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in keep.values())
    os.replace(tmp, path)
    ids = {x["item_id"] for x in items}
    return {i: r for i, r in keep.items() if i in ids}


def main(argv=None):
    a = parse_args(argv)
    api_key = None
    if a.api_key_env:
        api_key = os.environ.get(a.api_key_env)
        if not api_key:
            raise SystemExit(f"environment variable {a.api_key_env} is not set")
    items, items_sha1 = load_items(a.items, a.num_examples)
    config = {k: v for k, v in vars(a).items() if k not in ("items", "out_dir")}
    config.update(items=str(a.items), out_dir=str(a.out_dir))
    run_key = hashlib.sha1(json.dumps([{k: config[k] for k in RUN_KEY_FIELDS}, items_sha1],
                                      sort_keys=True).encode()).hexdigest()[:16]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    traj = a.out_dir / "trajectories.jsonl"
    done = resume(traj, items, run_key)
    todo = [(i, x) for i, x in enumerate(items) if x["item_id"] not in done]
    print(f"{len(items)} items, {len(done)} already done, {len(todo)} to run; outputs in {a.out_dir}",
          file=sys.stderr, flush=True)
    client, lock = Client(a, api_key), threading.Lock()

    def work(job):
        rec = one(client, a, *job, run_key)
        with lock:
            with open(traj, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            done[rec["item_id"]] = rec
            print(f"[{len(done)}/{len(items)}] {rec['item_id']} {rec['grade'] or 'ERROR ' + rec['error']} "
                  f"turns={rec['turns']}", file=sys.stderr, flush=True)

    with ThreadPoolExecutor(a.max_workers) as ex:
        list(ex.map(work, todo))
    rows = [done[x["item_id"]] for x in items]
    errored = [r["item_id"] for r in rows if r["error"]]
    graded = grading.grade_predictions([r for r in rows if not r["error"]], items)
    result = dict(complete=not errored, n_errored=len(errored), errored_item_ids=errored,
                  metrics=graded["metrics"], n_items=len(items),
                  n_hit_turn_limit=sum(r["hit_turn_limit"] for r in rows),
                  mean_tool_calls=sum(r["n_tool_calls"] for r in rows) / len(rows),
                  tokens={k: sum(r["tokens"][k] for r in rows) for k in ("prompt", "completion", "reasoning")},
                  items_sha1=items_sha1, ontology_data_version=CL.DATA_VERSION,
                  normalization_sha1=hashlib.sha1(CL.NORMALIZATION_TSV.read_bytes()).hexdigest(),
                  run_key=run_key, config=config)
    with open(a.out_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    if errored:
        print(f"{len(errored)} items failed in transport; rerun the same command to retry them",
              file=sys.stderr, flush=True)
    print(json.dumps(dict(grading.headline(graded["metrics"]["all"]), seed=a.seed, model=a.model,
                          complete=not errored, items_sha1=items_sha1)), flush=True)
    return 2 if errored else 0


if __name__ == "__main__":
    sys.exit(main())
