"""Tests for score_model.py, the eval_command: it serves with the flags of modal_serve_eval.py, and end to end against
a stand-in `vllm` on PATH that serves a scripted model on 127.0.0.1. Run: python -I cellannotator/eval/tests/test_score_model.py
"""

import ast
import json
import os
import re
import socket
import sys
import tempfile
import unittest
from pathlib import Path

EVAL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EVAL))
import score_model  # noqa: E402

# A `vllm serve <model> --port=N ...` stand-in: /health answers, the first turn calls search_cl, the next answers.
FAKE_VLLM = """
import http.server, json, sys
port = int(next(a for a in sys.argv if a.startswith("--port=")).split("=")[1])
log, mode = sys.argv[-2], sys.argv[-1]

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply(200, {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with open(log, "a") as f:
            f.write(json.dumps(body) + "\\n")
        if mode == "fail":
            return self.reply(500, {"error": "scripted failure"})
        if not any(m["role"] == "tool" for m in body["messages"]):
            call = {"name": "search_cl", "arguments": json.dumps({"query": "T cell"})}
            msg = {"role": "assistant", "content": None, "reasoning": "analysis",
                   "tool_calls": [{"id": "call_1", "type": "function", "function": call}]}
            finish = "tool_calls"
        else:
            msg = {"role": "assistant", "content": json.dumps({"cell_type": "T cell", "cl_id": "CL:0000084"})}
            finish = "stop"
        self.reply(200, {"id": "x", "object": "chat.completion",
                         "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                         "usage": {"prompt_tokens": 10, "completion_tokens": 5}})

http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""


def harness_flags() -> list[str]:
    """SERVE_FLAGS of modal_serve_eval.py, its checkout prefix written as {CHECKOUT}."""
    tree = ast.parse((EVAL / "modal_serve_eval.py").read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "SERVE_FLAGS")
    flags = []
    for element in node.value.elts:
        if isinstance(element, ast.Constant):
            flags.append(element.value)
        else:
            flags.append("".join(v.value if isinstance(v, ast.Constant) else "{CHECKOUT}" for v in element.values))
    return flags


class TestScoreModel(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.log = self.tmp / "requests.jsonl"
        self.path = os.environ["PATH"]

    def tearDown(self):
        os.environ["PATH"] = self.path
        self._tmp.cleanup()

    def install_fake_vllm(self, mode: str) -> None:
        """Puts on PATH a `vllm` that runs FAKE_VLLM with the request log and ``mode`` as its last arguments."""
        bin_dir = self.tmp / "bin"
        bin_dir.mkdir()
        (bin_dir / "fake_vllm.py").write_text(FAKE_VLLM, encoding="utf-8")
        launcher = bin_dir / "vllm"
        launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{bin_dir}/fake_vllm.py" "$@" "{self.log}" {mode}\n')
        launcher.chmod(0o755)
        os.environ["PATH"] = f"{bin_dir}{os.pathsep}{self.path}"

    def score(self, out_dir: Path) -> int:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        argv = ["--model=org/some-model", "--seeds=0,1", "--num_examples=3", f"--port={port}", f"--out_dir={out_dir}"]
        return score_model.main([*argv, f"--items={EVAL / 'data/dev_items.jsonl'}"])

    def test_serves_with_the_flags_of_the_harness(self):
        ours = [flag.replace(str(score_model.REPO), "{CHECKOUT}") for flag in score_model.SERVE_FLAGS]
        self.assertEqual(ours, harness_flags())

    def test_scores_every_seed_and_sends_the_harness_requests(self):
        self.install_fake_vllm("ok")
        out_dir = self.tmp / "out"
        self.assertEqual(self.score(out_dir), 0)
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertTrue(summary["complete"])
        self.assertEqual(sorted(summary["seeds"]), ["0", "1"])
        for run in summary["seeds"].values():
            self.assertEqual((run["exit_code"], run["n_items"], run["n_errored"]), (0, 3, 0))
        requests = [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(requests), 2 * 3 * 2)
        self.assertEqual({r["model"] for r in requests}, {"org-some-model"})
        self.assertEqual({(r["temperature"], r["reasoning_effort"]) for r in requests}, {(0.0, "low")})

    def test_names_the_server_image_when_vllm_is_not_on_path(self):
        os.environ["PATH"] = str(self.tmp)
        with self.assertRaisesRegex(RuntimeError, re.escape(score_model.VLLM_IMAGE)):
            self.score(self.tmp / "out")

    def test_fails_when_a_seed_does_not_complete(self):
        self.install_fake_vllm("fail")
        out_dir = self.tmp / "out"
        self.assertEqual(self.score(out_dir), 1)
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertFalse(summary["complete"])
        self.assertTrue(all(run["n_errored"] == 3 for run in summary["seeds"].values()))


if __name__ == "__main__":
    unittest.main()
