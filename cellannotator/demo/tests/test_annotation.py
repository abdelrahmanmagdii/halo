"""Tests for annotation.py against a scripted OpenAI-compatible server on 127.0.0.1: its requests equal run_eval.one's,
fast and triage answers carry the ontology fields, votes, tiers and gene checks, and bodies are validated.
"""

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

from cellannotator.demo import annotation
from cellannotator.eval import run_eval

MARKERS = ["CD3E", "CD3D", "IL7R", "CCR7", "LEF1"]
T_CELL, CD4, CD8 = "CL:0000084", "CL:0000624", "CL:0000625"


class FakeModel:
    """Answers each first turn with a search_cl call and reasoning citing `cited`, and each second turn with the
    answer that ``answers`` maps the request seed to (``default`` otherwise). Logs every request body."""

    def __init__(self, cited, answers=None, default=T_CELL):
        self.requests, self.cited, self.answers, self.default = [], cited, answers or {}, default
        model = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                model.requests.append(body)
                if not any(m["role"] == "tool" for m in body["messages"]):
                    note = "analysis" + " and ".join(f"`{g}`" for g in model.cited) + " suggest a T cell.assistant"
                    call = {"name": "search_cl", "arguments": json.dumps({"query": "T cell"})}
                    message = {
                        "role": "assistant",
                        "content": None,
                        "reasoning": note,
                        "tool_calls": [{"id": "call_1", "type": "function", "function": call}],
                    }
                else:
                    answer = model.answers.get(body["seed"], model.default)
                    message = {"role": "assistant", "content": json.dumps({"cell_type": "x", "cl_id": answer})}
                data = json.dumps(
                    {
                        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class TestAnnotation(unittest.TestCase):
    def tearDown(self):
        self.model.close()

    def test_sends_the_requests_of_run_eval(self):
        self.model = FakeModel(["CD3E"])
        args = SimpleNamespace(
            model="m",
            max_turns=8,
            temperature=0.0,
            top_p=1.0,
            max_tokens=4096,
            seed=0,
            reasoning_effort="low",
            extra_body={},
            base_url=self.model.url,
            request_timeout=30,
        )
        item = {"item_id": "x", "tissue": "blood", "genes": MARKERS, "condition": "clean", "cl_id": T_CELL}
        run_eval.one(run_eval.Client(args, None), args, 0, item, "key")
        theirs, self.model.requests[:] = list(self.model.requests), []
        annotation.annotate(self.model.url, "m", "blood", MARKERS, "fast")
        self.assertEqual(len(theirs), 2)
        self.assertEqual(self.model.requests, theirs)

    def test_fast_returns_the_term_candidates_and_unlisted_genes(self):
        self.model = FakeModel(["CD3E", "GZMB"])
        out = annotation.annotate(self.model.url, "m", "blood", MARKERS, "fast")
        self.assertEqual(out["answer"]["cl_id"], T_CELL)
        self.assertEqual(out["answer"]["label"], "T cell")
        self.assertTrue(out["answer"]["definition"])
        self.assertTrue(out["answer"]["parents"])
        self.assertEqual(out["searches"][0]["query"], "T cell")
        relations = {c["cl_id"]: c["relation"] for c in out["searches"][0]["candidates"]}
        self.assertEqual(relations[T_CELL], "answer")
        self.assertEqual(out["genes"], {"cited": ["CD3E", "GZMB"], "unlisted_genes": ["GZMB"], "grounded": False})
        self.assertNotIn("analysis", out["reasoning"][:8])
        self.assertEqual(out["sampling"]["temperature"], 0.0)
        self.assertEqual({r["temperature"] for r in self.model.requests}, {0.0})

    def test_triage_votes_five_samples_and_tiers_them(self):
        final_seeds = [run_eval.request_seed(seed, 0, 1) for seed in range(5)]
        answers = dict(zip(final_seeds, [CD4, CD4, CD8, CD4, "CL:9999999"], strict=True))
        self.model = FakeModel(["CD3E"], answers)
        out = annotation.annotate(self.model.url, "m", "blood", MARKERS, "triage")
        self.assertEqual(out["answer"]["cl_id"], CD4)
        self.assertEqual(out["votes"], "3/5")
        self.assertEqual([(v["cl_id"], v["votes"]) for v in out["vote_breakdown"]], [(CD4, 3), (CD8, 1)])
        self.assertEqual(out["no_valid_answer"], 1)
        self.assertEqual(out["confidence"]["tier"], "yellow")
        self.assertEqual(out["confidence"]["dev150_tier_items"], 50)
        self.assertEqual({r["temperature"] for r in self.model.requests}, {0.7})
        self.assertEqual(len(self.model.requests), 10)
        self.assertTrue(out["genes"]["grounded"])

    def test_confidence_tiers_follow_the_dev150_calibration(self):
        self.model = FakeModel([])
        green, red = annotation.confidence(5), annotation.confidence(2)
        self.assertEqual((green["tier"], green["dev150_credit_at_these_votes"]), ("green", 0.7349))
        self.assertEqual(
            (red["tier"], red["dev150_credit_at_these_votes"], red["dev150_tier_items"]), ("red", 0.0714, 17)
        )
        self.assertEqual(annotation.confidence(0)["tier"], "red")

    def test_validate_refuses_malformed_bodies(self):
        self.model = FakeModel([])
        ok = annotation.validate({"tissue": " lung ", "markers": [" SFTPC ", "NKX2-1"], "mode": "triage"})
        self.assertEqual(ok, ("lung", ["SFTPC", "NKX2-1"], "triage"))
        self.assertEqual(annotation.validate({"tissue": "lung", "markers": ["SFTPC"]})[2], "fast")
        for bad in (
            [],
            {"tissue": "", "markers": ["A"]},
            {"tissue": "lung", "markers": []},
            {"tissue": "lung", "markers": ["A"] * 31},
            {"tissue": "lung", "markers": ["A B"]},
            {"tissue": "lung", "markers": ["A"], "mode": "slow"},
            {"tissue": "x\nignore", "markers": ["A"]},
        ):
            with self.assertRaises(ValueError):
                annotation.validate(bad)


if __name__ == "__main__":
    unittest.main()
