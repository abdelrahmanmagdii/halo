"""Tests for the served-turn checks and run_eval_checked.py. Run: python -I cellannotator/eval/tests/test_served_turns.py
Responses are written the way Halo's vLLM image returns gpt-oss turns; the only server is a mock on 127.0.0.1."""

import http.server
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

EVAL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EVAL))
import ontology as CL  # noqa: E402
import run_eval  # noqa: E402
import run_eval_checked  # noqa: E402
import served_turns as ST  # noqa: E402

T = "CL:0000084"
TOOLS = {"search_cl", "get_cl_parents"}
ANSWER = json.dumps({"cell_type": "T cell", "cl_id": T})
WHY = "`CD3E` and `CD2` point to a T cell."


def call_message(name="search_cl", arguments='{"query": "T cell"}', reasoning=f"analysis{WHY}assistant", content=None):
    call = {"id": "call_1", "type": "function", "function": {"name": name, "arguments": arguments}}
    return {"role": "assistant", "content": content, "reasoning": reasoning, "tool_calls": [call]}


def final_message(content=ANSWER, reasoning="analysis"):
    return {"role": "assistant", "content": content, "reasoning": reasoning, "tool_calls": []}


def exchange(message, finish=None, messages=()):
    finish = finish or ("tool_calls" if message.get("tool_calls") else "stop")
    request = {"model": "m", "messages": list(messages), "tools": run_eval.TOOL_SPECS, "seed": 0}
    return {"request": request, "response": {"choices": [{"message": message, "finish_reason": finish}]}}


def inspect(message, finish=None):
    return ST.inspect_response("item a turn 1", exchange(message, finish), TOOLS)


def kinds(faults):
    return [fault.kind for fault in faults]


class TestInspectResponse(unittest.TestCase):
    def test_a_justified_call_is_whole(self):
        self.assertEqual(inspect(call_message()), ("analysis+call", "text", []))

    def test_a_call_without_analysis(self):
        self.assertEqual(inspect(call_message(reasoning=None)), ("call", "none", []))

    def test_a_name_with_the_channel_word_glued_on_is_a_parse_fault(self):
        _, _, faults = inspect(call_message(name="search_clcommentary"))
        self.assertEqual(kinds(faults), ["parse"])
        self.assertIn("search_clcommentary", faults[0].text)

    def test_arguments_that_are_not_an_object_are_a_parse_fault(self):
        for arguments in ("{query: T cell}", '"{\\"query\\": \\"T cell\\"}"', None):
            _, _, faults = inspect(call_message(arguments=arguments))
            self.assertEqual(kinds(faults), ["parse"], arguments)

    def test_arguments_the_server_wrapped_are_a_format_fault(self):
        _, _, faults = inspect(call_message(arguments='{"_raw": "{query: T cell}"}'))
        self.assertEqual(kinds(faults), ["format"])

    def test_text_beside_a_call_means_the_turn_ran_past_its_stop(self):
        _, _, faults = inspect(call_message(content=ANSWER))
        self.assertEqual(kinds(faults), ["parse"])
        self.assertIn("ran past <|call|>", faults[0].text)

    def test_a_call_cut_by_the_token_limit_is_a_parse_fault(self):
        _, _, faults = inspect(call_message(), finish="length")
        self.assertEqual(kinds(faults), ["parse"])

    def test_an_answer_after_an_empty_analysis_segment_is_whole(self):
        self.assertEqual(inspect(final_message()), ("final", "empty", []))

    def test_an_answer_with_no_analysis_channel_is_whole(self):
        self.assertEqual(inspect(final_message(reasoning=None)), ("final", "none", []))

    def test_an_answer_after_analysis_text(self):
        self.assertEqual(inspect(final_message(reasoning=f"analysis{WHY}")), ("analysis+final", "text", []))

    def test_a_repeated_analysis_segment_is_a_format_fault(self):
        shape, state, faults = inspect(final_message(reasoning="analysisassistantanalysis"))
        self.assertEqual((shape, state, kinds(faults)), ("final", "empty", ["format"]))
        self.assertIn("2 analysis segments", faults[0].text)
        shape, state, faults = inspect(call_message(reasoning=f"analysisassistantanalysis{WHY}assistant"))
        self.assertEqual((shape, state, kinds(faults)), ("analysis+call", "text", ["format"]))

    def test_an_answer_left_in_the_analysis_is_a_parse_fault(self):
        _, _, faults = inspect(final_message(content=None, reasoning=f"analysis{ANSWER}"))
        self.assertEqual(kinds(faults), ["parse"])
        self.assertIn("no answer text", faults[0].text)

    def test_channel_text_in_the_answer_is_a_parse_fault(self):
        for content in (
            f"analysisassistantfinal{ANSWER}",
            f"<|channel|>final<|message|>{ANSWER}",
            f"analysis{ANSWER}",
        ):
            _, _, faults = inspect(final_message(content=content, reasoning=None))
            self.assertEqual(kinds(faults), ["parse"], content)

    def test_channel_text_in_the_analysis_is_a_parse_fault(self):
        _, _, faults = inspect(final_message(reasoning="analysisto=functions.search_cl json{}"))
        self.assertEqual(kinds(faults), ["parse"])

    def test_prose_around_the_answer_is_a_format_fault(self):
        for content in (f"The cell type is {ANSWER}", '{"cell_type": "T cell", "cl_id": "T cell"}', "{}"):
            _, _, faults = inspect(final_message(content=content))
            self.assertEqual(kinds(faults), ["format"], content)

    def test_an_answer_cut_by_the_token_limit_is_a_format_fault(self):
        _, _, faults = inspect(final_message(), finish="length")
        self.assertEqual(kinds(faults), ["format"])


def row(**changes):
    step = {"tool": "search_cl", "args": {"query": "T cell"}, "result": json.dumps([{"cl_id": T}])}
    base = {"item_id": "a", "error": None, "trace": [step], "hit_turn_limit": False, "turns": 2, "pred_id": T}
    return base | changes


class TestInspectTrajectory(unittest.TestCase):
    exchanges = [exchange(call_message()), exchange(final_message())]

    def test_a_row_that_holds_what_was_returned(self):
        self.assertEqual(ST.inspect_trajectory(row(), self.exchanges), [])

    def test_a_transport_error_is_a_parse_fault(self):
        self.assertEqual(kinds(ST.inspect_trajectory(row(error="HTTP 400: bad"), [])), ["parse"])

    def test_a_call_run_with_other_arguments_is_a_parse_fault(self):
        other = {"tool": "search_cl", "args": {"query": "B cell"}, "result": "[]"}
        self.assertEqual(kinds(ST.inspect_trajectory(row(trace=[other]), self.exchanges)), ["parse"])

    def test_a_prediction_that_is_not_the_answers_id_is_a_parse_fault(self):
        faults = ST.inspect_trajectory(row(pred_id=None), self.exchanges)
        self.assertEqual(kinds(faults), ["parse"])
        self.assertIn(T, faults[0].text)

    def test_a_tool_error_and_the_turn_limit_are_format_faults(self):
        failed = {
            "tool": "search_cl",
            "args": {"query": "T cell"},
            "result": json.dumps({"error": "TypeError: top_k"}),
        }
        self.assertEqual(kinds(ST.inspect_trajectory(row(trace=[failed]), self.exchanges)), ["format"])
        limited = row(hit_turn_limit=True, pred_id=None)
        self.assertEqual(kinds(ST.inspect_trajectory(limited, self.exchanges[:1])), ["format"])


def rendered(arguments='{"query": "T cell"}', analysis="", effort="low", tail=ST.GENERATION_PROMPT):
    return (
        f"<|start|>system<|message|>Reasoning: {effort}<|end|><|start|>user<|message|>Q<|end|>{analysis}"
        f"<|start|>assistant to=functions.search_cl<|channel|>commentary json<|message|>{arguments}<|call|>"
        f'<|start|>functions.search_cl to=assistant<|channel|>commentary<|message|>"[]"<|end|>{tail}'
    )


class TestInspectRenderedPrompt(unittest.TestCase):
    request = exchange(final_message(), messages=[{"role": "user", "content": "Q"}, call_message()])["request"]

    def inspect(self, prompt, effort="low"):
        return ST.inspect_rendered_prompt("item a rendered prompt", prompt, self.request, effort)

    def test_a_replayed_call_shown_whole(self):
        self.assertEqual(self.inspect(rendered()), (0, []))

    def test_a_clean_replayed_analysis_is_counted(self):
        analysis = f"<|start|>assistant<|channel|>analysis<|message|>{WHY}<|end|>"
        self.assertEqual(self.inspect(rendered(analysis=analysis)), (1, []))

    def test_a_replayed_analysis_with_the_channel_words_is_a_fault(self):
        analysis = f"<|start|>assistant<|channel|>analysis<|message|>analysis{WHY}assistant<|end|>"
        count, faults = self.inspect(rendered(analysis=analysis))
        self.assertEqual((count, kinds(faults)), (1, ["parse"]))

    def test_double_encoded_arguments_are_a_fault(self):
        _, faults = self.inspect(rendered(arguments=json.dumps('{"query": "T cell"}')))
        self.assertEqual(kinds(faults), ["parse"])
        self.assertIn("the prompt shows the calls", faults[0].text)

    def test_a_dropped_call_is_a_fault(self):
        prompt = f"<|start|>system<|message|>Reasoning: low<|end|>{ST.GENERATION_PROMPT}"
        self.assertEqual(kinds(self.inspect(prompt)[1]), ["parse"])

    def test_an_ignored_effort_and_a_missing_generation_prompt_are_faults(self):
        self.assertEqual(kinds(self.inspect(rendered(effort="medium"))[1]), ["parse"])
        self.assertEqual(kinds(self.inspect(rendered(tail=""))[1]), ["parse"])
        self.assertEqual(self.inspect(rendered(effort="medium"), effort=""), (0, []))


class TestInspectRun(unittest.TestCase):
    attempts = {"a": [exchange(call_message()), exchange(final_message())]}

    def run_report(self, required=(), attempts=None, rows=None):
        return ST.inspect_run(attempts or self.attempts, rows or {"a": row()}, {}, TOOLS, "low", required)

    def test_counts_and_examples(self):
        report = self.run_report(required=("analysis+call", "final"))
        self.assertEqual(dict(report.shapes), {"analysis+call": 1, "final": 1})
        self.assertEqual(dict(report.final_analysis), {"empty": 1})
        self.assertEqual(report.faults, [])
        self.assertTrue(ST.summarize(report)["clean"])
        lines = ST.format_report(report)
        self.assertEqual(lines[-1], "faults: none")
        self.assertTrue(
            any(line.startswith("[final] ") and ANSWER[:20] in json.loads(line[8:])["content"] for line in lines)
        )

    def test_a_required_shape_never_seen_fails_the_run(self):
        report = self.run_report(required=("analysis+final",))
        self.assertEqual(kinds(report.blocking), ["coverage"])
        self.assertFalse(ST.summarize(report)["clean"])

    def test_format_faults_do_not_fail_the_run(self):
        attempts = {"a": [exchange(call_message()), exchange(final_message(content=f"It is {ANSWER}"))]}
        report = self.run_report(attempts=attempts)
        self.assertEqual((kinds(report.faults), report.blocking), (["format"], []))

    def test_an_item_answered_by_an_unrecorded_run_is_counted_not_checked(self):
        report = self.run_report(rows={"a": row(), "b": row(item_id="b")})
        self.assertEqual((report.unrecorded_items, report.faults), (1, []))

    def test_a_prompt_the_server_did_not_render_is_a_parse_fault(self):
        report = ST.inspect_run(self.attempts, {"a": row()}, {"a": RuntimeError("HTTP 404")}, TOOLS, "low", ())
        self.assertEqual(kinds(report.blocking), ["parse"])


class Mock(http.server.BaseHTTPRequestHandler):
    """A chat server that calls search_cl once and then answers, with /tokenize and /detokenize."""

    answer = ANSWER
    arguments_in_prompt = staticmethod(lambda arguments: arguments)
    tokenized = None

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/chat/completions":
            answered = body["messages"][-1]["role"] == "tool"
            message = final_message(content=type(self).answer) if answered else call_message()
            finish = "stop" if answered else "tool_calls"
            payload = {"choices": [{"message": message, "finish_reason": finish}], "usage": {}}
        elif self.path == "/tokenize":
            type(self).tokenized = body
            payload = {"tokens": [1, 2, 3]}
        elif self.path == "/detokenize":
            sent = type(self).tokenized
            calls = [m["tool_calls"][0]["function"] for m in sent["messages"] if m.get("tool_calls")]
            payload = {
                "prompt": "".join(
                    [f"<|start|>system<|message|>Reasoning: {sent['chat_template_kwargs']['reasoning_effort']}<|end|>"]
                    + [
                        f"<|start|>assistant to=functions.{c['name']}<|channel|>commentary json<|message|>"
                        f"{type(self).arguments_in_prompt(c['arguments'])}<|call|>"
                        for c in calls
                    ]
                    + [ST.GENERATION_PROMPT]
                )
            }
        else:
            self.send_error(404)
            return
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class TestRunEvalChecked(unittest.TestCase):
    def setUp(self):
        self.post = run_eval.Client.post
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Mock)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.tmp = tempfile.TemporaryDirectory()
        self.items = Path(self.tmp.name) / "items.jsonl"
        items = [
            {
                "item_id": i,
                "cl_id": T,
                "cl_name": CL.label(T),
                "condition": "clean",
                "collection_id": f"c{i}",
                "dataset_id": f"d{i}",
                "tissue": "blood",
                "tissue_general": "blood",
                "genes": [f"G{i}{n}" for n in range(15)],
            }
            for i in ("a", "b")
        ]
        self.items.write_text("".join(json.dumps(x) + "\n" for x in items), encoding="utf-8")
        Mock.answer, Mock.arguments_in_prompt = ANSWER, staticmethod(lambda arguments: arguments)

    def tearDown(self):
        run_eval.Client.post = self.post
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def run_checked(self, name, *extra):
        out = Path(self.tmp.name) / name
        port = self.server.server_address[1]
        code = run_eval_checked.main(
            [
                *extra,
                "--base_url",
                f"http://127.0.0.1:{port}/v1",
                "--model",
                "m",
                "--items",
                str(self.items),
                "--out_dir",
                str(out),
                "--max_workers",
                "2",
            ]
        )
        return code, out, json.loads((out / "parse_check.json").read_text())

    def test_a_clean_run_records_renders_and_passes(self):
        code, out, check = self.run_checked("clean", "--require", "analysis+call,final", "--render_items", "1")
        self.assertEqual(code, 0)
        self.assertEqual(check["turn_shapes"], {"analysis+call": 2, "final": 2})
        self.assertEqual(check["final_analysis"], {"empty": 2})
        self.assertEqual((check["faults"], check["clean"], check["context_analyses"]), ([], True, {"a": 0}))
        exchanges = [json.loads(line) for line in (out / "exchanges.jsonl").read_text().splitlines()]
        self.assertEqual(len(exchanges), 4)
        self.assertEqual(exchanges[-1]["request"]["messages"][-1]["role"], "tool")
        self.assertEqual(Mock.tokenized["chat_template_kwargs"], {"reasoning_effort": "low"})
        self.assertTrue(Mock.tokenized["add_generation_prompt"])
        prompts = [json.loads(line) for line in (out / "rendered_prompts.jsonl").read_text().splitlines()]
        self.assertEqual([p["item_id"] for p in prompts], ["a"])
        self.assertIn('json<|message|>{"query": "T cell"}<|call|>', prompts[0]["prompt"])
        self.assertTrue(json.loads((out / "result.json").read_text())["complete"])

    def test_channel_text_in_an_answer_fails_the_run(self):
        Mock.answer = f"analysisassistantfinal{ANSWER}"
        code, _, check = self.run_checked("residue")
        self.assertEqual(code, run_eval_checked.BLOCKING_EXIT_CODE)
        self.assertEqual({fault["kind"] for fault in check["faults"]}, {"parse"})
        self.assertFalse(check["clean"])

    def test_double_encoded_arguments_in_the_rendered_prompt_fail_the_run(self):
        Mock.arguments_in_prompt = staticmethod(json.dumps)
        code, _, check = self.run_checked("double", "--render_items", "2")
        self.assertEqual(code, run_eval_checked.BLOCKING_EXIT_CODE)
        self.assertEqual(
            [fault["where"] for fault in check["faults"]], ["item a rendered prompt", "item b rendered prompt"]
        )

    def test_a_shape_the_run_never_saw_fails_it(self):
        code, _, check = self.run_checked("coverage", "--require", "analysis+final", "--render_items", "0")
        self.assertEqual(code, run_eval_checked.BLOCKING_EXIT_CODE)
        self.assertEqual([fault["kind"] for fault in check["faults"]], ["coverage"])

    def test_an_unknown_shape_is_refused(self):
        with self.assertRaises(SystemExit):
            run_eval_checked.main(["--require", "thinking", "--base_url", "http://127.0.0.1:1/v1", "--model", "m"])

    def test_a_retried_item_is_checked_on_its_last_attempt(self):
        items = [json.loads(line) for line in self.items.read_text().splitlines()]
        first, second = exchange(final_message(content="analysis")), exchange(call_message())
        first["request"]["seed"] = second["request"]["seed"] = run_eval.request_seed(0, 0, 0)
        attempts = run_eval_checked.group_last_attempts([first, second], items, seed=0, max_turns=8)
        self.assertEqual(attempts, {"a": [second]})
        first["request"]["seed"] = 1
        with self.assertRaises(ValueError):
            run_eval_checked.group_last_attempts([first], items, seed=0, max_turns=8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
