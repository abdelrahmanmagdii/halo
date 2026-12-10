"""Tests for the CellAnnotator eval. Run: python -I cellannotator/eval/tests/test_eval.py
Fixtures are built here from the vendored ontology; the only server is a mock on 127.0.0.1."""
import hashlib
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from collections import Counter
from pathlib import Path

EVAL = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(EVAL), str(EVAL.parent / "datagen")]
import baselines  # noqa: E402
import build_items_v3 as BI  # noqa: E402
import grading  # noqa: E402
import ontology as CL  # noqa: E402
import run_eval  # noqa: E402

T, B, CD4, MATURE_AB_T = "CL:0000084", "CL:0000236", "CL:0000624", "CL:0000791"
NAIVE_CD4 = "CL:0000895"  # a direct child of CD4
KEY = "placeholder-credential-for-tests"


def item(iid, gold, coll, cond="clean", ds=None, genes=None, tissue="lung", tissue_general="lung"):
    return dict(item_id=iid, cl_id=gold, cl_name=CL.label(gold), condition=cond, collection_id=coll,
                dataset_id=ds or f"ds-{iid}", tissue=tissue, tissue_general=tissue_general,
                genes=genes or [f"G{iid}_{i}" for i in range(15)])


def expected_seed(seed, row, req):
    return int(hashlib.sha256(f"{seed}:{row}:0:{req}".encode()).hexdigest()[:8], 16) >> 1


class TestGrade(unittest.TestCase):
    def test_categories(self):
        cases = [(T, T, "exact"), (CD4, MATURE_AB_T, "parent_1hop"), (CD4, NAIVE_CD4, "child_1hop"),
                 (CD4, T, "ancestor_2plus"), (T, CD4, "descendant_2plus"), (CD4, B, "wrong_branch"),
                 (CD4, "CL:0000003", "invalid_or_none"), (CD4, "CL:9999999", "invalid_or_none"),
                 (CD4, "T cell", "invalid_or_none"), (CD4, None, "invalid_or_none")]
        for gold, pred, cat in cases:
            self.assertEqual(CL.grade(gold, pred), cat, (gold, pred))

    def test_normalized_pairs_both_directions(self):
        for gold, pred in [("CL:0001058", "CL:0000784"), ("CL:0000784", "CL:0001058"),
                           ("CL:0019028", "CL:0019026"), ("CL:0019026", "CL:0019028"), ("CL:0000182", "CL:0019029")]:
            self.assertEqual(CL.grade(gold, pred), "exact", (gold, pred))
        self.assertEqual(CL.grade("CL:0001058", "CL:0001056"), "parent_1hop")  # pDC, human -> DC, human

    def test_invalid_gold_raises(self):
        for gold in ("CL:0000003", "CL:9999999", None):
            with self.assertRaises(ValueError):
                CL.grade(gold, T)


class TestColumns(unittest.TestCase):
    def setUp(self):
        self.items = [item("a", T, "c1"), item("b", B, "c2")]

    def test_refuses_row_without_pred_id(self):
        with self.assertRaisesRegex(ValueError, "no 'pred_id'"):
            grading.grade_predictions([{"item_id": "a", "cl_id": T}], self.items)

    def test_refuses_cl_id_that_differs_from_gold(self):
        with self.assertRaisesRegex(ValueError, "differs from the item's gold"):
            grading.grade_predictions([{"item_id": "a", "pred_id": T, "cl_id": B}], self.items)

    def test_refuses_run_record_as_blind_file(self):
        for k in grading.RUN_RECORD_KEYS:
            with self.assertRaisesRegex(ValueError, "run record"):
                grading.grade_predictions([{"item_id": "a", "cl_id": T, k: None}], self.items, pred_field="cl_id")

    def test_gold_cl_id_column_is_not_read_as_prediction(self):
        res = grading.grade_predictions([{"item_id": "a", "pred_id": B, "cl_id": T}], self.items)
        self.assertEqual([r["grade"] for r in res["per_item"]], ["wrong_branch", "invalid_or_none"])

    def test_blind_file_unknown_and_missing_ids(self):
        res = grading.grade_predictions([{"item_id": "b", "cl_id": "CL_0000236"}, {"item_id": "zz", "cl_id": T}],
                                        self.items, pred_field="cl_id")
        self.assertEqual([r["grade"] for r in res["per_item"]], ["invalid_or_none", "exact"])
        self.assertEqual((res["unknown_item_ids"], res["n_predictions"]), (["zz"], 1))

    def test_refuses_duplicates_and_error_rows(self):
        with self.assertRaisesRegex(ValueError, "more than one"):
            grading.grade_predictions([{"item_id": "a", "pred_id": T}] * 2, self.items)
        with self.assertRaisesRegex(ValueError, "run error"):
            grading.grade_predictions([{"item_id": "a", "pred_id": None, "error": "HTTP 500"}], self.items)


# Collection A: three items (three datasets) scored 1, 1, 0.5; collection B: one item scored 0.
TOY = [item("a1", CD4, "A"), item("a2", T, "A"), item("a3", CD4, "A", "noisy"), item("b1", B, "B", "noisy")]
TOY_A = [CD4, T, MATURE_AB_T, None]


class TestMetrics(unittest.TestCase):
    def test_point_estimates(self):
        m, grades = grading.metrics(TOY, TOY_A)
        self.assertEqual(grades, ["exact", "exact", "parent_1hop", "invalid_or_none"])
        a = m["all"]
        self.assertEqual((a["n"], a["n_collections"]), (4, 2))
        self.assertAlmostEqual(a["exact"], 0.5)
        self.assertAlmostEqual(a["weighted"], 2.5 / 4)
        self.assertAlmostEqual(a["on_lineage"], 0.75)
        self.assertAlmostEqual(a["invalid_or_none"], 0.25)
        self.assertEqual(a["wrong_branch"], 0)
        self.assertEqual(a["counts"], dict(exact=2, parent_1hop=1, child_1hop=0, ancestor_2plus=0,
                                           descendant_2plus=0, wrong_branch=0, invalid_or_none=1))
        self.assertEqual((m["clean"]["n"], m["clean"]["weighted"], m["clean"]["n_collections"]), (2, 1.0, 1))
        self.assertAlmostEqual(m["noisy"]["weighted"], 0.25)

    def test_ci_resamples_collections(self):
        # Collection draws AA, AB, BB (p = .25, .5, .25) give 5/6, 2.5/4, 0, so the CI is [0, 5/6]. Resampling
        # items or datasets instead would almost never draw four zeros, so its lower bound would be > 0.
        m, _ = grading.metrics(TOY, TOY_A)
        self.assertEqual(m["all"]["weighted_ci95"][0], 0.0)
        self.assertAlmostEqual(m["all"]["weighted_ci95"][1], 5 / 6)
        self.assertEqual(m["clean"]["weighted_ci95"], [1.0, 1.0])
        self.assertEqual(m["noisy"]["weighted_ci95"], [0.0, 0.5])
        self.assertIsNone(grading.metrics(TOY, TOY_A, n_boot=0)[0]["all"]["weighted_ci95"])

    def test_paired_gap(self):
        b = [None, None, CD4, B]  # per-item a - b: A: 1, 1, -0.5; B: 0 - 1
        g = grading.paired_gap(TOY, TOY_A, b)
        self.assertEqual((g["n"], g["n_collections"]), (4, 2))
        self.assertAlmostEqual(g["gap"], (1 + 1 - 0.5 - 1) / 4)
        self.assertEqual(g["ci95"][0], -1.0)  # draw BB
        self.assertAlmostEqual(g["ci95"][1], 0.5)  # draw AA: 1.5 / 3
        self.assertAlmostEqual(grading.paired_gap(TOY, b, TOY_A)["gap"], -g["gap"])


def ref(cl, coll, markers, tissue="lung", fine=True):
    return dict(dataset_id=f"d-{coll}-{cl}", collection_id=coll, tissue_general=tissue, cl_id=cl, fine=fine,
                markers=markers)


class TestBaselines(unittest.TestCase):
    def test_knn_k_depth_restrict(self):
        q = dict(genes=["g1", "g2", "g3", "g4"], tissue_general="lung")
        r = [ref(T, "c1", ["g1", "g2", "g3", "x1"]),         # 3/5
             ref(B, "c2", ["g1", "g2", "x2", "x3"]),         # 2/6
             ref(B, "c3", ["g1", "g2", "x4"], "liver"),      # 2/5
             ref(CD4, "c4", [f"y{i}" for i in range(15)] + ["g1", "g2", "g3", "g4"])]
        self.assertEqual(baselines.KNN(r, 1, 15, False).predict(q), T)
        self.assertEqual(baselines.KNN(r, 3, 15, False).predict(q), B)       # 2/6 + 2/5 > 3/5
        self.assertEqual(baselines.KNN(r, 3, 15, True).predict(q), T)        # liver cluster excluded
        self.assertEqual(baselines.KNN(r, 1, 25, False).predict(dict(q, genes=[f"y{i}" for i in range(15)] +
                                                                          ["g1"])), CD4)
        self.assertEqual(baselines.KNN(r[2:3], 1, 15, True).predict(q), B)   # no lung cluster: unrestricted

    def test_tissue_majority_uses_fine_labels(self):
        r = [ref(T, "c1", []), ref(B, "c2", []), ref(CD4, "c3", [], fine=False), ref(CD4, "c4", [], fine=False),
             ref(B, "c5", [], "liver")]
        m = baselines.TissueMajority(r)
        self.assertEqual(m.predict(dict(tissue_general="lung")), T)    # T/B tie -> smaller id; CD4 is coarse
        self.assertEqual(m.predict(dict(tissue_general="brain")), B)   # global majority

    def test_loco_choice(self):
        a = [f"a{i}" for i in range(15)]
        query = ref(T, "c1", a + [f"f{i}" for i in range(10)])
        near_wrong = ref(B, "c2", a[:8] + [f"b{i}" for i in range(7)] + [f"h{i}" for i in range(10)], "liver",
                         fine=False)
        deep_right = ref(T, "c3", [f"c{i}" for i in range(15)] + a[:10], fine=False)
        chosen, table = baselines.loco_choice([query, near_wrong, deep_right])
        # Depth 15, unrestricted: the liver B cluster wins (8/22 vs 0). Restricting to lung or reading 25
        # reference markers (10/30 vs 8/32) gives T. Without holding out c1 the query would find itself.
        self.assertEqual(table[(1, 15, False)]["weighted"], 0.0)
        self.assertEqual(table[(1, 15, True)]["weighted"], 1.0)
        self.assertEqual(table[(5, 25, False)]["weighted"], 1.0)
        self.assertEqual(chosen, (1, 15, True))  # first of the tied configs in grid order

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            rows = [ref(T, "c1", [f"t{i}" for i in range(25)]), ref(B, "c2", [f"b{i}" for i in range(25)])]
            (tmp / "ref.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            its = [item("x1", T, "e1", genes=[f"t{i}" for i in range(15)]),
                   item("x2", B, "e2", "noisy", genes=[f"b{i}" for i in range(15)])]
            (tmp / "items.jsonl").write_text("".join(json.dumps(x) + "\n" for x in its))
            p = subprocess.run([sys.executable, "-I", str(EVAL / "baselines.py"), "--reference", str(tmp / "ref.jsonl"),
                                "--items", str(tmp / "items.jsonl"), "--out_dir", str(tmp / "out")],
                               capture_output=True, text=True, check=True)
            lines = [json.loads(l) for l in p.stdout.splitlines()]
            self.assertEqual([l["model"] for l in lines], ["tissue_majority_fine", "knn_loco"])
            self.assertEqual(lines[1]["value"], 1.0)
            self.assertEqual(lines[0]["value"], 0.5)  # lung majority: T/B tie -> T
            preds = grading.read_jsonl(tmp / "out" / "knn_loco.preds.jsonl")
            self.assertEqual([(r["item_id"], r["pred_id"]) for r in preds], [("x1", T), ("x2", B)])


class TestBuildItems(unittest.TestCase):
    def test_make_items(self):
        c = dict(dataset_id="d1", cl_id=T, cl_name="T cell", collection_id="k1", tissue="lung", tissue_general="lung",
                 n_cells=50, source_cl_ids={T: 50}, n_markers=25, markers=[f"m{i}" for i in range(25)],
                 background=["m0", "m20"] + [f"bg{i}" for i in range(10)])
        clean, noisy = BI.make_items(c)
        self.assertEqual(clean["item_id"], hashlib.sha1(f"d1|{T}|clean".encode()).hexdigest()[:16])
        self.assertEqual(clean["genes"], c["markers"][:15])
        pos = noisy["noise_positions"]
        self.assertEqual(len(pos), 3)
        for i, g in enumerate(noisy["genes"]):
            self.assertEqual(g.startswith("bg"), i in pos)  # background genes that are not markers
            if i not in pos:
                self.assertEqual(g, c["markers"][3 + i])
        self.assertNotIn("noise_positions", clean)
        self.assertEqual(BI.make_items(c)[1]["genes"], noisy["genes"])  # seeded

    def test_near_duplicates(self):
        top = [f"g{i}" for i in range(15)]
        mk = lambda d, genes: dict(dataset_id=d, cl_id=T, markers=genes + ["pad"] * 10)
        holdout = [mk("h1", top), mk("h2", [f"x{i}" for i in range(15)])]
        train = [mk("t1", top[:14] + ["y"]), mk("t2", [f"x{i}" for i in range(13)] + ["z1", "z2"])]
        kept, pairs = BI.near_duplicates(holdout, train)  # 14/16 = .875 dropped, 13/17 = .76 kept
        self.assertEqual([c["dataset_id"] for c in kept], ["h2"])
        self.assertEqual(pairs, [dict(holdout=f"h1|{T}", train=f"t1|{T}", jaccard=0.875, identical_list=False,
                                      same_label=True)])

    def test_split_by_collection(self):
        tissues = dict(d1={"lung"}, d2={"lung"}, d3={"liver"}, d4={"lung"}, d5={"lung"}, d6={"lung"}, d7={"lung"},
                       d8={"lung"})
        coll_ds = {f"k{i}": {f"d{i}"} for i in range(1, 9)}
        ds_coll = {f"d{i}": f"k{i}" for i in range(1, 9)}
        split, forced, target = BI.split_collections(coll_ds, tissues, {"d1"}, {"d2"}, ds_coll)
        self.assertEqual((forced, target), (["k1", "k2"], {"eval": 2, "dev": 1}))
        self.assertEqual((split["k1"], split["k2"], split["k3"]), ("eval", "train", "train"))  # liver: not in train
        self.assertEqual(Counter(split.values()), Counter(eval=2, dev=1, train=5))
        with self.assertRaisesRegex(ValueError, "both v2 eval and v2 train"):
            BI.split_collections(coll_ds, tissues, {"d1"}, {"d2"}, dict(ds_coll, d2="k1"))


# ------------------------------------------------------------------ end to end against a mock server
class Mock(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        srv = self.server
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with srv.lock:
            srv.requests.append(dict(path=self.path, headers=dict(self.headers), body=body))
        if srv.mode in (500, 400):
            return self.reply(srv.mode, {"error": "scripted failure"})
        msgs = body["messages"]
        if srv.mode == "loop" or not any(m["role"] == "tool" for m in msgs):
            call = (dict(name="nonexistent", arguments="{not json") if srv.mode == "loop"
                    else dict(name="search_cl", arguments=json.dumps({"query": "T cell"})))
            msg = dict(role="assistant", content=None, reasoning_content="thinking",
                       tool_calls=[dict(id="call_1", type="function", function=call)])
            return self.reply(200, self.completion(msg, "tool_calls"))
        text = "no idea" if srv.mode == "garbage" else 'Done.\n{"cell_type": "T cell", "cl_id": "CL:0000084"}'
        return self.reply(200, self.completion(dict(role="assistant", content=text), "stop"))

    @staticmethod
    def completion(msg, finish):
        return dict(id="x", object="chat.completion", choices=[dict(index=0, message=msg, finish_reason=finish)],
                    usage=dict(prompt_tokens=10, completion_tokens=5,
                               completion_tokens_details=dict(reasoning_tokens=2)))

    def reply(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def tree(root):
    return {p for p in root.rglob("*") if "__pycache__" not in p.parts}


class TestHybridSearch(unittest.TestCase):
    T_GENES = ["CD3D", "CD3E", "TRAC", "IL7R", "CD2", "LCK", "CD247", "ZAP70", "CD5", "CD6", "CD27", "TCF7", "LEF1",
               "CCR7", "SELL"]

    @staticmethod
    def call(name, **args):
        return {"function": {"name": name, "arguments": json.dumps(args)}}

    def test_name_search_only_without_item_genes(self):
        self.assertEqual(run_eval.run_tool(self.call("search_cl", query="T cell"))[2], CL.search_cl("T cell"))

    def test_marker_candidates_follow_the_name_matches(self):
        res = run_eval.run_tool(self.call("search_cl", query="T cell"), item_genes=self.T_GENES)[2]
        named = CL.search_cl("T cell")
        self.assertEqual(res[:len(named)], named)
        extra = res[len(named):]
        self.assertEqual(len(extra), CL.MARKER_TOP_K)
        self.assertTrue(all(CL.is_valid(c["cl_id"]) and c["matched"].startswith("markers: ") for c in extra))
        self.assertEqual(extra, CL.marker_candidates(self.T_GENES))

    def test_unmatched_genes_and_other_tools_are_unchanged(self):
        self.assertEqual(run_eval.run_tool(self.call("search_cl", query="T cell"), item_genes=["NOT_A_GENE"])[2],
                         CL.search_cl("T cell"))
        self.assertEqual(run_eval.run_tool(self.call("get_cl_parents", cl_id=T), item_genes=self.T_GENES)[2],
                         CL.get_cl_parents(T))
        res = run_eval.run_tool(self.call("search_cl", query="  "), item_genes=self.T_GENES)[2]
        self.assertEqual(res, CL.marker_candidates(self.T_GENES))  # an empty query's error gives way to markers

    def test_leave_out_skips_the_collection_and_near_duplicates(self):
        lab, coll, markers = CL._fine_reference()[0]
        genes = sorted(markers)
        self.assertIn((lab, 1.0), [(l, b) for l, _, b in CL._voted_marker_labels(genes)])
        for l, _, b in CL._voted_marker_labels(genes, leave_out=coll):
            self.assertLess(b, CL.NEAR_DUPLICATE, l)
        self.assertFalse(run_eval.parse_args(["--base_url", "http://localhost:1/v1", "--model", "m"])
                         .leave_out_own_collection)


class TestRunEval(unittest.TestCase):
    def setUp(self):
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Mock)
        self.srv.requests, self.srv.lock, self.srv.mode = [], threading.Lock(), "script"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.items = [item("4f9c0d1e2a3b5c6d", T, "COLLECTION-0b7e", ds="DATASET-91aa",
                           genes=["CD3D", "CD3E", "TRAC", "IL7R", "CD2", "LCK", "CD247", "ZAP70", "CD5", "CD6",
                                  "CD27", "TCF7", "LEF1", "CCR7", "SELL"]),
                      item("8e1d7c2b3a4f5e6d", B, "COLLECTION-55c1", "noisy", ds="DATASET-77bb", tissue="spleen",
                           genes=["MS4A1", "CD79A", "CD79B", "CD19", "BANK1", "PAX5", "CD22", "FCRL1", "TNFRSF13C",
                                  "BLK", "VPREB3", "CR2", "FCER2", "IGHD", "TCL1A"])]
        self.items_path = self.tmp / "items.jsonl"
        self.items_path.write_text("".join(json.dumps(x) + "\n" for x in self.items))

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        self._tmp.cleanup()

    def run_eval(self, *extra, model="mock/model-a", env=None):
        cmd = [sys.executable, "-I", str(EVAL / "run_eval.py"), "--base_url",
               f"http://127.0.0.1:{self.srv.server_address[1]}/v1", "--model", model, "--items",
               str(self.items_path), "--max_workers", "2", *extra]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120,
                              env=dict(os.environ, TMPDIR=str(self.tmp), **(env or {})))

    def out_dir(self, seed=0, model="mock_model-a"):
        return self.tmp / "cellannotator_eval" / model / f"seed{seed}"

    def outputs(self, seed=0):
        d = self.out_dir(seed)
        return grading.read_jsonl(d / "trajectories.jsonl"), json.loads((d / "result.json").read_text())

    def row_of(self, body):
        return next(i for i, x in enumerate(self.items) if ", ".join(x["genes"]) in body["messages"][1]["content"])

    def test_end_to_end(self):
        before = tree(EVAL.parent)
        p = self.run_eval("--api_key_env", "CA_TEST_KEY", env={"CA_TEST_KEY": KEY})
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(tree(EVAL.parent), before)  # nothing written into the package tree
        reqs = self.srv.requests
        self.assertEqual(len(reqs), 4)
        self.assertTrue(all(r["path"] == "/v1/chat/completions" for r in reqs))
        self.assertTrue(all(r["headers"]["Authorization"] == f"Bearer {KEY}" for r in reqs))

        for x in self.items:
            first = next(r["body"] for r in reqs if len(r["body"]["messages"]) == 2 and
                         ", ".join(x["genes"]) in r["body"]["messages"][1]["content"])
            self.assertEqual(first["messages"], [
                {"role": "system", "content": run_eval.SYSTEM},
                {"role": "user", "content": f"Cluster from human {x['tissue']}.\nTop differentially expressed genes:\n"
                                            f"{', '.join(x['genes'])}\n\nWhat is the cell type?"}])
            text = json.dumps(first)
            for k in ("item_id", "cl_id", "cl_name", "dataset_id", "collection_id"):
                self.assertNotIn(x[k], text, k)
            self.assertEqual((first["model"], first["tools"], first["temperature"], first["top_p"],
                              first["max_tokens"], first["reasoning_effort"]),
                             ("mock/model-a", run_eval.TOOL_SPECS, 0.0, 1.0, 4096, "low"))

        second = [r["body"] for r in reqs if len(r["body"]["messages"]) == 4]
        self.assertEqual(len(second), 2)
        for b in second:
            echoed, tool = b["messages"][2], b["messages"][3]
            self.assertNotIn("content", echoed)  # null field dropped
            self.assertEqual(echoed["reasoning_content"], "thinking")
            self.assertEqual(echoed["tool_calls"][0]["function"]["name"], "search_cl")
            hybrid = CL.append_marker_candidates(CL.search_cl("T cell"), self.items[self.row_of(b)]["genes"])
            self.assertEqual(tool, {"role": "tool", "tool_call_id": "call_1", "content": json.dumps(hybrid)[:5000]})
        for r in reqs:
            b = r["body"]
            n_prev = sum(m["role"] == "assistant" for m in b["messages"])
            self.assertEqual(b["seed"], expected_seed(0, self.row_of(b), n_prev))

        rows, result = self.outputs()
        by = {r["item_id"]: r for r in rows}
        self.assertEqual(len(rows), 2)
        self.assertEqual([by[x["item_id"]]["grade"] for x in self.items], ["exact", "wrong_branch"])
        r0 = by[self.items[0]["item_id"]]
        self.assertEqual((r0["pred_id"], r0["pred_name"], r0["gold_id"], r0["turns"], r0["n_tool_calls"]),
                         (T, "T cell", T, 2, 1))
        hybrid = CL.append_marker_candidates(CL.search_cl("T cell"), self.items[0]["genes"])
        self.assertEqual(r0["trace"], [dict(tool="search_cl", args={"query": "T cell"},
                                            result=json.dumps(hybrid)[:5000])])
        self.assertEqual((r0["tokens"], r0["finish_reasons"], r0["error"]),
                         (dict(prompt=20, completion=10, reasoning=4), ["tool_calls", "stop"], None))
        self.assertTrue(r0["gold_in_tool_results"])

        last = json.loads(p.stdout.strip().splitlines()[-1])
        self.assertEqual(set(last), {"metric", "value", "exact", "on_lineage", "wrong_branch", "invalid_or_none",
                                     "n", "ci95", "seed", "model", "complete", "items_sha1"})
        a = result["metrics"]["all"]
        self.assertEqual((last["metric"], last["value"], last["exact"], last["n"], last["ci95"]),
                         ("weighted_accuracy", a["weighted"], a["exact"], a["n"], a["weighted_ci95"]))
        self.assertEqual((last["value"], last["wrong_branch"], last["seed"], last["model"], last["complete"]),
                         (0.5, 0.5, 0, "mock/model-a", True))
        sha = hashlib.sha1(self.items_path.read_bytes()).hexdigest()
        self.assertEqual((last["items_sha1"], result["items_sha1"], result["complete"]), (sha, sha, True))
        self.assertEqual(result["ontology_data_version"], CL.DATA_VERSION)
        self.assertEqual(result["normalization_sha1"], hashlib.sha1(CL.NORMALIZATION_TSV.read_bytes()).hexdigest())

        for f in self.out_dir().rglob("*"):
            self.assertNotIn(KEY, f.read_text(), f)
            self.assertNotIn("Bearer", f.read_text(), f)
        self.assertNotIn(KEY, p.stdout + p.stderr)

        again = self.run_eval("--api_key_env", "CA_TEST_KEY", env={"CA_TEST_KEY": KEY})
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertEqual(len(self.srv.requests), 4)  # resumed: no new request
        self.assertEqual(again.stdout.strip().splitlines()[-1], p.stdout.strip().splitlines()[-1])

    def test_seed_and_extra_body(self):
        p = self.run_eval("--seed", "1", "--extra_body", '{"chat_template_kwargs": {"k": 1}, "top_p": 0.5}',
                          "--reasoning_effort", "")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertTrue((self.out_dir(1) / "result.json").exists())
        for r in self.srv.requests:
            b = r["body"]
            n_prev = sum(m["role"] == "assistant" for m in b["messages"])
            self.assertEqual(b["seed"], expected_seed(1, self.row_of(b), n_prev))
            self.assertNotEqual(b["seed"], expected_seed(0, self.row_of(b), n_prev))
            self.assertEqual((b["chat_template_kwargs"], b["top_p"]), ({"k": 1}, 0.5))
            self.assertNotIn("reasoning_effort", b)

    def test_refuses_non_local_and_bad_out_dir(self):
        for url in ("http://example.com/v1", "http://localhost.example.com/v1", "http://10.0.0.1:8000/v1"):
            p = subprocess.run([sys.executable, "-I", str(EVAL / "run_eval.py"), "--base_url", url, "--model", "m",
                                "--items", str(self.items_path)], capture_output=True, text=True,
                               env=dict(os.environ, TMPDIR=str(self.tmp)))
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("refusing non-local", p.stderr)
        self.assertFalse((self.tmp / "cellannotator_eval").exists())
        a = run_eval.parse_args(["--base_url", "http://example.com/v1", "--model", "m", "--allow_remote",
                                 "--out_dir", str(self.tmp / "o")])
        self.assertEqual(a.out_dir, (self.tmp / "o").resolve())
        with self.assertRaisesRegex(SystemExit, "inside the package tree"):
            run_eval.parse_args(["--base_url", "http://[::1]:8000/v1", "--model", "m", "--out_dir", str(EVAL / "o")])

    def test_missing_items_file(self):
        p = self.run_eval("--items", str(self.tmp / "nope.jsonl"))
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("not found", p.stderr)
        self.assertEqual(self.srv.requests, [])

    def test_server_error_is_incomplete_not_wrong(self):
        self.srv.mode = 500
        p = self.run_eval("--num_examples", "1")
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertEqual(len(self.srv.requests), 3)  # retried
        last = json.loads(p.stdout.strip().splitlines()[-1])
        rows, result = self.outputs()
        self.assertEqual((last["complete"], result["complete"], result["n_errored"]), (False, False, 1))
        self.assertIn("HTTP 500", rows[0]["error"])
        self.assertIsNone(rows[0]["grade"])
        self.srv.mode = "script"  # the rerun retries the failed item and keeps one row per item
        p = self.run_eval("--num_examples", "1")
        self.assertEqual(p.returncode, 0, p.stderr)
        rows, result = self.outputs()
        self.assertEqual(([r["grade"] for r in rows], result["complete"]), (["exact"], True))

    def test_client_error_is_not_retried(self):
        self.srv.mode = 400
        p = self.run_eval("--num_examples", "1")
        self.assertEqual((p.returncode, len(self.srv.requests)), (2, 1))
        self.assertIn("HTTP 400", self.outputs()[0][0]["error"])

    def test_turn_limit_and_bad_tool_call(self):
        self.srv.mode = "loop"
        p = self.run_eval("--max_turns", "2")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(len(self.srv.requests), 4)
        rows, result = self.outputs()
        self.assertTrue(all(r["grade"] == "invalid_or_none" and r["hit_turn_limit"] and r["error"] is None
                            for r in rows))
        self.assertIn("error", json.loads(rows[0]["trace"][0]["result"]))
        self.assertEqual(result["metrics"]["all"]["invalid_or_none"], 1.0)

    def test_unparsable_answer(self):
        self.srv.mode = "garbage"
        p = self.run_eval("--num_examples", "1")
        self.assertEqual(p.returncode, 0, p.stderr)
        rows, _ = self.outputs()
        self.assertEqual((rows[0]["pred_id"], rows[0]["grade"], rows[0]["hit_turn_limit"]),
                         (None, "invalid_or_none", False))


if __name__ == "__main__":
    unittest.main(verbosity=2)
