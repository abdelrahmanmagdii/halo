"""Scores a model on the frozen 300 CellAnnotator items, the submission's eval_command. Serves it with the vLLM of
Halo's server image under the chat template the fine-tune trained with, runs run_eval.py against that server once
per seed (greedy, reasoning effort low, as modal_serve_eval.py does) and prints each seed's weighted accuracy and
their mean. The model's search_cl tool is run_eval.py's hybrid: lexical Cell Ontology matches followed by the top-5
marker-overlap candidates from the frozen training-split reference (data/knn_reference.jsonl). Standard library only:
it installs nothing, needs no key and talks only to the local server; vLLM itself downloads a model given by Hub id.
From the root of a checkout, in public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 on one GPU:

    python3 cellannotator/eval/score_model.py --model <Hub id or model directory> [--seeds 0,1,2]

The last line of stdout is one JSON summary, also saved as summary.json in --out_dir (by default a new directory in
the system temp directory). Exits 1 unless every seed ran to completion.
"""

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
# The flags of modal_serve_eval.py, which measured every reported number; the parsers are files of the image.
SERVE_FLAGS = (
    "--dtype=auto",
    "--moe-backend=triton",
    "--enable-auto-tool-choice",
    "--tool-parser-plugin=/opt/gpt_oss_text_tool_parser.py",
    "--tool-call-parser=gpt_oss_text",
    "--reasoning-parser-plugin=/opt/gpt_oss_reasoning_parser.py",
    "--reasoning-parser=openai_gptoss",
    f"--chat-template={REPO}/jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
)
STARTUP_SECONDS = 1500


def start_server(model: str, name: str, port: int) -> subprocess.Popen:
    """A running ``vllm serve`` that has answered /health. Raises if vllm is not on PATH, or if the server exits or
    stays silent past the limit."""
    if shutil.which("vllm") is None:
        raise RuntimeError(
            f"vllm is not on PATH. Run this command inside {VLLM_IMAGE}, Halo's vLLM server image, on one GPU, from "
            "the root of the checkout: it serves the model with that image's vLLM 0.32.0 and parsers."
        )
    server = subprocess.Popen(["vllm", "serve", model, f"--served-model-name={name}", f"--port={port}", *SERVE_FLAGS])
    deadline = time.monotonic() + STARTUP_SECONDS
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vllm serve exited with code {server.returncode} before it answered /health")
        try:
            with urllib.request.urlopen(f"http://localhost:{port}/health", timeout=5):
                return server
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(5)
    server.kill()
    raise RuntimeError(f"vllm serve did not answer /health within {STARTUP_SECONDS} s")


def stop_server(server: subprocess.Popen) -> None:
    server.terminate()
    try:
        server.wait(timeout=60)
    except subprocess.TimeoutExpired:
        server.kill()


def score_seed(seed: int, name: str, port: int, items: Path, num_examples: int | None, out_dir: Path) -> dict:
    """run_eval.py's exit code and headline numbers for one seed, its outputs under ``out_dir``."""
    command = [
        sys.executable,
        str(HERE / "run_eval.py"),
        f"--base_url=http://localhost:{port}/v1",
        f"--model={name}",
        f"--items={items}",
        f"--seed={seed}",
        "--temperature=0.0",
        "--reasoning_effort=low",
        "--max_workers=8",
        f"--out_dir={out_dir}",
    ]
    if num_examples:
        command.append(f"--num_examples={num_examples}")
    # The image's PYTHONPATH loads the engine's patches, which the standard-library eval does not need.
    environment = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    exit_code = subprocess.run(command, env=environment, check=False).returncode
    result_path = out_dir / "result.json"
    result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else {}
    metrics = result.get("metrics", {}).get("all", {})
    return {
        "exit_code": exit_code,
        "complete": result.get("complete", False),
        "n_items": metrics.get("n"),
        "n_errored": result.get("n_errored"),
        "weighted": metrics.get("weighted"),
        "exact": metrics.get("exact"),
        "invalid_or_none": metrics.get("invalid_or_none"),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, help="Hub id or directory of the model to score")
    parser.add_argument("--seeds", default="0,1,2", help="comma-separated request seeds, one run each")
    parser.add_argument("--items", type=Path, default=HERE / "data/eval_items.jsonl")
    parser.add_argument("--num_examples", type=int, help="only the first N items")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--out_dir", type=Path, help="default: a new directory in the system temp directory")
    a = parser.parse_args(argv)
    seeds = [int(seed) for seed in a.seeds.split(",")]
    out_dir = a.out_dir or Path(tempfile.mkdtemp(prefix="cellannotator-eval-"))
    name = "-".join(Path(a.model).parts[-2:])
    server = start_server(a.model, name, a.port)
    try:
        runs = {
            seed: score_seed(seed, name, a.port, a.items, a.num_examples, out_dir / f"seed{seed}") for seed in seeds
        }
    finally:
        stop_server(server)
    scores = [run["weighted"] for run in runs.values() if run["weighted"] is not None]
    passed = all(run["exit_code"] == 0 and run["complete"] for run in runs.values())
    summary = {
        "metric": "weighted_accuracy",
        "model": a.model,
        "items": a.items.name,
        "seeds": runs,
        "mean": statistics.mean(scores) if scores else None,
        "sd": statistics.stdev(scores) if len(scores) > 1 else None,
        "complete": passed,
        "out_dir": str(out_dir),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(summary) + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
