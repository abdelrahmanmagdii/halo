"""Serve a gpt-oss checkpoint with vLLM on one Modal H100 and score it through run_eval_checked.py. The server is
Halo's vLLM image with its gpt-oss parsers and the chat template the run trained with; trajectories, results and
the parse check go to the halo-runs volume under eval/<name>/<items>-<count>/seed<seed>, or eval/<out-name>/seed<seed>.

    modal run cellannotator/eval/modal_serve_eval.py --checkpoint checkpoints/<run>/checkpoint-<N> \
        [--items dev|eval] [--num-examples 20] [--seeds 0,1,2] [--require analysis+call,final] \
        [--temperature 0.8] [--reasoning-effort medium --out-name <directory under eval/>] \
        [--item-ids <JSON list of item ids> --out-name <directory under eval/>] \
        [--items-file <items JSONL on the volume> --out-name <directory under eval/>] \
        [--capability [--seeds ""] [--capability-baseline <Hub id> [--baseline-startup-seconds 350]]]

--capability also asks the served model the prompts of capability_suite.py, into <output directory>/capability;
with --seeds "" that is all the run does. --capability-baseline then serves a second model in the same container
and saves its answers to <output directory>/capability-baseline.
"""

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import modal

CHECKOUT = "/checkout"
SCRATCH = "/mnt/halo"
PORT = 8000
# What the job reads from the checkout; the engine, its patches and the gpt-oss parsers are in the image.
MOUNTED_DIRS = ("cellannotator/eval", "jinja-templates/gpt-oss")
ITEM_FILES = {"dev": "dev_items.jsonl", "eval": "eval_items.jsonl"}
SERVE_FLAGS = (
    "--dtype=auto",
    "--moe-backend=triton",
    "--enable-auto-tool-choice",
    "--tool-parser-plugin=/opt/gpt_oss_text_tool_parser.py",
    "--tool-call-parser=gpt_oss_text",
    "--reasoning-parser-plugin=/opt/gpt_oss_reasoning_parser.py",
    "--reasoning-parser=openai_gptoss",
    f"--chat-template={CHECKOUT}/jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
)
STARTUP_SECONDS = 1500
# Where Modal stops the container; a run with a spend cap sets a lower one.
TIMEOUT_SECONDS = int(os.environ.get("CELLANNOTATOR_EVAL_TIMEOUT", "3600"))

app = modal.App("cellannotator-serve-eval")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    # Modal's own startup must import from the image's packages: the image's PYTHONPATH, which loads the vLLM
    # patches, hides the path Modal would add (Halo's Modal page, "Serving with vLLM").
    .run_commands(
        # Modal starts a Function with `python`; the image has only `python3`.
        'command -v python || ln -s "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
    )
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": f"{SCRATCH}/hf"})
)
if modal.is_local():
    repo = Path(__file__).resolve().parents[2]
    for part in MOUNTED_DIRS:
        image = image.add_local_dir(repo / part, f"{CHECKOUT}/{part}", ignore=["**/__pycache__"])

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def start_server(model: str, name: str, limit: int = STARTUP_SECONDS) -> subprocess.Popen:
    """A running ``vllm serve`` that has answered /health. Raises if it exits or stays silent past ``limit`` s."""
    command = ["vllm", "serve", model, f"--served-model-name={name}", f"--port={PORT}", *SERVE_FLAGS]
    server = subprocess.Popen(command)
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vllm serve exited with code {server.returncode} before it answered /health")
        try:
            with urllib.request.urlopen(f"http://localhost:{PORT}/health", timeout=5):
                return server
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(5)
    server.kill()
    raise RuntimeError(f"vllm serve did not answer /health within {limit} s")


def stop_server(server: subprocess.Popen) -> None:
    server.terminate()
    try:
        server.wait(timeout=60)
    except subprocess.TimeoutExpired:
        server.kill()


def collect_capability(name: str, out_dir: Path, environment: dict) -> dict:
    """Saves to ``out_dir`` the answers of the model served as ``name`` to capability_suite.py. Returns the exit
    code, the directory and the seconds it took."""
    started = time.monotonic()
    command = [
        sys.executable,
        f"{CHECKOUT}/cellannotator/eval/capability_suite.py",
        "collect",
        f"--base_url=http://localhost:{PORT}/v1",
        f"--model={name}",
        f"--out_dir={out_dir}",
    ]
    exit_code = subprocess.run(command, env=environment, check=False).returncode
    return {"exit_code": exit_code, "out_dir": str(out_dir), "seconds": round(time.monotonic() - started)}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def save_item_subset(source: Path, item_ids: list[str], target: Path) -> None:
    """Writes to ``target`` the items of ``source`` named by ``item_ids``, in that order. Raises on an id ``source``
    does not hold."""
    lines = source.read_text(encoding="utf-8").splitlines()
    by_id = {json.loads(line)["item_id"]: line for line in lines if line.strip()}
    missing = [item_id for item_id in item_ids if item_id not in by_id]
    if missing:
        raise ValueError(f"{source.name} holds no item with the ids {missing[:5]} ({len(missing)} missing)")
    target.write_text("".join(by_id[item_id] + "\n" for item_id in item_ids), encoding="utf-8")


# The Function runs once per app, so a container left idle after it returns would only add to the bill.
@app.function(image=image, gpu="H100", volumes={SCRATCH: volume}, timeout=TIMEOUT_SECONDS, scaledown_window=2)
def serve_and_eval(
    checkpoint: str,
    items: str = "dev",
    num_examples: int = 20,
    seeds: str = "0",
    require: str = "",
    render_items: int = 3,
    max_workers: int = 8,
    temperature: float = 0.0,
    item_ids: list[str] | None = None,
    out_name: str = "",
    items_file: str = "",
    reasoning_effort: str = "low",
    capability: bool = False,
    capability_baseline: str = "",
    baseline_startup_seconds: int = STARTUP_SECONDS,
) -> dict:
    """Serve ``checkpoint`` (a directory on the volume, or a Hub id) and run the eval once per seed. Returns each
    run's exit code, result and parse check; ``num_examples`` 0 scores every item. ``item_ids`` scores those items
    of the file instead, in that order, from a copy saved beside the outputs under eval/``out_name``.
    ``items_file`` names an items file on the volume that replaces ``items`` and is scored whole. Raises if the
    volume does not hold it. ``reasoning_effort`` is the level every request asks for. ``capability`` collects the
    answers to capability_suite.py from the same server after the seeds; an empty ``seeds`` runs no eval.
    ``capability_baseline`` names a model served afterwards for the same prompts; the run raises if its server is
    not up within ``baseline_startup_seconds``, with the checkpoint's outputs already saved."""
    on_volume = Path(SCRATCH) / checkpoint
    model = str(on_volume) if on_volume.is_dir() else checkpoint
    name = "-".join(Path(checkpoint).parts[-2:])
    out_root = Path(SCRATCH) / "eval" / (out_name or f"{name}/{items}-{num_examples or 'all'}")
    items_path = Path(CHECKOUT) / "cellannotator/eval/data" / ITEM_FILES[items]
    if items_file:
        items_path, num_examples = Path(SCRATCH) / items_file, 0
        if not items_path.is_file():
            raise FileNotFoundError(f"the volume holds no file {items_file}; upload it with `modal volume put`")
    if item_ids:
        out_root.mkdir(parents=True, exist_ok=True)
        save_item_subset(items_path, item_ids, out_root / "items.jsonl")
        items_path, num_examples = out_root / "items.jsonl", 0
    started = time.monotonic()
    server = start_server(model, name)
    ready_seconds = round(time.monotonic() - started)
    runs, suites = [], {}
    # The eval is standard library only; without the image's PYTHONPATH it does not load the engine.
    environment = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    try:
        for seed in filter(None, seeds.split(",")):
            out_dir = out_root / f"seed{seed}"
            command = [
                sys.executable,
                f"{CHECKOUT}/cellannotator/eval/run_eval_checked.py",
                f"--render_items={render_items}",
                f"--require={require}",
                f"--base_url=http://localhost:{PORT}/v1",
                f"--model={name}",
                f"--items={items_path}",
                f"--seed={seed}",
                f"--temperature={temperature}",
                f"--reasoning_effort={reasoning_effort}",
                f"--max_workers={max_workers}",
                f"--out_dir={out_dir}",
            ]
            if num_examples:
                command.append(f"--num_examples={num_examples}")
            exit_code = subprocess.run(command, env=environment, check=False).returncode
            runs.append(
                {
                    "seed": int(seed),
                    "exit_code": exit_code,
                    "out_dir": str(out_dir),
                    "result": read_json(out_dir / "result.json"),
                    "parse_check": read_json(out_dir / "parse_check.json"),
                }
            )
        if capability:
            suites["checkpoint"] = collect_capability(name, out_root / "capability", environment)
    finally:
        stop_server(server)
        volume.commit()
    seconds = {"server_ready": ready_seconds, "checkpoint_done": round(time.monotonic() - started)}
    if capability_baseline:
        baseline_name = "-".join(Path(capability_baseline).parts[-2:])
        server = start_server(capability_baseline, baseline_name, baseline_startup_seconds)
        seconds["baseline_ready"] = round(time.monotonic() - started)
        try:
            suites["baseline"] = collect_capability(baseline_name, out_root / "capability-baseline", environment)
        finally:
            stop_server(server)
            volume.commit()
    seconds["total"] = round(time.monotonic() - started)
    return {"model": model, "served_name": name, "seconds": seconds, "runs": runs, "capability": suites}


@app.local_entrypoint()
def main(
    checkpoint: str,
    items: str = "dev",
    num_examples: int = 20,
    seeds: str = "0",
    require: str = "",
    render_items: int = 3,
    max_workers: int = 8,
    temperature: float = 0.0,
    item_ids: str = "",
    out_name: str = "",
    items_file: str = "",
    reasoning_effort: str = "low",
    capability: bool = False,
    capability_baseline: str = "",
    baseline_startup_seconds: int = STARTUP_SECONDS,
) -> None:
    if not seeds and not capability:
        raise SystemExit("--seeds is empty and --capability is not set, so the run would do nothing")
    if capability_baseline and not capability:
        raise SystemExit("--capability-baseline compares against the checkpoint's answers, so it needs --capability")
    if items not in ITEM_FILES:
        raise SystemExit(f"--items must be one of {sorted(ITEM_FILES)}, got {items!r}")
    if (item_ids or items_file or reasoning_effort != "low") and not out_name:
        raise SystemExit(
            "--item-ids, --items-file and a --reasoning-effort other than low need --out-name: the default output "
            "directory is named after --items and --num-examples"
        )
    ids = json.loads(Path(item_ids).read_text(encoding="utf-8")) if item_ids else None
    outcome = serve_and_eval.remote(
        checkpoint,
        items,
        num_examples,
        seeds,
        require,
        render_items,
        max_workers,
        temperature,
        ids,
        out_name,
        items_file,
        reasoning_effort,
        capability,
        capability_baseline,
        baseline_startup_seconds,
    )
    for run in outcome["runs"]:
        run["result"] = run["result"] and {k: run["result"][k] for k in ("complete", "n_items", "metrics", "tokens")}
    sys.stdout.write(json.dumps(outcome, indent=1) + "\n")
    if any(run["exit_code"] for run in [*outcome["runs"], *outcome["capability"].values()]):
        raise SystemExit(1)
