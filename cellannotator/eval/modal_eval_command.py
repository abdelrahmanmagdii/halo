"""Runs the submission's eval_command, score_model.py, as one shell command in Halo's stock vLLM server image on one
Modal H100 with the container's network blocked. The model is a directory on the halo-runs volume, mounted read-only;
every output stays in the container. Returns the command's exit code and its outputs.

    CELLANNOTATOR_EVAL_TIMEOUT=<s> modal run cellannotator/eval/modal_eval_command.py \
        --model checkpoints/<run>/checkpoint-<N> [--items dev] [--num-examples 10] [--seeds 0]
"""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import modal

CHECKOUT = "/checkout"
SCRATCH = "/mnt/halo"
OUT_DIR = "/tmp/cellannotator-eval"
MOUNTED_DIRS = ("cellannotator/eval", "jinja-templates/gpt-oss")
ITEM_FILES = {"dev": "dev_items.jsonl", "eval": "eval_items.jsonl"}
TIMEOUT_SECONDS = int(os.environ.get("CELLANNOTATOR_EVAL_TIMEOUT", "3600"))

app = modal.App("cellannotator-eval-command")

# The image of modal_serve_eval.py. The command runs the image's own python3 and vllm; the `python` link and the
# Modal client exist only for Modal to start the Function.
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        'command -v python || ln -s "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
    )
    .env({"VLLM_SERVER_DEV_MODE": "0"})
)
if modal.is_local():
    repo = Path(__file__).resolve().parents[2]
    for part in MOUNTED_DIRS:
        image = image.add_local_dir(repo / part, f"{CHECKOUT}/{part}", ignore=["**/__pycache__"])

volume = modal.Volume.from_name("halo-runs", version=2)


@app.function(
    image=image,
    gpu="H100",
    volumes={SCRATCH: volume.read_only()},
    timeout=TIMEOUT_SECONDS,
    scaledown_window=2,
    block_network=True,
)
def run_eval_command(command: str) -> dict:
    """Runs ``command`` with bash from the checkout's root. HF_HOME points into the container and the Hub is off,
    since the model is a local directory and the network is blocked. Returns the exit code, the last line of
    stdout and the summary and per-seed outputs the command wrote."""
    environment = {**os.environ, "HF_HOME": "/tmp/hf", "HF_HUB_OFFLINE": "1"}
    process = subprocess.run(
        ["bash", "-c", command], cwd=CHECKOUT, env=environment, stdout=subprocess.PIPE, text=True, check=False
    )
    sys.stdout.write(process.stdout)
    out = Path(OUT_DIR)
    files = {str(path.relative_to(out)): path.read_text(encoding="utf-8") for path in sorted(out.rglob("*.json*"))}
    lines = process.stdout.strip().splitlines()
    return {
        "command": command,
        "exit_code": process.returncode,
        "last_line": lines[-1] if lines else "",
        "files": files,
    }


@app.local_entrypoint()
def main(model: str, items: str = "dev", num_examples: int = 10, seeds: str = "0", save_to: str = "") -> None:
    if items not in ITEM_FILES:
        raise SystemExit(f"--items must be one of {sorted(ITEM_FILES)}, got {items!r}")
    command = shlex.join(
        [
            "python3",
            "cellannotator/eval/score_model.py",
            f"--model={SCRATCH}/{model}",
            f"--items=cellannotator/eval/data/{ITEM_FILES[items]}",
            f"--seeds={seeds}",
            f"--out_dir={OUT_DIR}",
            *([f"--num_examples={num_examples}"] if num_examples else []),
        ]
    )
    outcome = run_eval_command.remote(command)
    if save_to:
        for name, text in outcome["files"].items():
            target = Path(save_to) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
    sys.stdout.write(json.dumps({k: v for k, v in outcome.items() if k != "files"}, indent=1) + "\n")
    if outcome["exit_code"]:
        raise SystemExit(outcome["exit_code"])
