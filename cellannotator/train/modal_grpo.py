"""gpt-oss-20b offline GRPO runs on one Modal B200, each from the merged checkpoint on the volume its config names:
"smoke" is ten steps and one merged save, "v1" 108 steps with a merged save at 54 and at 108, "v2" two epochs with
a merged save after each, "wc" v1's 108 steps over rows whose rewards carry White Circle verdicts, and "wc_v4" the
same on SFT v4's checkpoint-1214 and its own rollouts, saved at 54 and 108. The job runs this checkout's ``halo/`` and
``scripts/``, laid over Halo's 1.3.0 image at /checkout, as modal_sft.py's runs do.

    CELLANNOTATOR_GRPO_JSONL=<rows.jsonl> modal run cellannotator/train/modal_grpo.py --run v2
"""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

CHECKOUT = "/checkout"
SCRATCH = "/mnt/halo"
VOLUME = "halo-runs"
# What the job reads from the checkout; everything else it needs is in the image.
MOUNTED_DIRS = ("halo", "scripts", "jinja-templates", "cellannotator/train")
DATASET = "cellannotator/train/data/grpo_rows.jsonl"  # the path the configs name
# Where Modal stops the container, so a hung run costs no more than this many seconds of the GPU.
TIMEOUT_SECONDS = int(os.environ.get("CELLANNOTATOR_GRPO_TIMEOUT", "1800"))

app = modal.App("cellannotator-grpo")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    # Matters only on Modal's legacy Image Builder, as Halo's Modal page says.
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .env(
        {
            "PYTHONPATH": CHECKOUT,  # ahead of the image's /workspace, so `import halo` is the checkout's
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{SCRATCH}/hf",
            "HF_DATASETS_CACHE": f"{SCRATCH}/hf/datasets",
            "TMPDIR": f"{SCRATCH}/tmp",
            "HALO_DATA_ROOT": SCRATCH,
        }
    )
)
if modal.is_local():
    repo = Path(__file__).resolve().parents[2]
    for part in MOUNTED_DIRS:
        image = image.add_local_dir(repo / part, f"{CHECKOUT}/{part}", ignore=["**/__pycache__"])
    image = image.add_local_file(os.environ["CELLANNOTATOR_GRPO_JSONL"], f"{CHECKOUT}/{DATASET}")

volume = modal.Volume.from_name(VOLUME, create_if_missing=True, version=2)


@app.function(image=image, gpu="B200", volumes={SCRATCH: volume}, timeout=TIMEOUT_SECONDS)
def run_offline_grpo(run: str) -> int:
    """Train ``gptoss20b_lora_grpo_<run>.yaml`` into checkpoints/cellannotator-lora-grpo-<run> on the volume with
    Halo's offline GRPO driver. Returns the driver's exit code and prints the dataset's identity and the checkpoints
    saved. Raises when the output directory already holds a checkpoint, which this run's saves would mix with."""
    saved_under = f"checkpoints/cellannotator-lora-grpo-{run}"
    output_dir = Path(SCRATCH) / saved_under
    earlier = sorted(path.name for path in output_dir.glob("checkpoint-*"))
    if earlier:
        raise RuntimeError(
            f"{saved_under} on the volume {VOLUME} already holds {earlier}. Remove them first: "
            f"modal volume rm -r {VOLUME} {saved_under}/<checkpoint>"
        )
    for subdir in ("hf/datasets", "tmp", "checkpoints"):
        (Path(SCRATCH) / subdir).mkdir(parents=True, exist_ok=True)
    dataset = (Path(CHECKOUT) / DATASET).read_bytes()
    command = [
        "python",
        "scripts/training/grpo/offline.py",
        f"cellannotator/train/gptoss20b_lora_grpo_{run}.yaml",
        f"--output_dir={output_dir}",
    ]
    started = time.monotonic()
    # Modal may set PYTHONPATH for its own runtime; the driver needs the checkout first whatever that holds.
    returncode = subprocess.run(
        command, cwd=CHECKOUT, env={**os.environ, "PYTHONPATH": CHECKOUT}, check=False
    ).returncode
    volume.commit()
    checkpoints = sorted(output_dir.glob("checkpoint-*"), key=lambda path: int(path.name.rpartition("-")[2]))
    outcome = {
        "run": run,
        "exit_code": returncode,
        "driver_seconds": round(time.monotonic() - started),
        "dataset": {"rows": len(dataset.splitlines()), "sha256": hashlib.sha256(dataset).hexdigest()},
        "checkpoints": [f"{saved_under}/{path.name}" for path in checkpoints],
    }
    sys.stdout.write(json.dumps(outcome, indent=1) + "\n")
    return returncode


@app.local_entrypoint()
def main(run: str) -> None:
    returncode = run_offline_grpo.remote(run)
    if returncode != 0:
        raise SystemExit(returncode)
