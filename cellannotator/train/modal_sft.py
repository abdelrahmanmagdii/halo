"""gpt-oss-20b LoRA runs on one Modal B200, each through sft_checked.py: "smoke" (30 steps), "stage1" (three epochs),
"sftv2" and "sftv4" (two epochs each), the last three with a merged model per epoch. The job runs this checkout's ``halo/`` and
``scripts/``, laid over Halo's 1.3.0 image at /checkout, because the image's own copy trains only the last segment of a
gpt-oss turn.

    CELLANNOTATOR_SFT_JSONL=<train.jsonl> modal run [--detach] cellannotator/train/modal_sft.py --run stage1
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
DATASET = "cellannotator/train/data/sft_train.jsonl"  # the path the configs name

app = modal.App("cellannotator-sft")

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
    image = image.add_local_file(os.environ["CELLANNOTATOR_SFT_JSONL"], f"{CHECKOUT}/{DATASET}")

volume = modal.Volume.from_name(VOLUME, create_if_missing=True, version=2)


def run_checked_sft(run: str, print_rows: int) -> int:
    """Train ``gptoss20b_lora_<run>.yaml`` into checkpoints/cellannotator-lora-<run> on the volume, the trained tokens
    of every row checked and those of the first ``print_rows`` rows printed first. Returns the driver's exit code,
    non-zero with no step taken when the token check fails, and prints the dataset's identity and the checkpoints
    saved. Raises when the output directory already holds a checkpoint, which this run's saves would mix with."""
    saved_under = f"checkpoints/cellannotator-lora-{run}"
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
        "cellannotator/train/sft_checked.py",
        f"--print_rows={print_rows}",
        f"cellannotator/train/gptoss20b_lora_{run}.yaml",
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


# One Function per run, since the limit Modal stops a container at is set where the Function is declared.
@app.function(image=image, gpu="B200", volumes={SCRATCH: volume}, timeout=3600)
def smoke(print_rows: int) -> int:
    return run_checked_sft("smoke", print_rows)


@app.function(image=image, gpu="B200", volumes={SCRATCH: volume}, timeout=5400)
def stage1(print_rows: int) -> int:
    return run_checked_sft("stage1", print_rows)


@app.function(image=image, gpu="B200", volumes={SCRATCH: volume}, timeout=5400)
def sftv2(print_rows: int) -> int:
    return run_checked_sft("sftv2", print_rows)


@app.function(image=image, gpu="B200", volumes={SCRATCH: volume}, timeout=5400)
def sftv4(print_rows: int) -> int:
    return run_checked_sft("sftv4", print_rows)


RUNS = {"smoke": smoke, "stage1": stage1, "sftv2": sftv2, "sftv4": sftv4}


@app.local_entrypoint()
def main(run: str, print_rows: int = 50) -> None:
    if run not in RUNS:
        raise SystemExit(f"--run must be one of {sorted(RUNS)}, got {run!r}")
    returncode = RUNS[run].remote(print_rows)
    if returncode != 0:
        raise SystemExit(returncode)
