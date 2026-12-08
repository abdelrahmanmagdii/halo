"""Rebuilds, with no network and no API key, every CellAnnotator file that a deterministic step makes, and checks it
byte for byte against the released copy: the eval, dev and kNN items from the Census pull, the SFT views, the offline
GRPO rows from the pool rollouts and the same rows with the White Circle verdicts mixed in. The SFT v2 rows came from
paid teacher calls, so their SHA-256 is checked instead. Then runs the data generation and eval tests. From the root
of the checkout, with the dataset downloaded:

    CELLANNOTATOR_DATA=<dataset directory> python3 -m cellannotator.datagen.rebuild_check

Exits 1 when any check fails.
"""

import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from .sft_views import DATA, REPO, load_views, write_jsonl

EVAL_DATA = REPO / "cellannotator/eval/data"
SFT_V2_SHA256 = "faa135fe4b5f10df5f521532ce54a46475da145a259f0394e04423f1552cf30b"
TESTS = ("cellannotator/datagen/tests", "cellannotator/eval/tests")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def keyless_environment() -> dict:
    """The environment without any credential, so that no step can reach a paid service."""
    secret = ("KEY", "TOKEN", "SECRET", "ENVIRONMENT_ID")
    return {name: value for name, value in os.environ.items() if not any(word in name for word in secret)}


def run(command: list[str]) -> None:
    subprocess.run(command, cwd=REPO, env=keyless_environment(), check=True, stdout=subprocess.DEVNULL)


def same(label: str, built: Path, released: Path, failures: list[str]) -> None:
    ok = built.read_bytes() == released.read_bytes()
    print(f"{'ok  ' if ok else 'FAIL'} {label}: {released.name} {sha256(released)[:16]}")
    if not ok:
        failures.append(label)


def main() -> int:
    if not (DATA / "items").is_dir():
        raise SystemExit(f"no dataset at {DATA}: download it and set CELLANNOTATOR_DATA to its directory")
    failures = []
    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch)
        items = out / "items"
        run(
            [
                sys.executable,
                "-I",
                "cellannotator/datagen/build_items_v3.py",
                str(DATA / "census"),
                str(items),
                "cellannotator/datagen/inputs/first_split.json",
            ]
        )
        for name in ("eval_items.jsonl", "dev_items.jsonl", "knn_reference.jsonl"):
            same("items", items / name, EVAL_DATA / name, failures)
        for name in ("split.json", "train_clusters.jsonl", "eval_items_all.jsonl", "dev_items_all.jsonl"):
            same("items", items / name, DATA / "items" / name, failures)

        write_jsonl(out / "views.jsonl", load_views(items))
        same("sft views", out / "views.jsonl", DATA / "sft/views.jsonl", failures)

        rows, mixed = out / "grpo_rows.jsonl", out / "grpo_rows_wc.jsonl"
        run(
            [
                sys.executable,
                "cellannotator/train/grpo_rows.py",
                str(DATA / "grpo/rollouts_sftv2_602"),
                "--out",
                str(rows),
            ]
        )
        same("grpo rows", rows, DATA / "grpo/grpo_rows_sftv2_602.jsonl", failures)
        run(
            [
                sys.executable,
                "cellannotator/train/grpo_reward_mix.py",
                "--rows",
                str(rows),
                "--records",
                str(DATA / "grpo_wc/records_sftv2_602.jsonl"),
                "--out",
                str(mixed),
            ]
        )
        same("grpo rows + White Circle", mixed, DATA / "grpo_wc/grpo_rows_sftv2_602_wc.jsonl", failures)

    sft_v2 = DATA / "sft/v2/train_v2.jsonl"
    ok = sha256(sft_v2) == SFT_V2_SHA256
    print(f"{'ok  ' if ok else 'FAIL'} sft v2 rows (teacher calls, checked by hash): {sha256(sft_v2)[:16]}")
    if not ok:
        failures.append("sft v2 rows")

    tests = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *TESTS],
        cwd=REPO,
        env=keyless_environment(),
        check=False,
    )
    if tests.returncode:
        failures.append("tests")
    print("rebuild check: " + (f"FAILED {sorted(set(failures))}" if failures else "all files match"))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
