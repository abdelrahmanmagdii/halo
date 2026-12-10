"""Rebuilds, with no network and no API key, every CellAnnotator file that a deterministic step makes, and checks it
byte for byte against the released copy: the eval, dev and kNN items from the Census pull, the SFT views, the SFT v4
rows, and for SFT v2 and SFT v4 the offline GRPO rows from the pool rollouts and the same rows with the White Circle
verdicts mixed in. The SFT v2 rows came from paid teacher calls and v3b's general rows from sampled answers, so their
SHA-256 is checked instead. Then runs the data generation, eval, training and demo tests. From the root of the
checkout, with the dataset downloaded:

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
# Rows that came from paid or sampled calls: checked by hash, not rebuilt.
SAMPLED_SHA256 = {
    "sft/v2/train_v2.jsonl": "faa135fe4b5f10df5f521532ce54a46475da145a259f0394e04423f1552cf30b",
    "sft/v3b/train_v3b.jsonl": "260c2bbd3772581232eb1d59ec155d5448e54e60ab922201663fb60ca42b04e6",
}
# Each GRPO build: its pool rollouts, its rows, its White Circle verdicts and its mixed rows.
GRPO_BUILDS = {
    "sft v2": (
        "grpo/rollouts_sftv2_602",
        "grpo/grpo_rows_sftv2_602.jsonl",
        "grpo_wc/records_sftv2_602.jsonl",
        "grpo_wc/grpo_rows_sftv2_602_wc.jsonl",
    ),
    "sft v4": (
        "grpo_v4/rollouts_sftv4_1214",
        "grpo_v4/grpo_rows_v4.jsonl",
        "grpo_v4_wc/records_v4.jsonl",
        "grpo_v4_wc/grpo_rows_wc_v4.jsonl",
    ),
}
TESTS = (
    "cellannotator/datagen/tests",
    "cellannotator/eval/tests",
    "cellannotator/train/tests",
    "cellannotator/demo/tests",
)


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

        for name, (rollouts, released_rows, records, released_mixed) in GRPO_BUILDS.items():
            rows, mixed = out / f"{name}_grpo_rows.jsonl", out / f"{name}_grpo_rows_wc.jsonl"
            run([sys.executable, "cellannotator/train/grpo_rows.py", str(DATA / rollouts), "--out", str(rows)])
            same(f"{name} grpo rows", rows, DATA / released_rows, failures)
            run(
                [
                    sys.executable,
                    "cellannotator/train/grpo_reward_mix.py",
                    "--rows",
                    str(rows),
                    "--records",
                    str(DATA / records),
                    "--out",
                    str(mixed),
                ]
            )
            same(f"{name} grpo rows + White Circle", mixed, DATA / released_mixed, failures)

        v4 = out / "sft_v4"
        run(
            [
                sys.executable,
                "-m",
                "cellannotator.datagen.v4_data",
                "build",
                "--data",
                str(DATA),
                "--v3-run",
                str(DATA / "sft/v4/base_rollouts_v3"),
                "--v3b",
                str(DATA / "sft/v3b/train_v3b.jsonl"),
                "--out",
                str(v4),
            ]
        )
        for name in ("train_v4.jsonl", "answer_contexts.jsonl", "build_report.json"):
            same("sft v4 rows", v4 / name, DATA / "sft/v4" / name, failures)

    for path, expected in SAMPLED_SHA256.items():
        digest = sha256(DATA / path)
        ok = digest == expected
        print(f"{'ok  ' if ok else 'FAIL'} {path} (paid or sampled calls, checked by hash): {digest[:16]}")
        if not ok:
            failures.append(path)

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
