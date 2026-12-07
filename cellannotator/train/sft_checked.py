#!/usr/bin/env python
"""Halo's SFT driver with one step before training: check the tokens that carry loss on every row the trainer
holds, print them decoded for the first rows, and refuse to train on a fault of trained_tokens.py. It runs the
driver of the checkout this file is in, and raises when ``halo`` is imported from anywhere else.

    PYTHONPATH=. python cellannotator/train/sft_checked.py [--print_rows N] [--require SHAPES] <config.yaml> [--key=value]
"""

import argparse
import importlib.util
import sys
from pathlib import Path

from trained_tokens import TURN_SHAPES, collect_faults, format_reports, inspect_collated_rows

import halo
from halo.data import completion_spans
from halo.runtime.ranks import is_global_main_process

REPO = Path(__file__).resolve().parents[2]
DRIVER = REPO / "scripts" / "training" / "sft.py"
FAULTS_PRINTED = 50  # a fault the builder makes repeats on thousands of rows


def require_checkout_halo() -> None:
    """Raises unless ``halo`` is this checkout's package and holds the segment-closer probe, without which a turn
    the template writes in segments trains only its last one."""
    source = Path(halo.__file__).resolve().parent
    if source != REPO / "halo":
        raise RuntimeError(
            f"halo is imported from {source}, not from this checkout ({REPO / 'halo'}); launch with PYTHONPATH={REPO}"
        )
    if not hasattr(completion_spans, "find_segment_closer"):
        raise RuntimeError(
            "halo.data.completion_spans has no find_segment_closer: under '<|start|>assistant' the analysis of a "
            "gpt-oss turn would carry no loss. Check out a commit that holds it."
        )


def load_driver():
    """The checkout's ``scripts/training/sft.py`` as a module, not yet run."""
    spec = importlib.util.spec_from_file_location("halo_sft_driver", DRIVER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_checked_run(run_trainer, print_rows: int, required_shapes: tuple[str, ...]):
    """``run_trainer`` preceded by the trained-token check of every training row, the spans of the first
    ``print_rows`` rows printed; raises before any step on a fault in any row."""

    def run(trainer, context, **kwargs) -> None:
        reports = inspect_collated_rows(trainer.processing_class, trainer.data_collator, trainer.train_dataset)
        faults = collect_faults(reports, required_shapes)
        if is_global_main_process():
            bounds = getattr(trainer.data_collator, "span_bounds", None)
            header = [
                "=== trained tokens before the first step ===",
                f"halo: {Path(halo.__file__).resolve().parent}",
                f"collator: {type(trainer.data_collator).__name__}, span bounds: {bounds}",
                f"rows checked: {len(reports)}, spans printed for the first {min(print_rows, len(reports))}",
            ]
            shown = faults[:FAULTS_PRINTED]
            if len(faults) > len(shown):
                shown.append(f"... and {len(faults) - len(shown)} more faults")
            sys.stdout.write("\n".join([*header, *format_reports(reports, print_rows), *shown]) + "\n")
            sys.stdout.flush()
        if faults:
            raise RuntimeError(f"{len(faults)} trained-token faults, no step taken; the first: {faults[0]}")
        run_trainer(trainer, context, **kwargs)

    return run


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Halo SFT with the trained tokens printed before the first step.", allow_abbrev=False
    )
    parser.add_argument(
        "--print_rows", type=int, default=50, help="collated training rows to print the trained tokens of"
    )
    parser.add_argument(
        "--require",
        default="analysis+call,analysis+final",
        help=f"comma-separated turn shapes at least one trained span must have, of {sorted(TURN_SHAPES)}",
    )
    own, driver_arguments = parser.parse_known_args()
    required_shapes = tuple(shape for shape in own.require.split(",") if shape)
    unknown = sorted(set(required_shapes) - TURN_SHAPES)
    if unknown:
        raise ValueError(f"--require names no turn shape: {unknown}; the shapes are {sorted(TURN_SHAPES)}")
    require_checkout_halo()
    driver = load_driver()
    driver.run_trainer = build_checked_run(driver.run_trainer, own.print_rows, required_shapes)
    sys.argv = [str(DRIVER), *driver_arguments]
    driver.with_distributed_teardown(driver.main)()


if __name__ == "__main__":
    main()
