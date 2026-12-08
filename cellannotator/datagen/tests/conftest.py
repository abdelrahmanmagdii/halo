"""The data generation tests read the released dataset: without it under CELLANNOTATOR_DATA they are skipped."""

from pathlib import Path

import pytest
from cellannotator.datagen.sft_views import DATA

HERE = Path(__file__).resolve().parent


def pytest_collection_modifyitems(config, items):
    if (DATA / "items").is_dir():
        return
    skip = pytest.mark.skip(reason=f"no dataset at {DATA}: download it and set CELLANNOTATOR_DATA to its directory")
    for item in items:
        if HERE in Path(item.fspath).resolve().parents:
            item.add_marker(skip)
