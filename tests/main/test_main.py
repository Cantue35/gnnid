import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest

from gnnid.evaluation.run_record import ROOT, RunRecord
from gnnid.main.__main__ import MODELS, table
from tests.evaluation.test_results_table import run


@pytest.mark.tc("TC-14")
def test_two_runs_with_the_same_seed_are_identical(tmp_path: Path) -> None:
    folders = [tmp_path / "first", tmp_path / "second"]
    command = [sys.executable, "-m", "gnnid.main", "run", "--seeds", "0", "--folder"]
    processes = [subprocess.Popen([*command, str(folder)], cwd=ROOT) for folder in folders]
    assert [process.wait() for process in processes] == [0, 0]

    first, second = (sorted(folder.glob("*.json")) for folder in folders)
    assert [path.name for path in first] == [path.name for path in second]
    assert len(first) == 2 * len(MODELS)
    for paths in zip(first, second, strict=True):
        one, other = (RunRecord.model_validate_json(path.read_text("utf-8")) for path in paths)
        assert one.model_dump(exclude={"measured"}) == other.model_dump(exclude={"measured"})
        one, other = (pl.read_parquet(path.with_suffix(".parquet")) for path in paths)
        assert one.equals(other)


def test_the_page_has_to_match_the_stored_runs(tmp_path: Path) -> None:
    page = tmp_path / "results.md"
    command = ["git", "rev-parse", "origin/main"]
    commit = subprocess.run(command, cwd=ROOT, capture_output=True, encoding="utf-8", check=True)
    code = {"commit": commit.stdout.strip(), "has_local_changes": False}
    path = tmp_path / "run.json"
    path.write_text(run("forest", 0, 1, code=code).model_dump_json(), encoding="utf-8")

    assert table(tmp_path, page, check=False) == 0
    assert table(tmp_path, page, check=True) == 0
    page.write_text(page.read_text("utf-8").replace("0.250", "0.950"), encoding="utf-8")
    assert table(tmp_path, page, check=True) == 1

    code["commit"] = "0" * 40
    path.write_text(run("forest", 0, 1, code=code).model_dump_json(), encoding="utf-8")
    assert table(tmp_path, page, check=False) == 1
