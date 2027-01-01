import os
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest

from gnnid.acquisition.tables import FlowData
from gnnid.evaluation.run_record import ROOT, RunRecord
from gnnid.main.__main__ import MODELS, main, run, table
from tests.evaluation.test_results_table import runs
from tests.tables import attack, attempt, flow, flow_data


@pytest.mark.tc("TC-01")
def test_an_import_shows_the_flows_of_each_class(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class Small:
        def __init__(self, folder: Path) -> None:
            assert folder == Path("a folder")

        def load(self) -> FlowData:
            rows = [flow(0), attack(1, "a", "dos"), flow(2, connection=0), attempt(3, "botnet")]
            return flow_data(rows)

    monkeypatch.setattr("gnnid.main.__main__.CicIds2017", Small)
    monkeypatch.setattr("sys.argv", ["gnnid.main", "import", "a folder"])
    assert main() == 0
    shown = [line.split(maxsplit=3) for line in capsys.readouterr().out.splitlines()]
    assert shown == [
        ["flows", "connections", "class", "label"],
        ["2", "1", "benign", "a label"],
        ["1", "1", "dos", "a label"],
        ["1", "1", "botnet", "a label (not scored)"],
    ]


@pytest.mark.tc("TC-14")
def test_two_runs_with_the_same_seed_are_identical(tmp_path: Path) -> None:
    folders = [tmp_path / "first", tmp_path / "second"]
    command = [sys.executable, "-m", "gnnid.main", "run", "--seeds", "0", "--folder"]
    # Side by side with one thread each. With more, the two processes compete for the same cores.
    alone = {**os.environ, "OMP_NUM_THREADS": "1"}
    processes = [
        subprocess.Popen([*command, str(folder)], cwd=ROOT, env=alone) for folder in folders
    ]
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

    def store(commit: str) -> None:
        for one in runs(code={"commit": commit, "has_local_changes": False}):
            (tmp_path / one.file_name).write_text(one.model_dump_json(), encoding="utf-8")

    store(commit.stdout.strip())
    assert table(tmp_path, page, check=False) == 0
    assert table(tmp_path, page, check=True) == 0
    page.write_text(page.read_text("utf-8").replace("0.833", "0.933"), encoding="utf-8")
    assert table(tmp_path, page, check=True) == 1

    store("0" * 40)
    assert table(tmp_path, page, check=False) == 1


def test_a_run_never_overwrites_another(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(FileExistsError):
        run([0], tmp_path)
    monkeypatch.setattr("gnnid.main.__main__.MODELS", MODELS[:1])
    with pytest.raises(FileExistsError):
        run([0, 0], tmp_path / "new")
