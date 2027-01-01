import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import polars as pl
import pytest

from gnnid.acquisition.tables import FlowData
from gnnid.evaluation.comparison import Comparison
from gnnid.evaluation.results_table import read_runs, read_unused
from gnnid.evaluation.run_record import ROOT, RunRecord, UnusedRun
from gnnid.evaluation.run_record import store as store_run
from gnnid.graph.window_graphs import WindowGraph
from gnnid.main.__main__ import MODELS, main, run, table
from gnnid.model.detector import Predictions
from gnnid.model.lookup import BestColumn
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

    store_run(UnusedRun(reason="wrong data", run=runs()[0]), tmp_path / "another set")
    assert table(tmp_path, page, check=False) == 0
    assert page.read_text("utf-8").endswith("commit ccccccc. wrong data\n")

    store("0" * 40)
    assert table(tmp_path, page, check=False) == 1


def test_the_compare_command_shows_both_splits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("gnnid.main.__main__.MODELS", MODELS[:3])
    run(range(5), tmp_path / "new")
    capsys.readouterr()
    command = ["gnnid.main", "compare", str(tmp_path / "new"), "either end"]
    monkeypatch.setattr("sys.argv", [*command, "majority class"])
    assert main() == 0
    shown = capsys.readouterr().out.splitlines()
    assert [line.split(" = ")[0] for line in shown] == [
        "synthetic traffic, seed 0, held-out-reconnaissance: either end minus majority class",
        "synthetic traffic, seed 0, known-attacks: either end minus majority class",
    ]

    def found(first: list[RunRecord], second: list[RunRecord], folder: Path) -> Comparison:
        assert {one.model for one in first} == {"either end"}
        assert {one.model for one in second} == {"majority class"}
        assert folder == tmp_path / "new"
        return Comparison(
            difference=-0.5, low=-0.75, high=-0.25, stretches=40, stretches_with_attacks=7
        )

    monkeypatch.setattr("gnnid.main.__main__.compare_runs", found)
    assert main() == 0
    assert capsys.readouterr().out.splitlines()[0].split(" = ")[1] == (
        "-0.5000, 95 % interval -0.7500 to -0.2500, 7 of 40 stretches have attacks, "
        "ahead: majority class"
    )
    monkeypatch.setattr("sys.argv", [*command, "a forest"])
    with pytest.raises(ValueError, match=r"no runs of \['a forest'\]"):
        main()


def test_a_run_that_fails_leaves_its_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Broken(BestColumn):
        name = "broken"

        def predict(self, graphs: Sequence[WindowGraph]) -> Predictions:
            del graphs  # the file is there meanwhile, in case the process is killed
            assert [one.reason for one in read_unused(tmp_path)] == ["It did not finish."]
            raise MemoryError("too large")

    monkeypatch.setattr("gnnid.main.__main__.MODELS", [MODELS[0], Broken, MODELS[1]])
    with pytest.raises(MemoryError):
        run([3], tmp_path / "new")
    assert [one.model for one in read_runs(tmp_path)] == ["majority class"]
    (failed,) = read_unused(tmp_path)
    assert failed.reason == "It failed. MemoryError: too large"
    assert (failed.run.model, failed.run.seed) == ("broken", 3)
    assert not isinstance(failed.run, RunRecord)


def test_a_run_whose_predictions_cannot_be_written_is_unused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(table: pl.DataFrame, path: Path) -> None:
        del table
        raise OSError(28, "No space left", path.name)

    monkeypatch.setattr("gnnid.main.__main__.MODELS", MODELS[:1])
    monkeypatch.setattr(pl.DataFrame, "write_parquet", full)
    with pytest.raises(OSError, match="No space left"):
        run([0], tmp_path / "new")
    assert read_runs(tmp_path) == []
    (failed,) = read_unused(tmp_path)
    assert failed.reason.endswith("No space left: 'known-attacks.majority-class.0.parquet'")


def test_the_discard_command_moves_a_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = store_run(runs()[0], tmp_path)
    monkeypatch.setattr("sys.argv", ["gnnid.main", "discard", str(path), "wrong data"])
    assert main() == 0
    assert read_runs(tmp_path) == []
    assert [one.reason for one in read_unused(tmp_path)] == ["wrong data"]


def test_a_run_never_overwrites_another(tmp_path: Path) -> None:
    with pytest.raises(FileExistsError):
        run([0], tmp_path)
    with pytest.raises(ValueError, match="a seed is given twice"):
        run([0, 1, 0], tmp_path / "new")
