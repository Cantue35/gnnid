import subprocess
from pathlib import Path

import pytest
from pydantic import ValidationError

from gnnid.evaluation.results_table import read_runs, read_unused
from gnnid.evaluation.run_record import UnusedRun, code_in_use, discard, is_on_main, store
from tests.evaluation.test_results_table import run


def test_only_a_clean_commit_on_main_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("gnnid.evaluation.run_record.ROOT", tmp_path)

    def git(*arguments: str) -> None:
        author = ["-c", "user.name=A", "-c", "user.email=a@example.com"]
        subprocess.run(["git", *author, *arguments], cwd=tmp_path, check=True, capture_output=True)

    git("init")
    git("commit", "--allow-empty", "-m", "on main")
    git("update-ref", "refs/remotes/origin/main", "HEAD")
    on_main = code_in_use()
    git("commit", "--allow-empty", "-m", "on a branch")
    on_branch = code_in_use()
    assert not on_main.has_local_changes
    assert is_on_main(on_main.commit)
    assert not is_on_main(on_branch.commit)

    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "stored.json").touch()
    assert not code_in_use().has_local_changes
    (tmp_path / "new.py").touch()
    assert code_in_use().has_local_changes


def test_every_run_has_its_own_file() -> None:
    runs = [
        run("forest", 0, 1),
        run("forest", 1, 1),
        run("a b", 0, 1),
        run("forest", 0, 1, split="x"),
    ]
    assert len({one.file_name for one in runs}) == 4


def test_a_discarded_run_keeps_its_results_and_its_reason(tmp_path: Path) -> None:
    good, wrong = run("forest", 0, 1), run("forest", 1, 1)
    stored = [store(one, tmp_path) for one in (good, wrong)]
    discard(stored[1], "trained on the wrong split")
    assert (tmp_path / "unused" / stored[1].name).exists()
    assert read_runs(tmp_path) == [good]
    assert read_unused(tmp_path) == [UnusedRun(reason="trained on the wrong split", run=wrong)]
    # A second one with the same name must not replace the first.
    with pytest.raises(FileExistsError):
        discard(store(wrong, tmp_path), "again")
    # Nor may a run be stored and discarded at the same time, as after an interruption.
    with pytest.raises(
        ValueError, match=r"held-out-dos\.forest\.1\.json is also in the folder unused"
    ):
        read_runs(tmp_path)
    stored[1].unlink()
    with pytest.raises(ValidationError, match="reason"):
        discard(stored[0], " ")
    assert read_runs(tmp_path) == [good]


def test_a_whole_set_is_discarded_at_once(tmp_path: Path) -> None:
    for folder in ("first", "second"):
        for seed in range(2):
            store(run("forest", seed, 1), tmp_path / folder)
    store(UnusedRun(reason="It failed.", run=run("forest", 2, 1)), tmp_path / "first")
    discard(tmp_path / "first", "wrong data")
    assert [len(read(tmp_path / "first")) for read in (read_runs, read_unused)] == [0, 3]
    assert [len(read(tmp_path / "second")) for read in (read_runs, read_unused)] == [2, 0]


def test_an_interrupted_write_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = UnusedRun(reason="It did not finish.", run=run("forest", 0, 1))
    store(before, tmp_path)

    def half(path: Path, text: str, **how: str) -> None:
        with path.open("w", encoding=how["encoding"]) as file:
            file.write(text[:20])
        raise OSError("the disk is full")

    monkeypatch.setattr(Path, "write_text", half)
    with pytest.raises(OSError, match="full"):
        store(UnusedRun(reason="It failed.", run=before.run), tmp_path, replace=True)
    with pytest.raises(OSError, match="full"):
        store(run("forest", 1, 1), tmp_path)
    assert read_unused(tmp_path) == [before]
    assert read_runs(tmp_path) == []
