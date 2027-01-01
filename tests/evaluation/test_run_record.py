import subprocess
from pathlib import Path

import pytest

from gnnid.evaluation.run_record import code_in_use, is_on_main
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
