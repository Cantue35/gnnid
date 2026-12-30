import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from tools.policy import (
    MAX_BYTES,
    ROOT,
    VERSIONED,
    main,
    problems,
    unversioned_changes,
    versioned_files_before,
)


@pytest.mark.parametrize(
    "path",
    [
        "README.md",
        "docs/evaluation-protocol.md",
        ".github/pull_request_template.md",
        "src/gnnid/graph/split.py",
        "src/gnnid/evaluation/summary.py",
        "src/gnnid/acquisition/netflow_v9.py",
        "uv.lock",
    ],
)
def test_ordinary_files_are_allowed(path: str) -> None:
    assert problems(path, MAX_BYTES, [path]) == []


@pytest.mark.parametrize(
    ("path", "reason"),
    [
        ("tests/flows.csv", "data"),
        ("tests/flows.PARQUET", "data"),
        ("captures/scan.pcap", "capture"),
        ("runs/model.pt", "model"),
        ("release.tar.gz", "archive"),
        ("docs/paper.pdf", "document"),
        ("explore.ipynb", "notebook"),
        ("server.pem", "key"),
        (".env", "secrets"),
        (".env.local", "secrets"),
        ("HOW_IT_WORKS.md", "Markdown"),
        ("docs/design/graph.md", "Markdown"),
        ("docs/plan.md", "plans"),
        ("refactoring_notes.txt", "plans"),
        ("scratch/numbers.txt", "plans"),
        ("src/gnnid/graph/split-final.py", "copy"),
        ("src/gnnid/graph/split (1).py", "copy"),
        ("src/gnnid/graph/split.py.bak", "copy"),
    ],
)
def test_forbidden_files_are_rejected_with_the_reason(path: str, reason: str) -> None:
    (problem,) = problems(path, 10, [path])
    assert reason in problem


def test_a_numbered_file_is_a_copy_only_next_to_its_original() -> None:
    assert problems("graph/split_v2.py", 10, ["graph/split_v2.py", "other/split.py"]) == []
    (problem,) = problems("graph/split_v2.py", 10, ["graph/split_v2.py", "graph/split.py"])
    assert "copy" in problem


def test_size_limit_is_exact() -> None:
    assert problems("uv.lock", MAX_BYTES, []) == []
    assert problems("uv.lock", MAX_BYTES + 1, []) == ["larger than 1,000,000 bytes"]


METRICS = "src/gnnid/common/metrics.py"
SPLIT, MANIFEST = "src/gnnid/graph/split.py", "src/gnnid/graph/split_manifest.py"


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ({METRICS: "VERSION = 1\nx = 1\n"}, {METRICS: "VERSION = 1\nx = 2\n"}),
        ({METRICS: "VERSION = 2\nx = 1\n"}, {METRICS: "VERSION = 1\nx = 2\n"}),
        ({METRICS: "VERSION = 1\nx = 1\n"}, {}),
        ({SPLIT: "x = 1", MANIFEST: "VERSION = 1"}, {SPLIT: "x = 2", MANIFEST: "VERSION = 1"}),
    ],
    ids=["same version", "lower version", "file removed", "version in another file"],
)
def test_a_change_that_decides_results_needs_a_higher_version(
    before: dict[str, str], after: dict[str, str]
) -> None:
    assert len(unversioned_changes(before, after)) == 1


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ({METRICS: "VERSION = 1\nx = 1\n"}, {METRICS: "VERSION = 2\nx = 2\n"}),
        ({METRICS: "VERSION = 1\nx = 1\n"}, {METRICS: "VERSION = 1\n\nx = 1  # why\n"}),
        ({METRICS: '"""A."""\nVERSION = 1'}, {METRICS: '"""B."""\nVERSION = 1'}),
        ({SPLIT: "x = 1", MANIFEST: "VERSION = 1"}, {SPLIT: "x = 2", MANIFEST: "VERSION = 2"}),
        ({}, {METRICS: "VERSION = 1\n"}),
        ({SPLIT: "x = 1"}, {SPLIT: "x = 2", MANIFEST: "VERSION = 1"}),
    ],
    ids=[
        "raised",
        "only a comment",
        "only a docstring",
        "raised in another file",
        "new file",
        "first version",
    ],
)
def test_other_changes_need_no_new_version(before: dict[str, str], after: dict[str, str]) -> None:
    assert unversioned_changes(before, after) == []


def test_every_versioned_file_exists_and_has_its_version() -> None:
    for version_file, files in VERSIONED.items():
        assert "\nVERSION = " in (ROOT / version_file).read_text(encoding="utf-8")
        assert all((ROOT / path).is_file() for path in files)


@pytest.fixture
def repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[str], None]:
    """An empty repository. Calling it with a text commits that text as the metrics."""
    monkeypatch.setattr("tools.policy.ROOT", tmp_path)
    for name in ("GITHUB_BASE_REF", "GITHUB_EVENT_NAME"):
        monkeypatch.delenv(name, raising=False)

    def git(*arguments: str) -> None:
        author = ["-c", "user.name=A", "-c", "user.email=a@example.com"]
        subprocess.run(["git", *author, *arguments], cwd=tmp_path, check=True, capture_output=True)

    def commit(text: str) -> None:
        (tmp_path / METRICS).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / METRICS).write_text(text, encoding="utf-8")
        git("add", "--all")
        git("commit", "-m", "change")
        if text == "VERSION = 1\n":
            git("update-ref", "refs/remotes/origin/main", "HEAD")
            git("update-ref", "refs/remotes/origin/lower", "HEAD")

    git("init")
    return commit


def test_a_branch_is_compared_with_the_branch_it_goes_into(
    repository: Callable[[str], None], monkeypatch: pytest.MonkeyPatch
) -> None:
    repository("VERSION = 1\n")
    repository("VERSION = 1\nx = 1\n")
    repository("VERSION = 1\nx = 2\n")
    assert versioned_files_before() == {METRICS: "VERSION = 1\n"}
    assert main() == 1
    monkeypatch.setenv("GITHUB_BASE_REF", "lower")
    assert versioned_files_before() == {METRICS: "VERSION = 1\n"}


def test_a_push_is_compared_with_the_commit_before_it(
    repository: Callable[[str], None], monkeypatch: pytest.MonkeyPatch
) -> None:
    repository("VERSION = 1\n")
    repository("VERSION = 2\nx = 1\n")
    repository("VERSION = 2\nx = 2\n")
    assert main() == 0  # a branch that raised the version once
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    assert versioned_files_before() == {METRICS: "VERSION = 2\nx = 1\n"}
    assert main() == 1
