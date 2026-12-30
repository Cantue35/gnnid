import pytest

from tools.policy import MAX_BYTES, problems


@pytest.mark.parametrize(
    "path",
    [
        "README.md",
        "AGENTS.md",
        "docs/evaluation-protocol.md",
        ".github/pull_request_template.md",
        "src/gnnid/graph/split.py",
        "src/gnnid/model/planner.py",
        "uv.lock",
    ],
)
def test_ordinary_files_are_allowed(path: str) -> None:
    assert problems(path, size=MAX_BYTES) == []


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
        ("HOW_IT_WORKS.md", "Markdown"),
        ("docs/design/graph.md", "Markdown"),
        ("docs/plan.md", "plans"),
        ("src/gnnid/refactoring_notes.txt", "plans"),
        ("src/gnnid/graph/split_v2.py", "copy"),
        ("src/gnnid/graph/split-final.py", "copy"),
    ],
)
def test_forbidden_files_are_rejected_with_the_reason(path: str, reason: str) -> None:
    (problem,) = problems(path, size=10)
    assert reason in problem


def test_size_limit_is_exact() -> None:
    assert problems("uv.lock", MAX_BYTES) == []
    assert problems("uv.lock", MAX_BYTES + 1) == ["larger than 1,000,000 bytes"]
