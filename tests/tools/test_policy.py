import pytest

from tools.policy import MAX_BYTES, problems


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
