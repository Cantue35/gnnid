"""Rejects files that do not belong in this repository: uv run tools/policy.py"""

import re
import subprocess
import sys
from collections.abc import Collection
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
MAX_BYTES = 1_000_000

FORBIDDEN_SUFFIXES = {
    "data": [
        ".arrow",
        ".csv",
        ".db",
        ".feather",
        ".h5",
        ".hdf5",
        ".jsonl",
        ".npy",
        ".npz",
        ".parquet",
        ".sqlite",
        ".tsv",
    ],
    "a packet capture": [".cap", ".pcap", ".pcapng"],
    "a model or pickled object": [
        ".ckpt",
        ".joblib",
        ".onnx",
        ".pickle",
        ".pkl",
        ".pt",
        ".pth",
        ".safetensors",
    ],
    "an archive": [".7z", ".bz2", ".gz", ".rar", ".tar", ".tgz", ".xz", ".zip", ".zst"],
    "a document": [".doc", ".docx", ".pdf", ".ppt", ".pptx", ".xls", ".xlsx"],
    "a notebook": [".ipynb"],
    "a font": [".otf", ".ttf", ".woff", ".woff2"],
    "a key": [".key", ".p12", ".pem"],
}

MARKDOWN = re.compile(r"(README|AGENTS|CLAUDE)\.md|docs/[a-z0-9-]+\.md|\.github/.+\.md")

WORKING_PAPER = re.compile(
    r"(^|[-_. /])(plans?|handoff|summary|notes?|todo|scratch)([-_. /]|$)", re.IGNORECASE
)
COPY = re.compile(r"([-_. ](final|old|new|backup|copy)|\(\d+\)|\.(bak|orig))$", re.IGNORECASE)
NUMBERED = re.compile(r"[-_. ]v\d+$", re.IGNORECASE)


def problems(path: str, size: int, all_paths: Collection[str]) -> list[str]:
    """Why the file must not be committed. Paths are relative to the root, with forward slashes."""
    file = PurePosixPath(path)
    suffix = file.suffix.lower()
    found = [
        f"{kind} never enters git"
        for kind, suffixes in FORBIDDEN_SUFFIXES.items()
        if suffix in suffixes
    ]
    if file.name.startswith(".env"):
        found.append("settings with secrets never enter git")
    if size > MAX_BYTES:
        found.append(f"larger than {MAX_BYTES:,} bytes")
    if suffix == ".md" and not MARKDOWN.fullmatch(path):
        found.append("Markdown belongs in docs/, an issue or the pull request")
    if suffix != ".py" and WORKING_PAPER.search(str(file.with_suffix(""))):
        found.append("plans, notes and summaries belong in an issue or the pull request")
    # "netflow_v9.py" is a name; "split_v2.py" next to "split.py" is a copy.
    original = str(file.with_stem(NUMBERED.sub("", file.stem) or file.stem))
    if (
        COPY.search(file.stem)
        or COPY.search(file.name)
        or (original != path and original in all_paths)
    ):
        found.append("change the original file instead of adding a copy; git keeps the old one")
    return found


def files_in_git() -> list[str]:
    """Tracked files and new files that are not ignored, so a mistake shows before the commit."""
    command = ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
    listed = subprocess.run(command, cwd=ROOT, capture_output=True, encoding="utf-8", check=True)
    return sorted(path for path in set(listed.stdout.split("\0")) if (ROOT / path).is_file())


def main() -> int:
    paths = files_in_git()
    found = [
        f"{path!a}: {problem}"  # as ASCII, because a Windows pipe cannot carry every character
        for path in paths
        for problem in problems(path, (ROOT / path).stat().st_size, paths)
    ]
    print("\n".join(found) if found else "No forbidden files.")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
