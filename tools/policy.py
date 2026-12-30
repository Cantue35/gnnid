"""Rejects files that do not belong in this repository: uv run tools/policy.py"""

import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
MAX_BYTES = 1_000_000

FORBIDDEN_SUFFIXES = {
    "data": {".csv", ".feather", ".h5", ".npy", ".npz", ".parquet", ".tsv"},
    "a packet capture": {".cap", ".pcap", ".pcapng"},
    "a model or pickled object": {".ckpt", ".joblib", ".onnx", ".pickle", ".pkl", ".pt", ".pth"},
    "an archive": {".7z", ".gz", ".rar", ".tar", ".tgz", ".xz", ".zip"},
    "a document": {".doc", ".docx", ".pdf", ".ppt", ".pptx", ".xls", ".xlsx"},
    "a notebook": {".ipynb"},
    "a font": {".otf", ".ttf", ".woff", ".woff2"},
}

MARKDOWN = re.compile(r"(README|AGENTS|CLAUDE)\.md|docs/[a-z0-9-]+\.md|\.github/.+\.md")

# Working papers of an agent, and copies that should be a new commit of the same file.
WORKING_PAPER = re.compile(
    r"(^|[-_. ])(plan|handoff|summary|notes|todo|scratch)([-_. ]|$)", re.IGNORECASE
)
COPY = re.compile(r"[-_. ](v\d+|final|old|new|backup|copy)$", re.IGNORECASE)


def problems(path: str, size: int) -> list[str]:
    """Why the file must not be committed. `path` is relative to the root, with forward slashes."""
    name = PurePosixPath(path)
    found = [
        f"{kind} never enters git"
        for kind, suffixes in FORBIDDEN_SUFFIXES.items()
        if name.suffix.lower() in suffixes
    ]
    if size > MAX_BYTES:
        found.append(f"larger than {MAX_BYTES:,} bytes")
    if name.suffix.lower() == ".md" and not MARKDOWN.fullmatch(path):
        found.append("Markdown belongs in docs/, an issue or the pull request")
    if WORKING_PAPER.search(name.stem):
        found.append("plans, notes and summaries belong in an issue or the pull request")
    if COPY.search(name.stem):
        found.append("change the original file instead of adding a copy; git keeps the old one")
    return found


def files_in_git() -> list[str]:
    """Tracked files and new files that are not ignored, so a mistake shows before the commit."""
    command = ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
    listed = subprocess.run(command, cwd=ROOT, capture_output=True, encoding="utf-8", check=True)
    return sorted(path for path in set(listed.stdout.split("\0")) if (ROOT / path).is_file())


def main() -> int:
    found = [
        f"{path}: {problem}"
        for path in files_in_git()
        for problem in problems(path, (ROOT / path).stat().st_size)
    ]
    print("\n".join(found) if found else "No forbidden files.")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
