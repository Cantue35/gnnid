"""Rejects files that do not belong here, and silent changes of results: uv run tools/policy.py"""

import ast
import os
import re
import subprocess
import sys
from collections.abc import Collection, Mapping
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

# Code that decides what a result means, by the file that holds its VERSION. Results of different
# versions are never compared, so a change must raise the number.
VERSIONED = {
    "src/gnnid/graph/split_manifest.py": [
        "src/gnnid/graph/cleaning.py",
        "src/gnnid/graph/split.py",
        "src/gnnid/graph/split_manifest.py",
    ],
    "src/gnnid/common/metrics.py": ["src/gnnid/common/metrics.py"],
}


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


def unversioned_changes(before: Mapping[str, str], after: Mapping[str, str]) -> list[str]:
    """Which versions must be raised, given the text of each file before and after the change.

    Comments, docstrings and formatting may change freely. A file that did not exist before has no
    results yet.
    """
    found = []
    for version_file, files in VERSIONED.items():
        changed = [
            path
            for path in files
            if path in before and (path not in after or _code(before[path]) != _code(after[path]))
        ]
        if version_file not in before or not changed:
            continue
        if _version(after.get(version_file, "")) <= _version(before[version_file]):
            found.append(f"{', '.join(changed)} changed: raise VERSION in {version_file}")
    return found


def _code(text: str) -> str:
    tree = ast.parse(text)
    for node in ast.walk(tree):
        documented = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        if isinstance(node, documented) and ast.get_docstring(node) is not None:
            del node.body[0]
    return ast.dump(tree)


def _version(text: str) -> int:
    found = re.search(r"^VERSION = (\d+)", text, re.MULTILINE)
    return int(found.group(1)) if found else 0


def _git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=ROOT, capture_output=True, encoding="utf-8", check=True
    ).stdout


def files_in_git() -> list[str]:
    """Tracked files and new files that are not ignored, so a mistake shows before the commit."""
    listed = _git("ls-files", "-z", "--cached", "--others", "--exclude-standard")
    return sorted(path for path in set(listed.split("\0")) if (ROOT / path).is_file())


def versioned_files_before() -> dict[str, str]:
    """The versioned files where this branch left the branch it will be merged into.

    After a merge into main that is the commit before it. Two pull requests can both raise a version
    from 1 to 2, and only the second merge shows it.
    """
    if os.environ.get("GITHUB_EVENT_NAME") == "push":
        base = _git("rev-parse", "HEAD^1").strip()
    else:
        target = os.environ.get("GITHUB_BASE_REF") or "main"
        base = _git("merge-base", "HEAD", f"origin/{target}").strip()
    paths = sorted({path for files in VERSIONED.values() for path in files})
    there = _git("ls-tree", "-r", "-z", "--name-only", base, "--", *paths).split("\0")
    return {path: _git("show", f"{base}:{path}") for path in there if path}


def main() -> int:
    paths = files_in_git()
    found = [
        f"{path!a}: {problem}"  # as ASCII, because a Windows pipe cannot carry every character
        for path in paths
        for problem in problems(path, (ROOT / path).stat().st_size, paths)
    ]
    before = versioned_files_before()
    after = {path: (ROOT / path).read_text(encoding="utf-8") for path in before if path in paths}
    found += unversioned_changes(before, after)
    print("\n".join(found) if found else "No forbidden files and no silent change of results.")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
