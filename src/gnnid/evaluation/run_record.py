"""One file per run, with everything needed to repeat it and to check its numbers (E16)."""

import hashlib
import os
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from typing import Annotated

import numpy as np
from pydantic import BaseModel, ConfigDict, StringConstraints

from gnnid.common.metrics import Metric, Metrics, UnseenAttackMetrics

ROOT = Path(__file__).resolve().parents[3]


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Code(Frozen):
    commit: str
    has_local_changes: bool


class Measured(Frozen):
    """What differs between two runs of the same code with the same seed."""

    training_seconds: float
    prediction_seconds: (
        float  # without building the graphs, so this is not the inference time (E14)
    )
    processor: str


class NotScored(Frozen):
    """Flows of one class in the test that are not scored. What a model calls them is no result."""

    flows: int
    called_attack: int
    above_threshold: int


class Attempt(Frozen):
    """What is known about a run before it starts."""

    data: str  # the source of the flows, with its settings
    split: str
    split_sha256: str
    split_version: int
    model: str
    seed: int
    code: Code
    libraries: dict[str, str]
    threads: int  # a network adds up in another order with another number of threads

    @property
    def file_name(self) -> str:
        return f"{self.split}.{self.model}.{self.seed}.json".replace(" ", "-")


class RunRecord(Attempt):
    metrics_version: int
    predictions_sha256: str
    threshold: float  # of the attack score, for `unseen_attacks`
    metrics: Metrics
    unseen_attacks: UnseenAttackMetrics
    not_scored: dict[str, NotScored]
    attacks_with_known_address: Metric  # a share of the attack flows in the test, see E7
    measured: Measured


class UnusedRun(Frozen):
    """A run that failed or was discarded. It stays on record and never enters a table (E17)."""

    reason: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    run: RunRecord | Attempt  # if it failed, there are no results


UNUSED = "unused"  # the folder for them, next to the other runs


def store(run: RunRecord | UnusedRun, folder: Path, *, replace: bool = False) -> Path:
    """Write the file of a run. This fails if the file exists, so no run replaces another.

    The file gets its name only when it is complete. So whatever interrupts this, there is no half
    file, and with `replace` the old one is still there.
    """
    path = (
        folder / run.file_name
        if isinstance(run, RunRecord)
        else folder / UNUSED / run.run.file_name
    )
    if path.exists() and not replace:
        raise FileExistsError(f"{path} exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_suffix(".draft")
    draft.write_text(run.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
    draft.replace(path)
    return path


def discard(path: Path, reason: str) -> None:
    """Move a stored run, or all runs directly in a folder, to the unused ones."""
    for file in sorted(path.glob("*.json")) if path.is_dir() else [path]:
        run = RunRecord.model_validate_json(file.read_text(encoding="utf-8"))
        store(UnusedRun(reason=reason, run=run), file.parent)
        file.unlink()


def code_in_use() -> Code:
    """Ask before the first run. Later, the files may no longer be the ones that Python loaded.

    Stored runs in results/ are not code, so they do not count as a change.
    """
    changes = _git("status", "--porcelain", "--", ".", ":!results")
    return Code(commit=_git("rev-parse", "HEAD"), has_local_changes=bool(changes))


def is_on_main(commit: str) -> bool:
    command = ["git", "merge-base", "--is-ancestor", commit, "origin/main"]
    return subprocess.run(command, cwd=ROOT, capture_output=True, check=False).returncode == 0


def processor() -> str:
    return f"{platform.system()} {platform.machine()}, {os.cpu_count()} threads"


def libraries() -> dict[str, str]:
    names = ("numpy", "polars", "scikit-learn", "torch", "torch-geometric")
    return {"python": platform.python_version()} | {name: version(name) for name in names}


def hash_predictions(classes: np.ndarray, attack_score: np.ndarray) -> str:
    digest = hashlib.sha256("\n".join(classes.tolist()).encode("utf-8"))
    digest.update(attack_score.astype("<f8").tobytes())
    return digest.hexdigest()


def _git(*arguments: str) -> str:
    command = ["git", *arguments]
    return subprocess.run(
        command, cwd=ROOT, capture_output=True, encoding="utf-8", check=True
    ).stdout.strip()
