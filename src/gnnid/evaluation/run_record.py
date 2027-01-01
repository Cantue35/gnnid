"""One file per run, with everything needed to repeat it and to check its numbers (E16)."""

import hashlib
import os
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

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


class RunRecord(Frozen):
    data: str  # the source of the flows, with its settings
    split: str
    split_sha256: str
    split_version: int
    metrics_version: int
    model: str
    seed: int
    code: Code
    libraries: dict[str, str]
    threads: int  # a network adds up in another order with another number of threads
    predictions_sha256: str
    threshold: float  # of the attack score, for `unseen_attacks`
    metrics: Metrics
    unseen_attacks: UnseenAttackMetrics
    not_scored: dict[str, NotScored]
    attacks_with_known_address: Metric  # a share of the attack flows in the test, see E7
    measured: Measured

    @property
    def file_name(self) -> str:
        return f"{self.split}.{self.model}.{self.seed}.json".replace(" ", "-")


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
