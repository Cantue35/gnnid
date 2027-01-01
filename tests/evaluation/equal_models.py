"""How often does the interval of two equally good models contain zero? It should be about 95 %.

The long version, which takes some minutes: uv run python -m tests.evaluation.equal_models 1000
"""

import sys

import numpy as np

from gnnid.common.seeds import generator
from gnnid.evaluation.comparison import NO_CLEAR_DIFFERENCE, compare

WINDOWS = 400
FLOWS, ATTACKS = 10, 3  # in every window, and in every window with an attack
FIRST_ATTACK = 50


def share_with_zero(datasets: int, attack_windows: int, alike: float) -> float:
    """`alike` is the correlation between a window and the next one, as an attack goes on."""
    windows = np.repeat(np.arange(WINDOWS), FLOWS)
    during = (windows >= FIRST_ATTACK) & (windows < FIRST_ATTACK + attack_windows)
    is_attack = during & (np.arange(len(windows)) % FLOWS < ATTACKS)
    found = 0
    for dataset in range(datasets):
        rng = generator(dataset, "two equally good models")
        for_both = _of_windows(rng, alike) + is_attack * 2
        scores = [
            for_both + _of_windows(rng, alike) + rng.normal(size=len(windows)) for _ in range(2)
        ]
        found += compare(windows, is_attack, *scores).verdict("one", "other") == NO_CLEAR_DIFFERENCE
    return found / datasets


def _of_windows(rng: np.random.Generator, alike: float) -> np.ndarray:
    """What all flows of a window have in common. It changes slowly from window to window."""
    steps = rng.normal(size=WINDOWS)
    level = np.empty(WINDOWS)
    level[0] = steps[0]
    for i in range(1, WINDOWS):
        level[i] = alike * level[i - 1] + np.sqrt(1 - alike**2) * steps[i]
    return np.repeat(level, FLOWS)


if __name__ == "__main__":
    for attack_windows in (300, 60):
        for alike in (0, 0.8):
            share = share_with_zero(int(sys.argv[1]), attack_windows, alike)
            line = f"{attack_windows} windows with attacks, alike {alike}: {share:.1%}\n"
            sys.stdout.write(line)
