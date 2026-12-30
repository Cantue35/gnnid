"""Random numbers that repeat."""

import hashlib

import numpy as np


def generator(seed: int, purpose: str) -> np.random.Generator:
    """A random number generator for one purpose, such as "benign flows".

    Every purpose gets its own stream, so adding a random draw in one place changes no numbers
    anywhere else.
    """
    digest = hashlib.sha256(purpose.encode("utf-8")).digest()
    return np.random.default_rng([seed, int.from_bytes(digest[:8], "big")])
