from gnnid.common.seeds import generator


def draw(seed: int, purpose: str) -> list[int]:
    return generator(seed, purpose).integers(0, 1_000_000, size=5).tolist()


def test_same_seed_and_purpose_repeat_the_numbers() -> None:
    assert draw(7, "benign flows") == draw(7, "benign flows")


def test_seed_and_purpose_each_change_the_numbers() -> None:
    assert draw(7, "benign flows") != draw(8, "benign flows")
    assert draw(7, "benign flows") != draw(7, "attack flows")
