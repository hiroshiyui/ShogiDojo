"""How our USI engine introduces itself.

This is a module of its own because it must not import PyTorch. Loading
PyTorch takes seconds (over 10 on a busy computer), and Shogi apps give up on
an engine that does not answer ``usi`` quickly; ShogiHome waits 10 seconds.
``scripts/bonanza/usi_engine.py`` therefore answers first and loads later.
"""


def identity_lines(name: str, simulations: int) -> list[str]:
    """The answer to the ``usi`` command: name, options and ``usiok``."""
    return [
        f"id name {name}",
        "id author The Computer Shogi Studies Research Group",
        f"option name Simulations type spin default {simulations} min 1 max 1000000",
        "usiok",
    ]
