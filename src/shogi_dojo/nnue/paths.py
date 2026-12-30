"""Where datasets and training output live.

Both are large and often kept on another drive, at a different place on
every computer. So config files only name the part below one parent folder,
and the environment variable ``SHOGIDOJO_DATA_DIR`` names that folder:

    export SHOGIDOJO_DATA_DIR=/path/to/datasets

Absolute paths are used as they are.
"""

from __future__ import annotations

import os
from pathlib import Path

DATA_DIR_VARIABLE = "SHOGIDOJO_DATA_DIR"


def resolve_path(path: str | Path) -> Path:
    """Turn a relative path into one inside ``$SHOGIDOJO_DATA_DIR``."""
    path = Path(path).expanduser()
    if path.is_absolute():
        return path
    root = os.environ.get(DATA_DIR_VARIABLE)
    if not root:
        raise RuntimeError(
            f"{path} is a relative path, so the environment variable "
            f"{DATA_DIR_VARIABLE} must name the folder that contains it, e.g.\n"
            f"    export {DATA_DIR_VARIABLE}=/path/to/datasets")
    root = Path(root).expanduser()
    if not root.is_dir():  # e.g. the drive is not connected
        raise FileNotFoundError(f"{DATA_DIR_VARIABLE} is not a folder: {root}")
    return root / path


def resolve_data_path(path: str | Path) -> Path:
    """Like :func:`resolve_path`, for a file that must already exist."""
    path = resolve_path(path)
    if not path.is_file():
        raise FileNotFoundError(f"data file not found: {path}")
    return path
