"""Import an optional package, or say which pystilt extra installs it."""

from __future__ import annotations

import importlib
from types import ModuleType


def import_optional(name: str, extra: str) -> ModuleType:
    """
    Return the module *name*, imported.

    Raises
    ------
    ImportError
        If *name* is not installed, naming the pystilt *extra* that installs
        it. A package that *name* itself needs and is missing is a broken
        install, not a missing extra, and its error is raised unchanged.
    """
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name != name.partition(".")[0]:
            raise
        raise ImportError(
            f"{name} is not installed. It comes with the {extra} extra: "
            f'pip install "pystilt[{extra}]"'
        ) from error
