"""Compatibility launcher for :mod:`pvzrl.cli.train`.

Existing PowerShell commands may keep invoking ``python/train_ppo.py`` while
imports should use the canonical package module.
"""

from importlib import import_module
from runpy import run_module
import sys


_TARGET = "pvzrl.cli.train"

if __name__ == "__main__":
    run_module(_TARGET, run_name="__main__")
else:
    sys.modules[__name__] = import_module(_TARGET)
