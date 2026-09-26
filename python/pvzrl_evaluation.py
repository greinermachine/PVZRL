"""Compatibility launcher for :mod:`pvzrl.adventure.evaluation`."""

from importlib import import_module
from runpy import run_module
import sys


_TARGET = "pvzrl.adventure.evaluation"

if __name__ == "__main__":
    run_module(_TARGET, run_name="__main__")
else:
    sys.modules[__name__] = import_module(_TARGET)
