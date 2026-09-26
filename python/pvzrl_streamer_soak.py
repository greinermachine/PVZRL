"""Compatibility launcher for :mod:`pvzrl.streamer.soak`."""

from importlib import import_module
from runpy import run_module
import sys


_TARGET = "pvzrl.streamer.soak"

if __name__ == "__main__":
    run_module(_TARGET, run_name="__main__")
else:
    sys.modules[__name__] = import_module(_TARGET)
