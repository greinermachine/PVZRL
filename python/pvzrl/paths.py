"""Stable repository paths for modules nested inside the PvZRL package."""

from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
PYTHON_ROOT = PACKAGE_ROOT.parent
PROJECT_ROOT = PYTHON_ROOT.parent

