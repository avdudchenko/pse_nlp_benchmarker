"""Static report site (M4): ``pse-bench report <results dir> [--out site]``."""

from .build import build_site
from .data import Report, load_results

__all__ = ["Report", "build_site", "load_results"]
