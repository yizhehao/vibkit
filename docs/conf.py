"""Sphinx configuration for VibKit documentation."""
from __future__ import annotations

import os
import sys

# Add project root to path so autodoc can find vibkit.
sys.path.insert(0, os.path.abspath(".."))

# Read version from pyproject.
from vibkit import __version__  # noqa: E402

project = "VibKit"
author = "VibKit Contributors"
release = __version__
version = __version__

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autodoc.typehints",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "myst_parser",
]

# MyST configuration.
myst_enable_extensions = ["colon_fence", "deflist", "substitution"]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# HTML output.
html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]

# Autodoc settings.
autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
    "member-order": "bysource",
}
autodoc_typehints = "description"
typehints_fully_qualified = True

# Napoleon (Google-style docstrings).
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_include_init_with_doc = True

# Intersphinx.
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
}
