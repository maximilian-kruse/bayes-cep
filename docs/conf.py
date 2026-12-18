"""Sphinx configuration for the bayes-cep documentation."""

import re
import shutil
from importlib import metadata
from pathlib import Path

from sphinx.application import Sphinx

# -- Project information ---------------------------------------------------------------------------
project = "bayes-cep"
author = "Max Kruse"
copyright = "2026, Max Kruse"
try:
    release = metadata.version("bayes-cep")
except metadata.PackageNotFoundError:
    release = "unknown"

# -- General configuration -------------------------------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
    "sphinx_design",
    "myst_nb",
]
exclude_patterns = ["_build", "_templates", "**.ipynb_checkpoints"]
templates_path = ["_templates"]
default_role = "code"

# -- Markdown pages and notebooks ------------------------------------------------------------------
myst_enable_extensions = ["amsmath", "colon_fence", "dollarmath"]
myst_heading_anchors = 3
# The notebooks of the repository carry their outputs and are expensive (MAP, MCMC); the
# documentation shows the stored outputs and never executes them.
nb_execution_mode = "off"

# -- API documentation -----------------------------------------------------------------------------
autosummary_generate = True
autosummary_imported_members = False
# Types are documented in the docstrings.
autodoc_typehints = "none"
autodoc_member_order = "bysource"
autodoc_default_options = {"members": True, "show-inheritance": True}
autodoc_class_signature = "separated"
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_ivar = True
# Overview sections of module docstrings, listing names with a description
napoleon_custom_sections = [
    ("Classes", "params_style"),
    ("Functions", "params_style"),
    ("Constants", "params_style"),
    ("Types", "params_style"),
    ("Type aliases", "params_style"),
]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
    "ls_bayesian": ("https://maximilian-kruse.github.io/ls-bayesian", None),
    "pystuds": ("https://maximilian-kruse.github.io/pystuds", None),
}
intersphinx_timeout = 10

# -- HTML output -----------------------------------------------------------------------------------
html_theme = "pydata_sphinx_theme"
html_title = "bayes-cep"
html_static_path = ["_static"]
html_favicon = "images/favicon.svg"
html_css_files = ["custom.css"]
html_theme_options = {
    "logo": {
        "text": "bayes-cep",
        "image_light": "images/logo-light.svg",
        "image_dark": "images/logo-dark.svg",
    },
    "github_url": "https://github.com/maximilian-kruse/bayes-cep",
    "navigation_with_keys": False,
    "show_toc_level": 2,
    "footer_start": ["copyright"],
    "footer_end": ["theme-version"],
}


# -- Notebooks -------------------------------------------------------------------------------------
def _copy_notebooks(app: Sphinx) -> None:
    """Copy the demonstration notebooks, with their stored outputs, into the source tree.

    The notebooks live in `notebooks/`. MyST resolves relative links against the real path of a
    document, which breaks for symlinks that point out of the source tree, so they are copied.
    """
    source = Path(app.confdir).parent / "notebooks"
    target = Path(app.confdir) / "notebooks"
    shutil.copytree(
        source,
        target,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(".ipynb_checkpoints", "*.py", "__pycache__"),
    )


# -- Docstring preprocessing -----------------------------------------------------------------------
_INLINE_MATH = re.compile(r"(?<![\\$])\$(?!\$)(.+?)(?<![\\$])\$", re.DOTALL)
# The docstrings link as [`Name`][full.path.to.Name], which Sphinx does not know
_MARKDOWN_LINK = re.compile(r"\[`([^`\]]+)`\]\[([\w.]+)\]")


def _convert_dollar_math(
    app: Sphinx, what: str, name: str, obj: object, options: object, lines: list[str]
) -> None:
    """Convert the `$...$` and `$$...$$` math of the docstrings into reStructuredText.

    A display block, delimited by `$$` (on lines of its own, or at the start and the end of its
    first and last line), becomes a `math` directive; inline math becomes the `math` role. This has
    to happen on the raw text: reStructuredText would read a subscript like `u_\\nu` as a hyperlink
    reference before any later transform could see the math.
    """
    converted: list[str] = []
    in_block = False
    indent = ""
    for line in lines:
        parts = line.split("$$")
        if not in_block and len(parts) == 1:
            converted.append(line)
            continue
        if not in_block:
            indent = line[: len(line) - len(line.lstrip())]
            if parts[0].strip():
                converted.extend([parts[0].rstrip(), ""])
            converted.extend([f"{indent}.. math::", ""])
            parts = parts[1:]
            in_block = True
        # Here `parts` are the pieces of the line inside the block: a closing `$$` ends it
        content = parts[0]
        if content.strip():
            converted.append(f"{indent}   {content.strip()}")
        if len(parts) > 1:
            converted.append("")
            in_block = False
            if parts[1].strip():
                converted.extend([f"{indent}{parts[1].strip()}"])
            if len(parts) > 2:  # a second block on the same line is not supported
                converted.extend(f"{indent}{extra}" for extra in parts[2:])
    text = _INLINE_MATH.sub(lambda match: f":math:`{match.group(1)}`", "\n".join(converted))
    lines[:] = text.split("\n")


def _convert_markdown_links(
    app: Sphinx, what: str, name: str, obj: object, options: object, lines: list[str]
) -> None:
    """Turn the full-path links of the docstrings (`Name` in brackets, then [path]) into links."""
    text = _MARKDOWN_LINK.sub(
        lambda match: f":py:obj:`{match.group(1)} <{match.group(2)}>`", "\n".join(lines)
    )
    lines[:] = text.split("\n")


def _drop_methods_section(
    app: Sphinx, what: str, name: str, obj: object, options: object, lines: list[str]
) -> None:
    """Remove the `Methods:` overview from class docstrings.

    Napoleon turns it into method directives, which duplicate the ones autodoc generates for the
    members of the class.
    """
    start = next((index for index, line in enumerate(lines) if line.strip() == "Methods:"), None)
    if start is None:
        return
    end = start + 1
    while end < len(lines) and (not lines[end].strip() or lines[end].startswith((" ", "\t"))):
        end += 1
    del lines[start:end]


def setup(app: Sphinx) -> None:
    """Register the notebook copy step and the docstring preprocessing."""
    app.connect("builder-inited", _copy_notebooks)
    app.connect("autodoc-process-docstring", _convert_dollar_math, priority=90)
    app.connect("autodoc-process-docstring", _convert_markdown_links, priority=95)
    app.connect("autodoc-process-docstring", _drop_methods_section, priority=100)
