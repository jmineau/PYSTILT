"""Sphinx configuration for the live PYSTILT docs."""

from __future__ import annotations

import sys
from importlib.metadata import version as _version
from pathlib import Path

from sphinx.application import Sphinx
from sphinx.errors import PycodeError
from sphinx.pycode import ModuleAnalyzer

DOCS = Path(__file__).resolve().parent

sys.path.insert(0, str(DOCS / "_ext"))

PYDANTIC_AUTODOC_EXCLUDES = {
    "model_config",
    "model_fields",
    "model_computed_fields",
    "model_extra",
    "model_fields_set",
    "DEFAULT_TARGET",
}

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "PYSTILT"
copyright = "2026, James Mineau"
author = "James Mineau"
release = _version("pystilt")  # from git tags, via setuptools-scm
version = release
# Builds from main (and local builds) are "dev"; release builds are their version.
version_match = "dev" if (".dev" in release or "+" in release) else release

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "config_docs",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx.ext.githubpages",
    "matplotlib.sphinxext.plot_directive",  # `.. plot::` runs code, shows the figure
    "IPython.sphinxext.ipython_directive",  # `.. ipython::` runs code in an .rst page
    "IPython.sphinxext.ipython_console_highlighting",  # colors its In/Out prompts
    "sphinx_autodoc_typehints",
    "sphinx_copybutton",
    "sphinx_design",
    "api_pages",  # _ext/api_pages.py: which members a class page lists; after autodoc
]

templates_path = ["_templates"]
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "reference/_api/*.__init__.rst",
]

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "pydata_sphinx_theme"
html_title = f"{project} {version_match}"  # the site title (tab, search); not the full dev version
html_static_path = ["_static"]
html_css_files = ["custom.css"]

# Optional branding: drop files in docs/_static/ and the site uses them.
#   logo.svg (logo_dark.svg for the dark theme), favicon.ico, social-preview.png
# The preview image is the picture Slack, Discord and the like show for a link;
# they need a full URL, so it is read from the main branch on GitHub.
_static = Path(__file__).parent / "_static"
if (_static / "favicon.ico").exists():
    html_favicon = "_static/favicon.ico"

html_theme_options = {
    "announcement": (
        "PYSTILT is in alpha: names and options may change between releases."
    ),
    "github_url": "https://github.com/jmineau/PYSTILT",
    "show_toc_level": 2,
    "navbar_align": "left",
    "navigation_depth": 3,
    "secondary_sidebar_items": ["page-toc", "edit-this-page", "sourcelink"],
    "header_links_before_dropdown": 6,
    # The navbar shows the name alone (it defaults to html_title); the version
    # switcher already says which version this is.
    # Text only here; the image is added below when docs/_static/logo.svg exists.
    "logo": {"text": project},
    "navbar_end": ["version-switcher", "theme-switcher", "navbar-icon-links"],
    # The version dropdown. The Documentation workflow publishes dev/ (main),
    # one folder per release and stable/, and writes switcher.json listing them.
    "switcher": {
        "json_url": "https://jmineau.github.io/PYSTILT/switcher.json",
        "version_match": version_match,
    },
    "check_switcher": False,  # switcher.json exists only on the deployed site
    "show_version_warning_banner": True,  # point old versions at the latest
    "footer_start": ["copyright"],
    "footer_end": ["sphinx-version", "theme-version"],
}

html_context = {
    "github_user": "jmineau",
    "github_repo": "PYSTILT",
    "github_version": "main",
    "doc_path": "docs",
    "og_description": "A Python implementation of the STILT Lagrangian atmospheric transport model.",
    "og_image": (
        "https://raw.githubusercontent.com/jmineau/PYSTILT/main/docs/_static/social-preview.png"
        if (_static / "social-preview.png").exists()
        else ""
    ),
}

if (_static / "logo.svg").exists():
    html_theme_options["logo"]["image_light"] = "_static/logo.svg"
    _dark = "logo_dark.svg" if (_static / "logo_dark.svg").exists() else "logo.svg"
    html_theme_options["logo"]["image_dark"] = f"_static/{_dark}"

# -- Extension configuration -------------------------------------------------

# Napoleon settings
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = True
napoleon_include_private_with_doc = False
napoleon_include_special_with_doc = True
napoleon_use_admonition_for_examples = False
napoleon_use_admonition_for_notes = False
napoleon_use_admonition_for_references = False
napoleon_use_ivar = True  # what a class page's tables leave in "Attributes"
napoleon_use_param = True
napoleon_use_rtype = True
napoleon_preprocess_types = False
napoleon_type_aliases = None
napoleon_attr_annotations = True

# Autodoc settings
autodoc_default_options = {
    "member-order": "bysource",
    "exclude-members": ",".join(sorted(PYDANTIC_AUTODOC_EXCLUDES | {"__weakref__"})),
}
autoclass_content = "class"
autodoc_class_signature = "mixed"
autodoc_typehints = "description"

autodoc_mock_imports = ["cartopy"]

autodoc_type_aliases = {
    "ProjectConfig": "runtraj.config.ProjectConfig",
    "Release": "runtraj.releases.Release",
    # Two documented classes of each name: the particle part's, which the
    # workers and stages take, and STILT's subclass (stilt.Project). A hint
    # names the class its module imports, and modules of the core import the
    # particle part's.
    "Project": "runtraj.project.Project",
    "Simulation": "runtraj.simulation.Simulation",
}

# Autosummary settings
autosummary_generate = True
autosummary_generate_overwrite = True
# The function stilt.background and the class Background would get pages
# whose names differ only by case, which overwrite each other on macOS and
# Windows.
autosummary_filename_map = {"stilt.Background": "stilt.Background-class"}
set_type_checking_flag = True

# Examples run when the docs build, so they show real output and fail the build
# when they break. A `.. plot::` directive (in a docstring's Examples section or
# on any page) shows its code and the figure it draws.
plot_include_source = True
plot_html_show_source_link = False
plot_html_show_formats = False
plot_formats = [("png", 100)]

# In an .rst page, `.. ipython:: python` runs its code and shows each line with
# its output; a block that raises or warns fails the build. Its figures (a line
# `@savefig name.png` above the plotting call) are saved under docs/_build.
ipython_savefig_dir = "_build/savefig"

# Intersphinx settings
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    # The rest come from the `docs_intersphinx` Copier answer (name: docs URL);
    # change them with `copier update --data docs_intersphinx=...`, not here.
    "arlmet": ("https://jmineau.github.io/arl-met/stable/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "pyarrow": ("https://arrow.apache.org/docs/", None),
    "pydantic": ("https://pydantic.dev/docs/validation/latest/", None),
    "pyproj": ("https://pyproj4.github.io/pyproj/stable/", None),
    # runtraj comes from a commit on its main until 0.1.0a9, so link to its dev docs;
    # back to stable/ with the pin to that release.
    "runtraj": ("https://jmineau.github.io/runtraj/dev/", None),
    "shapely": ("https://shapely.readthedocs.io/en/stable/", None),
    "xarray": ("https://docs.xarray.dev/en/stable/", None),
}

typehints_fully_qualified = False


def skip_pydantic_members(
    app: object,
    what: str,
    name: str,
    obj: object,
    skip: bool,
    options: object,
) -> bool | None:
    """Hide Pydantic implementation attributes from generated API docs."""
    if name in PYDANTIC_AUTODOC_EXCLUDES or name.startswith("__pydantic_"):
        return True
    return None


def trim_class_docstrings(
    app: object,
    what: str,
    name: str,
    obj: object,
    options: object,
    lines: list[str],
) -> None:
    """
    Drop a config model's Attributes and Methods sections, keeping its parameters.

    The ``config-model`` directive renders a model's fields. For other classes,
    ``api_pages`` drops only what the class page's tables list, so the
    descriptions of the rest (a ``NamedTuple``'s fields, say) stay.
    """
    if what != "class" or not hasattr(obj, "model_fields"):
        return

    drop_sections = {"Attributes", "Methods"}
    for i in range(len(lines) - 1):
        title = lines[i].strip()
        underline = lines[i + 1].strip()
        if title in drop_sections and underline and set(underline) == {"-"}:
            del lines[i:]
            break

    while lines and not lines[-1].strip():
        lines.pop()


def reexported_data_comment(
    app: Sphinx,
    what: str,
    name: str,
    obj: object,
    options: object,
    lines: list[str],
) -> None:
    """
    Give module data that a package re-exports the comment where it is written.

    autodoc looks for the ``#:`` comment of module data in the module the page
    names it under. ``runtraj.particles`` only imports ``PARTICLE_SCHEMA``
    from ``runtraj.particles.table``, so its page showed the docstring of the
    object's type ("Built-in immutable sequence.") and not the comment. This
    takes the comment from the first module, the named one or a submodule
    already imported, that holds the object under that name and comments it.
    """
    if what != "data":
        return
    package, _, attr = name.rpartition(".")
    homes = [package, *sorted(m for m in sys.modules if m.startswith(f"{package}."))]
    for home in homes:
        try:
            analyzer = ModuleAnalyzer.for_module(home)
            comment = analyzer.find_attr_docs().get(("", attr))
        except PycodeError:  # no source, such as a compiled module
            continue
        if comment and getattr(sys.modules[home], attr, None) is obj:
            app.env.note_dependency(analyzer.srcname)  # an edit rebuilds the page
            lines[:] = comment
            return


def setup(app: object) -> None:
    """Register Sphinx hooks for API doc cleanup, and draw the docs' maps on tiles."""
    import docs_examples

    docs_examples.use_tiles()  # tiles kept in docs/_tiles: no network, the same every build
    app.connect("autodoc-skip-member", skip_pydantic_members)
    app.connect("autodoc-process-docstring", trim_class_docstrings)
    # Ahead of napoleon (priority 500), which reads the comment it gets.
    app.connect("autodoc-process-docstring", reexported_data_comment, priority=400)
