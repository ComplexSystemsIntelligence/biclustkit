project = "biclustkit"
author = "János Abonyi"
copyright = "2026, János Abonyi"
import biclustkit
release = biclustkit.__version__
extensions = ["sphinx.ext.autodoc", "sphinx.ext.autosummary", "sphinx.ext.napoleon",
              "sphinx.ext.mathjax", "sphinx.ext.viewcode", "sphinx_gallery.gen_gallery"]
autosummary_generate = True
napoleon_numpy_docstring = True
html_theme = "pydata_sphinx_theme"
html_theme_options = {"github_url": "https://github.com/ComplexSystemsIntelligence/biclustkit"}
sphinx_gallery_conf = {"examples_dirs": "../examples", "gallery_dirs": "auto_examples",
                       "filename_pattern": "/plot_"}

# --- search and AI-assistant metadata (docs/_ext/csi_seo.py) -----------------
import os as _os  # noqa: E402
import sys as _sys  # noqa: E402

_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "_ext"))
extensions = list(extensions) + ["csi_seo"]

# GoatCounter page-view counter (added by add_goatcounter.py)
html_js_files = list(globals().get("html_js_files", [])) + [
    ("https://gc.zgo.at/count.js", {"async": "async", "data-goatcounter": "https://complexsystemsintelligence.goatcounter.com/count"}),
]
