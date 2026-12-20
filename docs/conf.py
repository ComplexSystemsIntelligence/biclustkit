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
