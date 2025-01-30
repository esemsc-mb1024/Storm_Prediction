# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'Lightning Predictions Project - Group Lee'
copyright = '2025, Miles Weberman, Shaily Desai, Si Gou, Matthew Barrett, Anmol Gupta, Ao Shen, Shile Liu, Ruochen Zhang'
author = 'Miles Weberman, Shaily Desai, Si Gou, Matthew Barrett, Anmol Gupta, Ao Shen, Shile Liu, Ruochen Zhang'
release = '0.1'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    'sphinx.ext.autodoc',      # Automatically generate API documentation from docstrings
    'sphinx.ext.napoleon',     # Support for Google-style and NumPy-style docstrings
    'sphinx.ext.viewcode',     # Add links to source code
    'sphinx.ext.autosummary',  # Generate summaries for modules
]

autosummary_generate = True

templates_path = ['_templates']
exclude_patterns = []



# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'alabaster'
html_static_path = ['_static']
