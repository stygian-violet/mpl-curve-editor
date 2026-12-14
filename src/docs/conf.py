# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

import os
import sys
from contextlib import suppress

from docutils import nodes
from docutils.transforms import Transform
from sphinx.application import Sphinx
from sphinx.util import logging
from sphinx_pyproject import SphinxConfig

sys.path.insert(0, os.path.abspath('..'))

import mpl_curve_editor

logger = logging.getLogger(__name__)

config = SphinxConfig(
    pyproject_file='../../pyproject.toml',
    globalns=globals(),
    config_overrides={'version': mpl_curve_editor.__version__},
)

with suppress(NameError):
    if isinstance(intersphinx_mapping, list):
        intersphinx_mapping = intersphinx_mapping[0]
    for k, v in intersphinx_mapping.items():
        if isinstance(v, str):
            intersphinx_mapping[k] = (v, None)

with suppress(NameError):
    if isinstance(autodoc_type_aliases, list):
        autodoc_type_aliases = autodoc_type_aliases[0]

with suppress(NameError):
    if isinstance(autodoc_default_options, list):
        autodoc_default_options = autodoc_default_options[0]

with suppress(NameError):
    numpydoc_validation_checks = set(numpydoc_validation_checks)

with suppress(NameError):
    if isinstance(numpydoc_xref_aliases, list):
        numpydoc_xref_aliases = numpydoc_xref_aliases[0]

with suppress(NameError):
    numpydoc_xref_ignore = set(numpydoc_xref_ignore)

with suppress(NameError):
    linkcode_blob = linkcode_blob.replace(
        '{version}', mpl_curve_editor.__version__
    )


class AddImageVariants(Transform):
    default_priority = 500

    def apply(self) -> None:
        light_class = 'only-light'
        dark_class = 'only-dark'
        uri_light = '-light'
        uri_dark = '-dark'

        # logger.info('Adding image variants')

        for node in self.document.findall(nodes.image):
            try:
                classes = node.attributes['classes']
                uri_base, uri_ext = os.path.splitext(node.attributes['uri'])
            except KeyError:
                continue

            if (
                light_class in classes
                or dark_class in classes
                or '://' in uri_base
            ):
                continue

            parent = node.parent
            idx = parent.index(node)

            dark = node.copy()
            dark.attributes['uri'] = f'{uri_base}{uri_dark}{uri_ext}'
            dark.attributes['classes'].append(dark_class)

            node.attributes['uri'] = f'{uri_base}{uri_light}{uri_ext}'
            node.attributes['classes'].append(light_class)

            node.insert(idx + 1, dark)

            # logger.info(idx)
            # logger.info(repr(node.attributes))


def setup(app: Sphinx) -> None:
    app.add_transform(AddImageVariants)
