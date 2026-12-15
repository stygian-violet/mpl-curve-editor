mpl-curve-editor
================

.. image:: https://img.shields.io/pypi/v/mpl-curve-editor.svg
   :target: https://pypi.python.org/pypi/mpl-curve-editor
.. image:: https://img.shields.io/pypi/status/mpl-curve-editor.svg
   :target: https://pypi.python.org/pypi/mpl-curve-editor
.. image:: https://img.shields.io/pypi/format/mpl-curve-editor.svg
   :target: https://pypi.python.org/pypi/mpl-curve-editor
.. image:: https://img.shields.io/pypi/pyversions/mpl-curve-editor.svg
   :target: https://python.org
.. image:: https://img.shields.io/pypi/l/mpl-curve-editor.svg
   :target: https://github.com/stygian-violet/mpl-curve-editor/blob/master/LICENSE

Overview
--------

Curve editor widget for `Matplotlib <https://github.com/matplotlib/matplotlib>`__.

.. image:: https://raw.githubusercontent.com/stygian-violet/mpl-curve-editor/master/src/docs/img/demo-light.webp
   :alt: Demonstration of mpl-curve-editor capabilities.

Requirements
------------

- `Python <https://www.python.org/>`__ >=3.10

Installation
------------

.. code-block:: bash

    # Default installation
    pip install mpl-curve-editor

    # Install additional dependencies for smooth interpolation
    pip install mpl-curve-editor[interpolation]

Usage
-----

-  `Examples
   <https://stygian-violet.github.io/mpl-curve-editor/examples/index.html>`__
-  `API reference
   <https://stygian-violet.github.io/mpl-curve-editor/api/mpl_curve_editor.html>`__

Interface
---------

.. |reset| image:: https://raw.githubusercontent.com/stygian-violet/mpl-curve-editor/master/src/docs/img/reset-light.png
   :alt: Reset curve
.. |reset-ipympl| image:: https://raw.githubusercontent.com/stygian-violet/mpl-curve-editor/master/src/docs/img/reset-ipympl-light.png
   :alt: Reset curve (ipympl)

- Left click to add a control point.
- Right click a control point to delete it.
- Left click and drag a control point to move it.
- Click |reset| / |reset-ipympl| on the toolbar to reset the curve to its initial state.

Development
-----------

Requires `Hatch <https://hatch.pypa.io/>`__.

Building
^^^^^^^^

.. code-block:: bash

    hatch run docs:build
    hatch build

Generating icons
^^^^^^^^^^^^^^^^

Requires `FreeCAD <https://www.freecad.org/>`__
and `CairoSVG <https://cairosvg.org/>`__.

.. code-block:: bash

    ./tools/generate_icons.py

Testing
^^^^^^^

.. code-block:: bash

    hatch test --cover

Linting
^^^^^^^

.. code-block:: bash

    hatch check

Uploading
^^^^^^^^^

The package is built and uploaded by
`GitHub Actions <https://github.com/stygian-violet/mpl-curve-editor/blob/master/.github/workflows/release.yml>`__
when a version tag is pushed.

Licenses
--------

-  `mpl-curve-editor <https://github.com/stygian-violet/mpl-curve-editor/blob/master/LICENSE>`__
