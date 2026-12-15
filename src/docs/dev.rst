Development
===========

Requirements
------------

* `Hatch <https://hatch.pypa.io/>`__

Building
--------

.. code-block:: bash

    hatch run docs:build
    hatch build

Generating icons
----------------

Requires `FreeCAD <https://www.freecad.org/>`__
and `CairoSVG <https://cairosvg.org/>`__.

.. code-block:: bash

    ./tools/generate_icons.py

Testing
-------

.. code-block:: bash

    hatch test --cover

Linting
-------

.. code-block:: bash

    hatch check

Uploading
---------

The package is built and uploaded by
`GitHub Actions <https://github.com/stygian-violet/mpl-curve-editor/blob/master/.github/workflows/release.yml>`__
when a version tag is pushed.
