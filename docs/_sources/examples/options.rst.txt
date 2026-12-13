Options
=======

.. image:: img/options.webp
   :alt: Screenshot of the options example.
   :width: 100%

This example demonstrates the properties and events of a curve editor.

To demonstrate the use of non-linear interpolators, the
:ref:`interpolation <deps-interpolation>` optional dependency group must be
installed.

The use of the following attributes, properties and methods is shown in this
example:

* :attr:`mpl_curve_editor.curve.Curve.endpoint_constraint <mpl_curve_editor.curve.Curve>`
* :attr:`mpl_curve_editor.curve.Curve.interpolator`
* :attr:`mpl_curve_editor.widget.CurveEditor.cursors`
* :attr:`mpl_curve_editor.widget.CurveEditor.drag_over <mpl_curve_editor.widget.CurveEditor>`
* :attr:`mpl_curve_editor.widget.CurveEditor.sample`
* :meth:`mpl_curve_editor.widget.CurveEditor.on`
* :meth:`mpl_curve_editor.widget.CurveEditor.disconnect`

.. literalinclude:: ../../../examples/options.py
   :language: python
   :lines: 13-
