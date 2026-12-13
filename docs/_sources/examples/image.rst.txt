Image filter
============

.. image:: img/image.webp
   :alt: Screenshot of the image example.
   :width: 100%

In this example, the pixel values of an image are remapped along a curve
controlled by a curve editor.

The use of the following classes and methods is shown in this example:

* :class:`mpl_curve_editor.curve.Curve`
* :meth:`mpl_curve_editor.curve.Curve.__call__`
* :class:`mpl_curve_editor.curve.EndPointConstraint`
* :class:`mpl_curve_editor.widget.CurveEditor`
* :meth:`mpl_curve_editor.widget.CurveEditor.on_change`

.. literalinclude:: ../../../examples/image.py
   :language: python
   :lines: 13-
