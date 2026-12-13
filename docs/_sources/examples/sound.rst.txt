Audio filter
============

.. image:: img/sound.webp
   :alt: Screenshot of the sound example.
   :width: 100%

In this example, an audio stream is filtered with an equalization curve
controlled by a curve editor.

This example requires `sounddevice <https://pypi.org/project/sounddevice/>`__
for audio playback.

The use of the following classes and methods is shown in this example:

* :class:`mpl_curve_editor.curve.Curve`
* :meth:`mpl_curve_editor.curve.Curve.__call__`
* :class:`mpl_curve_editor.widget.CurveEditor`
* :meth:`mpl_curve_editor.widget.CurveEditor.on_change`

.. literalinclude:: ../../../examples/sound.py
   :language: python
   :lines: 13-
