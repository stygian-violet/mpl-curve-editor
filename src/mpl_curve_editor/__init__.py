"""Curve editor widget for Matplotlib.

Module contents
---------------

.. autosummary::
   :signatures: none

   ~curve.Curve
   ~widget.CurveEditor
   ~widget.DragOverBehavior
   ~curve.EndPointConstraint
   ~widget.WidgetState
"""

from . import __about__
from .curve import Curve, EndPointConstraint
from .widget import CurveEditor, DragOverBehavior, WidgetState

__all__ = [
    'Curve',
    'CurveEditor',
    'DragOverBehavior',
    'EndPointConstraint',
    'WidgetState',
]
__version__ = __about__.version
