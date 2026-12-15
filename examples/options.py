#!/usr/bin/env python3

import os
import sys

# Add ../src to module paths
sys.path.append(
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'
    )
)

from typing import TYPE_CHECKING, cast

from matplotlib import pyplot as plt
from matplotlib.backend_tools import Cursors
from matplotlib.widgets import RadioButtons, Slider

try:
    import scipy
except ImportError:
    scipy = None  # type:ignore[assignment]

if TYPE_CHECKING:
    from collections.abc import Sequence

    from matplotlib.figure import SubFigure

from mpl_curve_editor import (
    Curve,
    CurveEditor,
    DragOverBehavior,
    EndPointConstraint,
    WidgetState,
)
from mpl_curve_editor.interp import LinearInterpolator


class Options:
    def __init__(self, curve: Curve):
        fig = plt.figure(layout='constrained', figsize=(10, 5))
        figs = cast(
            'Sequence[SubFigure]', fig.subfigures(1, 2, width_ratios=[2, 1])
        )
        axs = figs[0].subplots(
            3, 2, width_ratios=[2, 1], height_ratios=[2, 1, 1]
        )

        ax = axs[0][0]
        ax.set_title('Curve')
        self.editor = CurveEditor(ax, curve)

        ax = axs[0][1]
        ax.set_title('Endpoint constraint')
        epc_list = [c.name for c in EndPointConstraint]
        epc_idx = epc_list.index(self.editor.curve.endpoint_constraint.name)
        self.epc = RadioButtons(ax, epc_list, epc_idx)
        self.epc.on_clicked(self.set_endpoint_constraint)

        ax = axs[1][0]
        ax.set_title('Interpolator')
        interp_list = ['LinearInterpolator']
        if scipy is not None:
            interp_list += [
                'PchipInterpolator',
                'Akima1DInterpolator',
                'CubicSpline',
            ]
        interp_idx = interp_list.index(self.editor.curve.interpolator.__name__)
        self.interpolator = RadioButtons(ax, interp_list, interp_idx)
        self.interpolator.on_clicked(self.set_interpolator)

        ax = axs[1][1]
        ax.set_title('Change event')
        ev_list = ['change_start', 'change', 'change_end']
        ev_idx = ev_list.index('change')
        self.cid = self.editor.on_change(self.curve_changed)
        self.change_event = RadioButtons(ax, ev_list, ev_idx)
        self.change_event.on_clicked(self.set_change_event)

        ax = axs[2][0]
        ax.set_title('Sample count')
        self.sample = Slider(
            ax, '', 0, 100, valstep=1, valinit=self.editor.sample
        )
        self.sample.on_changed(self.set_sample)

        ax = axs[2][1]
        ax.set_title('Drag over behavior')
        dob_list = [b.name for b in DragOverBehavior]
        dob_idx = dob_list.index(self.editor.drag_over.name)
        self.dob = RadioButtons(ax, dob_list, dob_idx)
        self.dob.on_clicked(self.set_drag_over)

        axs = figs[1].subplots(len(WidgetState), 1)
        cur_list = [c.name for c in Cursors]
        self.cursors: list[RadioButtons] = []
        for i in range(len(WidgetState)):
            state = WidgetState(i)
            ax = axs[i]
            ax.set_title(f'{state.name.title()} cursor')
            cur_idx = cur_list.index(self.editor.cursors[i].name)
            cur = RadioButtons(ax, cur_list, cur_idx)
            cur.on_clicked(self.set_cursors)
            self.cursors.append(cur)

    @staticmethod
    def curve_changed(c: Curve) -> None:
        print(f'curve changed:\n{c.points.T}\n')

    def set_change_event(self, value: str | None) -> None:
        if value is not None:
            print(value)
            self.editor.disconnect(self.cid)
            self.cid = self.editor.on(value, self.curve_changed)

    def set_endpoint_constraint(self, value: str | None) -> None:
        if value is not None:
            self.editor.curve.endpoint_constraint = getattr(
                EndPointConstraint, value
            )

    def set_interpolator(self, value: str | None) -> None:
        if value is None or value == 'LinearInterpolator':
            self.editor.curve.interpolator = LinearInterpolator
            if self.editor.sample > 0:
                self.sample.set_val(0)
        elif scipy is not None:
            self.editor.curve.interpolator = getattr(scipy.interpolate, value)
            if self.editor.sample == 0:
                self.sample.set_val(self.editor.get_default_sample_count())
        self.editor.redraw()

    def set_sample(self, value: float) -> None:
        self.editor.sample = int(value)

    def set_drag_over(self, value: str | None) -> None:
        if value is not None:
            self.editor.drag_over = getattr(DragOverBehavior, value)

    def set_cursors(self, _value: str | None) -> None:
        self.editor.cursors = (
            getattr(Cursors, cursor.value_selected) for cursor in self.cursors
        )


def main() -> None:
    # Switch to the ToolManager backend to allow the curve
    # editor to modify the toolbar
    plt.rcParams['toolbar'] = 'toolmanager'

    # Use the dark theme
    # plt.style.use('dark_background')

    # Create a curve
    xs = [0, 0.5, 1]
    ys = [-1, -0.5, 1]
    curve = Curve([xs, ys], interpolator=LinearInterpolator)

    opts = Options(curve)

    plt.show()


if __name__ == '__main__':
    main()
