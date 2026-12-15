import math
from collections.abc import Generator, Iterable
from enum import Enum
from itertools import repeat
from math import isclose
from typing import Any
from unittest.mock import Mock

import numpy as np
import numpy.typing as npt
import pytest
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.backend_bases import MouseButton, MouseEvent
from matplotlib.backend_tools import Cursors
from matplotlib.figure import Figure
from matplotlib.testing.decorators import check_figures_equal
from numpy.testing import assert_allclose

from mpl_curve_editor import Curve, CurveEditor
from mpl_curve_editor import DragOverBehavior as DOB
from mpl_curve_editor import EndPointConstraint as EC
from mpl_curve_editor import WidgetState as WS
from mpl_curve_editor.interp import LinearInterpolator

FIGURE_TOLERANCE = 0.01


class MouseEventType(Enum):
    PRESS = 'button_press_event'
    RELEASE = 'button_release_event'
    MOVE = 'motion_notify_event'


@pytest.fixture
def axes() -> Generator[Axes, None, None]:
    fig, ax = plt.subplots()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    yield ax
    plt.close(fig)


def do_mouse_event(
    ax: Axes,
    event: MouseEventType,
    x: float | None,
    y: float | None,
    button: MouseButton | None,
) -> None:
    xy = (x if x is not None else 0, y if y is not None else 0)
    xt, yt = ax.transData.transform(xy)
    ev = MouseEvent(event.value, ax.figure.canvas, xt, yt, button)
    ev.inaxes = ax
    ev.xdata, ev.ydata = x, y
    ev.canvas.callbacks.process(ev.name, ev)


@check_figures_equal(tol=FIGURE_TOLERANCE)
def test_widget_create(fig_test: Figure, fig_ref: Figure) -> None:
    xs = np.linspace(0, 4, 8)
    ys = np.sin(xs)

    ax = fig_test.subplots()
    ax.set_xlim(min(xs), max(xs))
    ax.set_ylim(min(ys), max(ys))
    curve = Curve([xs, ys], interpolator=LinearInterpolator)
    widget = CurveEditor(ax, curve, useblit=False)

    axr = fig_ref.subplots()
    axr.set_xlim(*ax.get_xlim())
    axr.set_ylim(*ax.get_ylim())
    axr.plot(xs, ys, marker=widget.mpl_points.get_marker())


@check_figures_equal(tol=FIGURE_TOLERANCE)
def test_widget_sample(fig_test: Figure, fig_ref: Figure) -> None:
    class TestInterpolator:
        def __init__(self, *_: Any):
            pass

        def __call__(self, xs: npt.ArrayLike) -> np.ndarray:
            return np.sin(2 * math.pi * np.array(xs))

    sample = 10
    points = [[0, 0.25, 1], [0.0, 1.0, 0.0]]

    ax = fig_test.subplots()
    ax.set_xlim(0, 1)
    ax.set_ylim(-1, 1)
    curve = Curve(points, interpolator=TestInterpolator)
    widget = CurveEditor(ax, curve, sample=sample)

    xs = np.concatenate((points[0], np.linspace(0, 1, sample + 2)))
    xs = np.unique(xs)
    axr = fig_ref.subplots()
    axr.set_xlim(*ax.get_xlim())
    axr.set_ylim(*ax.get_ylim())
    axr.plot(xs, TestInterpolator()(xs))
    axr.scatter(points[0], points[1], marker=widget.mpl_points.get_marker())


@pytest.mark.parametrize('useblit', [False, True])
@check_figures_equal(tol=FIGURE_TOLERANCE)
def test_widget_edit(useblit: bool, fig_test: Figure, fig_ref: Figure) -> None:
    ax = fig_test.subplots()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    curve = Curve([[0, 1], [0, 0]], interpolator=LinearInterpolator)
    widget = CurveEditor(ax, curve, useblit=useblit)
    if useblit and (widget.canvas is None or not widget.canvas.supports_blit):
        pytest.skip('matplotlib backend does not support blitting')
    do_mouse_event(ax, MouseEventType.PRESS, 0.25, 0.25, MouseButton.LEFT)
    do_mouse_event(ax, MouseEventType.MOVE, 0.5, 0.25, MouseButton.LEFT)
    do_mouse_event(ax, MouseEventType.RELEASE, 0.5, 0.25, MouseButton.LEFT)
    assert_allclose(curve.points, [[0, 0.5, 1], [0, 0.25, 0]])

    axr = fig_ref.subplots()
    axr.set_xlim(*ax.get_xlim())
    axr.set_ylim(*ax.get_ylim())
    axr.plot(
        curve.points[0], curve.points[1], marker=widget.mpl_points.get_marker()
    )


@pytest.mark.parametrize(
    ('x', 'y', 'drag', 'points', 'start_calls', 'change_calls', 'end_calls'),
    [
        (0, 0, 3, [[0, 1], [0.75, 0]], 1, 3, 1),
        (0.5, 0, 3, [[0, 0.75, 1], [0, 0.75, 0]], 1, 4, 1),
        (0, 0, 0, [[0, 1], [0, 0]], 1, 0, 1),
        (0.5, 1, 0, [[0, 0.5, 1], [0, 1, 0]], 1, 1, 1),
    ],
)
def test_widget_left_click_and_drag(
    axes: Axes,
    x: float,
    y: float,
    drag: int,
    points: list[list[float]],
    start_calls: int,
    change_calls: int,
    end_calls: int,
) -> None:
    start = Mock()
    change = Mock()
    end = Mock()
    curve = Curve([[0, 1], [0, 0]], EC.FIXED_X)
    widget = CurveEditor(axes, curve)
    widget.on_change_start(start)
    widget.on_change(change)
    widget.on_change_end(end)

    x1, y1 = x, y
    do_mouse_event(axes, MouseEventType.PRESS, x, y, MouseButton.LEFT)
    for i in range(drag):
        x1 = 0.25 * (i + 1)
        y1 = x1
        do_mouse_event(axes, MouseEventType.MOVE, x1, y1, MouseButton.LEFT)
    do_mouse_event(axes, MouseEventType.RELEASE, x1, y1, MouseButton.LEFT)
    assert start.call_count == start_calls
    assert change.call_count == change_calls
    assert end.call_count == end_calls
    assert_allclose(curve.points, points)


@pytest.mark.parametrize(
    ('dob', 'epc', 'start', 'end', 'points'),
    [
        (
            DOB.REORDER,
            EC.FIXED_X,
            (0.2, 0.2),
            (2, -2),
            [[0, 0.5, 0.9, 1], [0, 1, -2, 0]],
        ),
        (
            DOB.REORDER,
            EC.NONE,
            (0.2, 0.2),
            (2, -2),
            [[0, 0.5, 1, 2], [0, 1, 0, -2]],
        ),
    ],
)
def test_widget_drag_over(
    axes: Axes,
    dob: DOB,
    epc: EC,
    start: tuple[float, float],
    end: tuple[float, float],
    points: list[list[float]],
) -> None:
    curve = Curve([[0, 0.5, 1], [0, 1, 0]], epc, rel_tol=0, abs_tol=0.1)
    _widget = CurveEditor(axes, curve, drag_over=dob)
    do_mouse_event(axes, MouseEventType.PRESS, *start, MouseButton.LEFT)
    do_mouse_event(axes, MouseEventType.MOVE, *end, MouseButton.LEFT)
    do_mouse_event(axes, MouseEventType.RELEASE, *end, MouseButton.LEFT)
    assert_allclose(curve.points, points)


@pytest.mark.parametrize(
    ('x', 'y', 'points', 'start_calls', 'change_calls', 'end_calls'),
    [
        (0, 0, [[0, 0.5, 1], [0, 1, 0]], 1, 0, 1),
        (0.5, 0, [[0, 0.5, 1], [0, 1, 0]], 0, 0, 0),
        (0.5, 1, [[0, 1], [0, 0]], 1, 1, 1),
    ],
)
def test_widget_right_click(
    axes: Axes,
    x: float,
    y: float,
    points: list[list[float]],
    start_calls: int,
    change_calls: int,
    end_calls: int,
) -> None:
    start = Mock()
    change = Mock()
    end = Mock()
    curve = Curve([[0, 0.5, 1], [0, 1, 0]], EC.FIXED_XY)
    widget = CurveEditor(axes, curve)
    widget.on_change_start(start)
    widget.on_change(change)
    widget.on_change_end(end)

    do_mouse_event(axes, MouseEventType.PRESS, x, y, MouseButton.RIGHT)
    do_mouse_event(axes, MouseEventType.RELEASE, x, y, MouseButton.RIGHT)
    assert start.call_count == start_calls
    assert change.call_count == change_calls
    assert end.call_count == end_calls
    assert_allclose(curve.points, points)


def test_widget_reset(axes: Axes) -> None:
    start = Mock()
    change = Mock()
    end = Mock()
    ps = [[0, 1], [0.5, 0.5]]
    curve = Curve(ps)
    widget = CurveEditor(axes, curve)
    widget.on_change_start(start)
    widget.on_change(change)
    widget.on_change_end(end)
    curve.points[1] *= 2
    widget.reset()
    start.assert_called_once()
    change.assert_called_once()
    end.assert_called_once()
    assert_allclose(curve.points, ps)


@pytest.mark.parametrize(
    ('ev', 'x', 'y', 'button'),
    [
        (MouseEventType.PRESS, None, 0, MouseButton.LEFT),
        (MouseEventType.PRESS, 0.5, None, MouseButton.LEFT),
        (MouseEventType.MOVE, None, 0, MouseButton.LEFT),
        (MouseEventType.MOVE, 0, None, MouseButton.LEFT),
        (MouseEventType.PRESS, None, 1, MouseButton.RIGHT),
        (MouseEventType.PRESS, 0.5, None, MouseButton.RIGHT),
    ],
)
def test_widget_ignore_event(
    axes: Axes, ev: MouseEventType, x: float, y: float, button: MouseButton
) -> None:
    start = Mock()
    change = Mock()
    end = Mock()
    ps = [[0, 0.5, 1], [0, 1, 0]]
    curve = Curve(ps)
    widget = CurveEditor(axes, curve)
    widget.on_change_start(start)
    widget.on_change(change)
    widget.on_change_end(end)

    if ev == MouseEventType.MOVE:
        do_mouse_event(axes, MouseEventType.PRESS, 0.5, 1, button)
    do_mouse_event(axes, ev, x, y, button)
    if ev == MouseEventType.MOVE:
        start.assert_called_once()
    else:
        start.assert_not_called()
    change.assert_not_called()
    end.assert_not_called()
    assert_allclose(curve.points, ps)


@pytest.mark.parametrize('point_spacing', [5, 10])
def test_widget_get_default_sample_count(
    axes: Axes, point_spacing: int
) -> None:
    class TestInterpolator:
        def __init__(self, *_: Any):
            pass

        def __call__(self, xs: npt.ArrayLike) -> np.ndarray:
            return np.array(xs)

    curve = Curve([[0, 1], [0, 1]], interpolator=TestInterpolator)
    widget = CurveEditor(axes, curve)
    widget.sample = widget.get_default_sample_count(point_spacing)
    xs, ys = widget._get_curve_data()
    xs = axes.transData.transform(np.array([xs, ys]).T).T[0]
    max_diff = np.max(np.diff(xs)).item()
    assert isclose(max_diff, point_spacing, abs_tol=1, rel_tol=0)


@pytest.mark.parametrize(
    ('cursors', 'res'),
    [
        (None, list(CurveEditor.default_cursors)),
        (
            [Cursors.SELECT_REGION],
            [Cursors.SELECT_REGION, *CurveEditor.default_cursors[1:]],
        ),
        (repeat(Cursors.POINTER), [Cursors.POINTER] * len(WS)),
    ],
)
def test_widget_cursors_set(
    axes: Axes,
    cursors: Iterable[Cursors] | None,
    res: list[Cursors],
) -> None:
    curve = Curve([[0, 1], [0, 1]])
    widget = CurveEditor(axes, curve, cursors=cursors)
    assert widget.cursors == res
