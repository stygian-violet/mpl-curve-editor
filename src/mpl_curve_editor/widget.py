import warnings
from collections.abc import Callable, Iterable
from enum import IntEnum
from itertools import islice, zip_longest
from typing import Any, cast

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backend_bases import (
    DrawEvent,
    Event,
    LocationEvent,
    MouseButton,
    MouseEvent,
)
from matplotlib.backend_managers import ToolEvent
from matplotlib.backend_tools import Cursors, ToolBase
from matplotlib.cbook import CallbackRegistry, normalize_kwargs
from matplotlib.lines import Line2D
from matplotlib.widgets import AxesWidget

from .curve import Curve
from .interp import LinearInterpolator
from .util import trspace


class DragOverBehavior(IntEnum):
    """What happens when a control point of a curve is
    dragged over another control point of the same curve.
    """

    STOP = 0
    """The dragged point stops before reaching the other point.

    The minimum difference between x coordinates depends on
    the tolerance of the curve.
    """

    REORDER = 1
    """The dragged point moves past the other point,
    switching indices with it.
    """

    # MERGE = 2
    # """The dragged point is merged with the other point.

    # If the dragged point is moved backwards over the same point,
    # it becomes separated again.
    # """


class WidgetState(IntEnum):
    """Curve editor widget state."""

    IDLE = 0
    """Default state."""

    HOVER = 1
    """The cursor is hovering over a control point."""

    DRAG = 2
    """A control point is being dragged."""


class ResetTool(ToolBase):
    """Reset the curve controlled by the :class:`CurveEditor` to its initial state.

    Parameters
    ----------
    widget : CurveEditor
        Widget to reset.
    """

    # default_keymap = 'R'
    description = 'Reset curve'
    image = 'icons/reset_curve'

    def __init__(self, *args: Any, widget: 'CurveEditor', **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.widget = widget

    def trigger(
        self,
        sender: Any,  # noqa: ARG002
        event: ToolEvent,  # noqa: ARG002
        data: Any = None,  # noqa: ARG002
    ) -> None:
        self.widget.reset()


class CurveEditor(AxesWidget):
    """An editable curve widget.

    New points can be added by clicking the left mouse button.
    Existing points can be moved by clicking and dragging with the left mouse
    button, or removed by clicking the right mouse button.

    Call :meth:`on` to connect to the curve change events.

    Parameters
    ----------
    ax : ~matplotlib.axes.Axes
        The axes to put the widget in.
    curve : ~mpl_curve_editor.curve.Curve
        Curve to edit.
    cursors : ~collections.abc.Iterable of ~matplotlib.backend_tools.Cursors, optional
        List of cursors to use for each :class:`WidgetState`.
    drag_over : DragOverBehavior, default DragOverBehavior.STOP
        The behavior of a control point of the curve when it is dragged over
        another control point.
    sample : int or None, optional
        Number of additional points to evaluate the curve at.
        If :obj:`None`, :meth:`get_default_sample_count` is used.
    usetoolbar : bool, default True
        Add a reset button to the toolbar if it exists
        and can be extended with a :class:`~matplotlib.backend_managers.ToolManager`.
    useblit : bool, default True
        Use blitting for faster drawing if supported by the backend.
    **kwargs : ~matplotlib.lines.Line2D properties, optional
        Additional keyword arguments for curve appearance.

    Attributes
    ----------
    sample
    cursors
    curve : ~mpl_curve_editor.curve.Curve
        Curve to edit.
    drag_over : DragOverBehavior
        The behavior of a control point of the curve when it is dragged over
        another control point.
    mpl_curve : ~matplotlib.lines.Line2D
        Matplotlib object for displaying the curve.
    mpl_points : ~matplotlib.lines.Line2D
        Matplotlib object for displaying the points.
    """

    default_cursors: tuple[Cursors, ...] = (
        Cursors.POINTER,
        Cursors.HAND,
        Cursors.MOVE,
    )
    """Default cursors for each :class:`WidgetState`"""

    def __init__(
        self,
        ax: Axes,
        curve: Curve,
        *,
        cursors: Iterable[Cursors] | None = None,
        drag_over: DragOverBehavior = DragOverBehavior.STOP,
        sample: int | None = None,
        usetoolbar: bool = True,
        useblit: bool = True,
        **kwargs: Any,
    ):
        super().__init__(ax)
        self.curve = curve
        self.curve.xtransform = self.ax.xaxis.get_transform()
        self.curve.ytransform = self.ax.yaxis.get_transform()
        self.drag_over = drag_over
        if sample is None:
            sample = self.get_default_sample_count()
        self._sample = sample
        self._sample_xs: np.ndarray | None = None
        self._useblit = (
            useblit and self.canvas is not None and self.canvas.supports_blit
        )
        self._background = None
        self._point: int | None = None
        self._state = WidgetState.IDLE
        self._cursors: list[Cursors] = []
        self.cursors = cursors
        self._observers = CallbackRegistry(
            signals=['change', 'change_start', 'change_end']
        )
        kwargs = normalize_kwargs(kwargs, Line2D)
        marker = kwargs.get('marker', 'o')
        pickradius = kwargs.get('pickradius', 5)
        kwargs['marker'] = None
        kwargs['pickradius'] = 0
        kwargs['transform'] = self.ax.transData
        kwargs['animated'] = self._useblit
        self.mpl_curve = self.ax.plot(*self._get_curve_data(), **kwargs)[0]
        kwargs['color'] = self.mpl_curve.get_color()
        kwargs['marker'] = marker
        kwargs['pickradius'] = pickradius
        kwargs['linestyle'] = ''
        self.mpl_points = Line2D(
            self.curve.points[0], self.curve.points[1], **kwargs
        )
        self.ax.add_artist(self.mpl_points)
        if usetoolbar:
            self._add_toolbar_buttons()
        if self._useblit:
            self.connect_event('draw_event', self._update_background)  # type:ignore[arg-type]
        self.connect_event('button_press_event', self._press)  # type:ignore[arg-type]
        self.connect_event('button_release_event', self._release)  # type:ignore[arg-type]
        self.connect_event('motion_notify_event', self._move)  # type:ignore[arg-type]
        self.connect_event('axes_enter_event', self._axes_enter)  # type:ignore[arg-type]
        self.connect_event('axes_leave_event', self._axes_leave)  # type:ignore[arg-type]

    @property
    def sample(self) -> int:
        """Number of additional points to evaluate the curve at.

        If set to :obj:`None`, :meth:`get_default_sample_count` is used.
        """
        return self._sample

    @sample.setter
    def sample(self, s: int | None) -> None:
        self._sample = s if s is not None else self.get_default_sample_count()
        self._sample_xs = None
        self.redraw()

    @property
    def cursors(self) -> list[Cursors]:
        """List of cursors to use for each :class:`WidgetState`.

        If set to :obj:`None` or an iterable that is too short,
        the missing values are taken from :obj:`default_cursors`.
        """
        return self._cursors

    @cursors.setter
    def cursors(self, cursors: Iterable[Cursors] | None) -> None:
        src = () if cursors is None else cursors
        self._cursors = [
            cursor if cursor is not None else default
            for cursor, default in islice(
                zip_longest(src, self.default_cursors), len(WidgetState)
            )
        ]

    def get_default_sample_count(self, point_spacing: int = 10) -> int:
        """Return the default number of additional points to evaluate the curve at.

        Parameters
        ----------
        point_spacing : int, default 10
            Difference between x coordinates of adjacent points in pixels.

        Returns
        -------
        int
        """
        if isinstance(self.curve.interpolator_instance, LinearInterpolator):
            return 0
        fig = self.ax.get_figure()
        if fig is None:
            width = 0
        else:
            bbox = self.ax.get_window_extent().transformed(
                fig.dpi_scale_trans.inverted()
            )
            width = int(bbox.width * fig.dpi)
        return width // point_spacing

    def _get_curve_data(self) -> tuple[np.ndarray, np.ndarray]:
        if self.sample == 0:
            xs = self.curve.points[0]
            ys = self.curve.points[1]
        else:
            x0, x1 = self.curve.points[0, 0], self.curve.points[0, -1]
            if (
                self._sample_xs is None
                or not self.curve.is_close(self._sample_xs[0], x0)
                or not self.curve.is_close(self._sample_xs[-1], x1)
            ):
                self._sample_xs = trspace(
                    self.curve.xtransform,
                    x0,
                    x1,
                    self.sample + 2,
                    dtype=self.curve.dtype,
                )
            xs = np.concatenate((self._sample_xs, self.curve.points[0, 1:-1]))
            xs.sort(kind='mergesort')
            ys = self.curve(xs)
        return xs, ys

    def _add_toolbar_buttons(self) -> bool:
        if self.canvas is None or self.canvas.manager is None:
            return False
        tb = self.canvas.manager.toolbar
        tm = self.canvas.manager.toolmanager
        if tb is None:
            return False
        if tm is not None and hasattr(tb, 'add_tool'):
            reset = tm.add_tool('Reset', ResetTool, widget=self)
            tb.add_tool(reset, 'default')
            return True
        # https://github.com/matplotlib/ipympl/issues/270
        if hasattr(tb, 'toolitems'):
            tb.reset_curve = self.reset  # type:ignore[attr-defined,union-attr]
            tb.toolitems = (  # type:ignore[missing-attribute]
                *tb.toolitems,
                ('Reset', 'Reset curve', 'minus', 'reset_curve'),
            )
            return True
        return False

    def _process(self, *events: str) -> None:
        if not self.eventson:
            return
        for ev in events:
            self._observers.process(ev, self.curve)

    def _update_background(self, _event: DrawEvent) -> None:
        if self.canvas is None or self.canvas.is_saving():
            return
        self._background = self.canvas.copy_from_bbox(self.ax.bbox)  # type: ignore[attr-defined]
        self.ax.draw_artist(self.mpl_curve)
        self.ax.draw_artist(self.mpl_points)

    def _set_cursor(self, cursor: Cursors) -> None:
        fig = self.ax.get_figure()
        if fig is not None:
            fig.canvas.set_cursor(cursor)

    def _set_state(
        self, value: WidgetState | MouseEvent, *, cursor: bool = True
    ) -> None:
        if isinstance(value, MouseEvent):
            contains, _details = self.mpl_points.contains(value)
            value = WidgetState.HOVER if contains else WidgetState.IDLE
        if self._state != value:
            self._state = value
            if cursor:
                self._set_cursor(self.cursors[self._state])

    def _press(self, event: MouseEvent) -> None:
        if self.ignore(event) or self._point is not None:
            return
        if event.button == MouseButton.LEFT:
            remove = False
        elif event.button == MouseButton.RIGHT:
            remove = True
        else:
            return
        contains, details = self.mpl_points.contains(event)
        contains = contains and len(details['ind']) > 0
        if contains:
            self._process('change_start')
            i = details['ind'][0]
            if remove:
                try:
                    del self.curve[i]
                except IndexError:
                    self._process('change_end')
                else:
                    self._set_state(
                        WidgetState.HOVER
                        if len(details['ind']) > 1
                        else WidgetState.IDLE
                    )
                    self._process('change', 'change_end')
                    self.redraw()
            else:
                self._point = i
                self._set_state(WidgetState.DRAG)
        elif not remove:
            self._process('change_start')
            self._point = self.curve.add(
                cast('float', event.xdata), cast('float', event.ydata)
            )
            self._set_state(WidgetState.DRAG)
            self._process('change')
            self.redraw()

    def _release(self, event: MouseEvent) -> None:
        if self._point is not None and event.button == MouseButton.LEFT:
            self._point = None
            self._set_state(event, cursor=not self.ignore(event))
            self._process('change_end')

    def _move(self, event: MouseEvent) -> None:
        if self.ignore(event):
            return
        if self._point is None:
            self._set_state(event)
            return
        self._point = self.curve.set(
            self._point,
            cast('float', event.xdata),
            cast('float', event.ydata),
            reorder=self.drag_over == DragOverBehavior.REORDER,
        )
        self._process('change')
        self.redraw()

    def _axes_enter(self, event: LocationEvent) -> None:
        if self.ignore(event):
            return
        self._set_cursor(self.cursors[self._state])

    def _axes_leave(self, event: LocationEvent) -> None:
        if self.ignore(event):
            return
        self._set_cursor(Cursors.POINTER)

    def ignore(self, event: Event) -> bool:
        return (
            super().ignore(event)
            or not self.ax.get_visible()
            or self.canvas is None
            or not self.canvas.widgetlock.available(self)
            or (hasattr(event, 'inaxes') and event.inaxes != self.ax)
            or (hasattr(event, 'xdata') and event.xdata is None)
            or (hasattr(event, 'ydata') and event.ydata is None)
        )

    def redraw(self) -> None:
        """Redraw the curve."""
        if not self.drawon or self.canvas is None:
            return
        self.mpl_curve.set_data(*self._get_curve_data())
        self.mpl_points.set_data(self.curve.points[0], self.curve.points[1])
        if self._useblit:
            if self._background is not None:
                try:
                    self.canvas.restore_region(self._background)  # type: ignore[missing-attribute]
                except AttributeError as ex:
                    warnings.warn(repr(ex), stacklevel=1)
            self.ax.draw_artist(self.mpl_curve)
            self.ax.draw_artist(self.mpl_points)
            self.canvas.blit(self.ax.bbox)
        else:
            self.canvas.draw_idle()

    def reset(self) -> None:
        """Reset the curve to its initial state."""
        self._process('change_start')
        self.curve.reset()
        self._process('change', 'change_end')
        self.redraw()

    def on(self, event: str, func: Callable[[Curve], Any]) -> int:
        """Connect a callback function to an event.

        Parameters
        ----------
        event : {'change_start', 'change', 'change_end'}
            The event to connect to.

            The ``change_start`` event is triggered when the user starts editing
            the curve by adding, removing or clicking a point.
            This event is triggered before the curve is modified.

            The ``change`` event is triggered when the user edits the curve
            by adding, removing or dragging a point.
            This event is triggered after the curve is modified
            and before the ``change_end`` event.

            The ``change_end`` event is triggered when the user finishes editing
            the curve by removing or releasing a point.
            This event is triggered after the ``change`` event(s).
        func : ~typing.Callable
            The callback function.
            It must accept a :class:`~mpl_curve_editor.curve.Curve` as its argument.

        Returns
        -------
        int
            Connection id.

        See also
        --------
        on_change
        on_change_start
        on_change_end
        """
        # https://github.com/matplotlib/matplotlib/commit/f7ae56e7ec7caff1634cb090c3da7248a00fee56
        return self._observers.connect(event, lambda curve: func(curve))  # noqa: PLW0108

    def on_change(self, func: Callable[[Curve], Any]) -> int:
        """Connect a callback function to the ``change`` event.

        Same as :meth:`on('change', func) <on>`.
        """
        return self.on('change', func)

    def on_change_start(self, func: Callable[[Curve], Any]) -> int:
        """Connect a callback function to the ``change_start`` event.

        Same as :meth:`on('change_start', func) <on>`.
        """
        return self.on('change_start', func)

    def on_change_end(self, func: Callable[[Curve], Any]) -> int:
        """Connect a callback function to the ``change_end`` event.

        Same as :meth:`on('change_end', func) <on>`.
        """
        return self.on('change_end', func)

    def disconnect(self, cid: int) -> None:
        """Disconnect a callback function.

        Parameters
        ----------
        cid : int
            Connection id.
        """
        self._observers.disconnect(cid)
