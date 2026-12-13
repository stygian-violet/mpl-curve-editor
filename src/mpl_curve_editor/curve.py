import math
from collections.abc import Iterator, Sequence
from enum import IntEnum

import numpy as np
import numpy.typing as npt

from .interp import Interpolator, get_default_interpolator
from .util import (
    DEFAULT_ABSOLUTE_TOLERANCE,
    DEFAULT_RELATIVE_TOLERANCE,
    Transform,
    clip_close,
)


class EndPointConstraint(IntEnum):
    """Curve endpoint constraint."""

    NONE = 0
    """Endpoints are not constrained."""
    FIXED_X = 1
    """Endpoints have fixed x coordinates."""
    FIXED_XY = 2
    """Endpoints have fixed x and y coordinates."""


class Curve:
    """An editable curve.

    Parameters
    ----------
    points : array-like, shape (2, n), n >= 2
        Control point coordinates.
        The x coordinates must be monotonically increasing.
    endpoint_constraint : EndPointConstraint, default EndPointConstraint.FIXED_X
        Endpoint constraint.
    interpolator : type, implements ~mpl_curve_editor.interp.Interpolator, optional
        Interpolator type.
        If :obj:`None`, :func:`~mpl_curve_editor.interp.get_default_interpolator` is used.
    xtransform : ~mpl_curve_editor.util.Transform or None, optional
        X coordinate transformation.
    ytransform : ~mpl_curve_editor.util.Transform or None, optional
        Y coordinate transformation.
    rel_tol : float, default :obj:`~mpl_curve_editor.util.DEFAULT_RELATIVE_TOLERANCE`
        Relative tolerance for coordinate comparison.
    abs_tol : float, default :obj:`~mpl_curve_editor.util.DEFAULT_ABSOLUTE_TOLERANCE`
        Absolute tolerance for coordinate comparison.
    dtype : dtype-like, default ~numpy.float64
        Point coordinate type.

    Attributes
    ----------
    points
    xtransform
    ytransform
    interpolator
    interpolator_instance
    dtype
    initial_points : ndarray, shape (2, k), k >= 2
        Initial control point coordinates.
    endpoint_constraint : EndPointConstraint
        Endpoint constraint.
    rel_tol : float
        Relative tolerance for coordinate comparison.
    abs_tol : float
        Absolute tolerance for coordinate comparison.

    Raises
    ------
    ValueError
        If the `points` array has invalid shape
        or its x coordiantes are not monotonically increasing.
    """

    def __init__(
        self,
        points: npt.ArrayLike,
        endpoint_constraint: EndPointConstraint = EndPointConstraint.FIXED_X,
        *,
        interpolator: type[Interpolator] | None = None,
        xtransform: Transform | None = None,
        ytransform: Transform | None = None,
        rel_tol: float = DEFAULT_RELATIVE_TOLERANCE,
        abs_tol: float = DEFAULT_ABSOLUTE_TOLERANCE,
        dtype: npt.DTypeLike = np.float64,
    ):
        if interpolator is None:
            interpolator = get_default_interpolator()
        self._interpolator_instance: Interpolator | None = None
        self._interpolator = interpolator
        self._xtransform = xtransform
        self._ytransform = ytransform
        self._dtype = np.dtype(dtype)
        self.points = points
        self.initial_points = np.copy(self.points)
        self.endpoint_constraint = endpoint_constraint
        self.rel_tol = rel_tol
        self.abs_tol = abs_tol

    @property
    def points(self) -> np.ndarray:
        """Control point coordinates.

        A 2 by ``n`` :class:`~numpy.ndarray`.
        ``points[0]`` contains x coordinates, ``points[1]`` contains y coordinates.
        The x coordinates are monotonically increasing.
        The curve always contains at least 2 points.

        Raises
        ------
        ValueError
            If assigned an array with invalid shape
            or non-increasing x coordinates.
        """
        return self._points

    @points.setter
    def points(self, data: npt.ArrayLike) -> None:
        if isinstance(data, np.ndarray) and data.dtype == self.dtype:
            pts = data
        else:
            pts = np.array(data, dtype=self.dtype)
        if len(pts.shape) != 2 or pts.shape[0] != 2 or pts.shape[1] < 2:
            msg = f'invalid point array shape: {pts.shape}: must be (2, n), n >= 2'
            raise ValueError(msg)
        if np.any(np.diff(pts[0]) <= 0):
            msg = 'x coordiantes must be monotonically increasing'
            raise ValueError(msg)
        self._points = pts
        self._interpolator_instance = None

    @property
    def dtype(self) -> np.dtype:
        """Point coordinate type.

        Read-only.
        """
        return self._dtype

    @property
    def xtransform(self) -> Transform | None:
        """X coordinate transformation."""
        return self._xtransform

    @xtransform.setter
    def xtransform(self, trans: Transform | None) -> None:
        self._xtransform = trans
        self._interpolator_instance = None

    @property
    def ytransform(self) -> Transform | None:
        """Y coordinate transformation."""
        return self._ytransform

    @ytransform.setter
    def ytransform(self, trans: Transform | None) -> None:
        self._ytransform = trans
        self._interpolator_instance = None

    @property
    def interpolator(self) -> type[Interpolator]:
        """Interpolator class."""
        return self._interpolator

    @interpolator.setter
    def interpolator(self, interp: type[Interpolator]) -> None:
        self._interpolator = interp
        self._interpolator_instance = None

    @property
    def interpolator_instance(self) -> Interpolator:
        """Interpolator instance."""
        if self._interpolator_instance is None:
            xs = self.points[0]
            ys = self.points[1]
            if self.xtransform is not None:
                xs = self.xtransform.transform(xs)
            if self.ytransform is not None:
                ys = self.ytransform.transform(ys)
            self._interpolator_instance = self.interpolator(xs, ys)
        return self._interpolator_instance

    def is_close(self, x0: float, x1: float) -> bool:
        """Compare coordinates using the curve's tolerance.

        Parameters
        ----------
        x0, x1 : float
            Coordinates to compare.

        Returns
        -------
        bool
            :obj:`True` if the coordinates are equal within the curve's tolerance.

        See also
        --------
        math.isclose
        """
        return math.isclose(x0, x1, rel_tol=self.rel_tol, abs_tol=self.abs_tol)

    def constrain(
        self,
        i: int | None,
        x: float,
        y: float,
        *,
        reorder: bool = False,
    ) -> tuple[float, float]:
        """Apply the curve's constraints to a control point.

        Parameters
        ----------
        i : int or None
            Point index or :obj:`None` if the point is not a part of the curve.
        x, y : float
            Point coordinates.
        reorder : bool, default False
            :obj:`True` if point index can change.

        Returns
        -------
        x, y : float
            Constrained point coordinates.
        """
        imin, imax = -1, len(self)
        if i is not None:
            if not reorder:
                imin, imax = i - 1, i + 1
            else:
                inext = self.index(None, x, y)
                imin, imax = inext - 1, inext
                if imin == i:
                    imin -= 1
                elif imax == i:
                    imax += 1
        elif self.endpoint_constraint != EndPointConstraint.NONE:
            imin, imax = 0, len(self) - 1
        x = clip_close(
            self.points[0, imin].item() if imin >= 0 else None,
            self.points[0, imax].item() if imax < len(self) else None,
            x,
            abs_tol=self.abs_tol,
            rel_tol=self.rel_tol,
        )
        if i != 0 and i != len(self) - 1:
            pass
        elif self.endpoint_constraint == EndPointConstraint.FIXED_X:
            x = self.points[0, i].item()
        elif self.endpoint_constraint == EndPointConstraint.FIXED_XY:
            x, y = self.points[0, i].item(), self.points[1, i].item()
        return x, y

    def index(self, i: int | None, x: float, _y: float) -> int:
        """Return the insertion or replacement index of a control point.

        Parameters
        ----------
        i : int or None
            Current point index or :obj:`None`
            if the point is not a part of the curve.
        x, _y : float
            Point coordinates.

        Returns
        -------
        int
            Point index.
        """
        j = np.argmax(self.points[0] > x).item()
        if j == 0 and self.points[0, 0] <= x:
            j = len(self)
        if self.endpoint_constraint != EndPointConstraint.NONE:
            j = max(1, min(len(self) - 1, j))
        if i is not None and j > i:
            j -= 1
        return j

    def reset(self) -> None:
        """Reset the curve to its initial state."""
        self.points = np.copy(self.initial_points)

    def add(self, x: float, y: float) -> int:
        """Add a control point to the curve.

        If the x coordinate is close to an existing unconstrained control point,
        update the existing point's y coordinate instead.

        Parameters
        ----------
        x, y : float
            Point coordinates.

        Returns
        -------
        int
            Point index.
        """
        x, y = self.constrain(None, x, y)
        i = self.index(None, x, y)
        self._interpolator_instance = None
        if i < len(self) and self.is_close(x, self.points[0, i]):
            self.points[1, i] = y
            return i
        if i > 0 and self.is_close(x, self.points[0, i - 1]):
            self.points[1, i - 1] = y
            return i - 1
        self.points = np.insert(self.points, i, (x, y), axis=1)
        return i

    def remove(self, i: int) -> None:
        """Remove a control point from the curve.

        Parameters
        ----------
        i : int
            Point index.

        Raises
        ------
        IndexError
            If the index is out of range,
            the curve contains only 2 control points,
            or the index is of a constrained endpoint.
        """
        if (
            self.endpoint_constraint != EndPointConstraint.NONE
            or len(self) == 2
        ) and i in {-1, 0, len(self) - 1}:
            msg = f"can't delete endpoint {i}"
            raise IndexError(msg)
        self.points = np.delete(self.points, i, axis=1)

    def set(self, i: int, x: float, y: float, *, reorder: bool = False) -> int:
        """Set the coordinates of a control point.

        Parameters
        ----------
        i : int
            The index of the point.
        x, y : float
            The new coordinates of the point.
        reorder : bool, default False
            If :obj:`True`, the index of the point can change after
            its coordinates are set.

            Otherwise, the new x coordinate is limited to an
            open interval between the x coordinates of the
            previous point (or -∞ if the point is first) and the next point
            (or +∞ if the point is last).

        Returns
        -------
        int
            The new index of the point.

        Raises
        ------
        IndexError
            If the index is out of range.
        """
        n = len(self)
        if i >= n or i < -n:
            msg = f'index {i} is out of range {-n} .. {n - 1}'
            raise IndexError(msg)
        if i < 0:
            i += n
        x, y = self.constrain(i, x, y, reorder=reorder)
        j = self.index(i, x, y)
        self._interpolator_instance = None
        if j > i:
            self.points[:, i:j] = self.points[:, i + 1 : j + 1]
        elif j < i:
            self.points[:, j + 1 : i + 1] = self.points[:, j:i]
        self.points[0, j] = x
        self.points[1, j] = y
        return j

    def __len__(self) -> int:
        """Return the number of control points in the curve.

        Returns
        -------
        int
        """
        return self._points.shape[1]

    def __iter__(self) -> Iterator[np.ndarray]:
        """Iterate over the control points of the curve.

        Returns
        -------
        ~collections.abc.Iterator of ndarray, shape (2,)
        """
        return iter(self._points.T)

    def __getitem__(self, i: int) -> np.ndarray:
        """Get control point coordinates by index.

        Parameters
        ----------
        i : int
            Point index.

        Returns
        -------
        ndarray, shape (2,)
            Point coordinates.
        """
        return self._points.T[i]

    def __setitem__(self, i: int, value: Sequence[float]) -> None:
        """Set the coordinates of a control point.

        Same as :meth:`set(i, value[0], value[1]) <set>`.
        """
        self.set(i, value[0], value[1])

    def __delitem__(self, i: int) -> None:
        """Remove a control point from the curve.

        Same as :meth:`remove(i) <remove>`.
        """
        self.remove(i)

    def __call__(self, xs: np.ndarray) -> np.ndarray:
        """Evaluate the curve at points.

        Parameters
        ----------
        xs : ndarray
            The x coordinates of the points.

        Returns
        -------
        ndarray, same shape as `xs`
            The y coordinates of the points.
        """
        if self.xtransform is not None:
            xs = self.xtransform.transform(xs)
        res = self.interpolator_instance(xs)
        if self.ytransform is not None:
            res = self.ytransform.inverted().transform(res)
        return res
