import math
import sys
from typing import Protocol

import numpy as np
import numpy.typing as npt

DEFAULT_ABSOLUTE_TOLERANCE: float = 0.0
"""Default absolute tolerance for coordinate comparison."""

DEFAULT_RELATIVE_TOLERANCE: float = 1e-5
"""Default relative tolerance for coordinate comparison."""


class Transform(Protocol):
    """An invertible coordinate transformation.

    See Also
    --------
    matplotlib.transforms.Transform
    """

    def transform(self, values: npt.ArrayLike, /) -> np.ndarray:
        """Transform coordinates.

        Parameters
        ----------
        values : array-like
            Coordinates to transform.

        Returns
        -------
        ndarray, same shape as `values`
            Transformed coordinates.
        """

    def inverted(self) -> 'Transform':
        """Return the inverse transformation.

        Returns
        -------
        Transform
            Inverse transformation.
        """


def trspace(
    trans: Transform | None,
    start: float,
    end: float,
    count: int,
    *,
    dtype: npt.DTypeLike | None = None,
) -> np.ndarray:
    """Return numbers spaced evenly on a transformed scale.

    Parameters
    ----------
    trans : Transform or None
        Coordinate transformation.
    start, end : float
        The starting and ending values of the sequence.
    count : int
        Number of values to generate.
    dtype : dtype-like, optional
        The type of the output array.

    Returns
    -------
    ndarray, shape (`count`,)
    """
    if trans is not None:
        start, end = trans.transform((start, end))
    res = np.linspace(start, end, count, dtype=dtype)
    if trans is not None:
        res = trans.inverted().transform(res)
    if dtype is not None:
        res = res.astype(dtype, copy=False)
    return res


def clip_close(
    xmin: float | None,
    xmax: float | None,
    x: float,
    *,
    rel_tol: float = DEFAULT_RELATIVE_TOLERANCE,
    abs_tol: float = DEFAULT_ABSOLUTE_TOLERANCE,
) -> float:
    """Clip (limit) a value to an open interval.

    If the value is clipped, it becomes the closest value to an endpoint
    outside the specified tolerance.

    Parameters
    ----------
    xmin, xmax : float or None
        Minimum and maximum values.
    x : float
        Value to clip.
    rel_tol : float
        Relative tolerance.
    abs_tol : float
        Absolute tolerance.

    Returns
    -------
    float
        Clipped value.
    """
    if xmin is None and xmax is None:
        return x
    rel_v = max(abs(v) for v in (xmin, xmax) if v is not None)
    offset = max(sys.float_info.min, abs_tol + rel_tol * rel_v)
    if xmin is not None:
        if xmax is not None and xmax - xmin < 2 * offset:
            return 0.5 * (xmin + xmax)
        x = max(math.nextafter(xmin + offset, xmin + 2 * offset), x)
    if xmax is not None:
        x = min(math.nextafter(xmax - offset, xmax - 2 * offset), x)
    return x
