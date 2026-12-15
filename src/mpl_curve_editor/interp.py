from typing import Protocol

import numpy as np
import numpy.typing as npt


class Interpolator(Protocol):
    """A one-dimensional interpolator protocol.

    It is implemented by :class:`LinearInterpolator`
    and the univariate interpolators in :mod:`scipy.interpolate`.

    Parameters
    ----------
    xs : array-like, shape (n,)
        The x coordinates of the data points.
        Must be monotonically increasing.
    ys : array-like, shape (n,)
        The y coordinates of the data points.

    See Also
    --------
    LinearInterpolator
    scipy.interpolate.PchipInterpolator
    scipy.interpolate.Akima1DInterpolator
    scipy.interpolate.CubicSpline
    """

    def __init__(self, xs: npt.ArrayLike, ys: npt.ArrayLike, /): ...

    def __call__(self, xs: npt.ArrayLike, /) -> np.ndarray:
        """Evaluate the interpolant.

        Parameters
        ----------
        xs : array-like
            The x coordinates at which to evaluate the interpolated values.

        Returns
        -------
        ndarray, same shape as `xs`
            Interpolated values.
        """


class LinearInterpolator:
    """A linear interpolator with constant extrapolation.

    Parameters
    ----------
    xs : array-like, shape (n,)
        The x coordinates of the data points.
        Must be monotonically increasing.
    ys : array-like, shape (n,)
        The y coordinates of the data points.

    See Also
    --------
    numpy.interp
    """

    def __init__(self, xs: npt.ArrayLike, ys: npt.ArrayLike):
        self._xs = np.asarray(xs)
        self._ys = np.asarray(ys)

    def __call__(self, xs: npt.ArrayLike) -> np.ndarray:
        """Evaluate the interpolant.

        Parameters
        ----------
        xs : array-like
            The x coordinates at which to evaluate the interpolated values.

        Returns
        -------
        ndarray, same shape as `xs`
            Interpolated values.
        """
        return np.asarray(np.interp(np.asarray(xs), self._xs, self._ys))


def const_extrapolation(cls: type[Interpolator]) -> type[Interpolator]:
    """Make an interpolator class use constant extrapolation.

    Parameters
    ----------
    cls : type, implements Interpolator
        Interpolator class.

    Returns
    -------
    type, implements Interpolator
        Subclass of `cls` with constant extrapolation.
    """

    class ConstExtrapolation(cls):  # type: ignore[valid-type,misc]
        def __init__(self, xs: npt.ArrayLike, ys: npt.ArrayLike):
            xsa, ysa = np.asarray(xs), np.asarray(ys)
            super().__init__(xsa, ysa)  # type: ignore[missing-attribute]
            self._xmin = xsa[0]
            self._xmax = xsa[-1]

        def __call__(self, xs: npt.ArrayLike) -> np.ndarray:
            return super().__call__(np.clip(xs, self._xmin, self._xmax))  # type: ignore[missing-attribute]

    return ConstExtrapolation


def get_default_interpolator() -> type[Interpolator]:
    """Return the default interpolator class.

    If :mod:`scipy` is installed, the default is
    :class:`~scipy.interpolate.PchipInterpolator` with constant extrapolation.
    Otherwise, the default is :class:`LinearInterpolator`.

    Returns
    -------
    type, implements Interpolator
        Interpolator class.
    """
    try:
        from scipy.interpolate import PchipInterpolator

        return const_extrapolation(PchipInterpolator)
    except ImportError:
        return LinearInterpolator
