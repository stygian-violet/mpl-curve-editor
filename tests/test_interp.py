import numpy as np
import numpy.typing as npt
from numpy.testing import assert_allclose

from mpl_curve_editor.interp import (
    LinearInterpolator,
    const_extrapolation,
    get_default_interpolator,
)


def test_linear_interpolator() -> None:
    xs = np.linspace(0, 10, 3)
    ys = 1 - 0.5 * xs
    interp = LinearInterpolator(xs, ys)
    xs2 = np.linspace(2, 8, 8)
    ys2 = interp(xs2)
    assert_allclose(ys2, 1 - 0.5 * xs2)


def test_const_extrapolation() -> None:
    @const_extrapolation
    class TestInterpolator:
        def __init__(self, xs: npt.ArrayLike, ys: npt.ArrayLike):
            self.xs = np.asarray(xs, dtype=np.float64)
            self.ys = np.asarray(ys, dtype=np.float64)

        def __call__(self, xs: npt.ArrayLike) -> np.ndarray:
            return np.multiply(xs, 2)

    xs = [2, 3, 4]
    xs2 = [1, 3, 5]
    ys = [4, 6, 8]
    interp = TestInterpolator(xs, ys)
    ys2 = interp(xs2)
    assert_allclose(interp.xs, xs)
    assert_allclose(interp.ys, ys)
    assert_allclose(ys2, ys)


def test_get_default_interpolator() -> None:
    cls = get_default_interpolator()
    xs = list(range(4))
    ys = xs
    interp = cls(xs, ys)
    assert_allclose(interp(xs), ys)
