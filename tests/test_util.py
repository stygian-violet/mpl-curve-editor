import sys
from math import isclose, log10

import numpy as np
import pytest
from matplotlib.scale import LogTransform
from matplotlib.transforms import IdentityTransform
from numpy.testing import assert_allclose

from mpl_curve_editor.util import Transform, clip_close, trspace


@pytest.mark.parametrize(
    ('xmin', 'xmax', 'x', 'kwargs', 'res'),
    [
        (None, None, 1.0, {}, 1.0),
        (None, 1.0, 0.0, {}, 0.0),
        (0.0, None, 1.0, {}, 1.0),
        (0.0, 1.0, 0.5, {}, 0.5),
        (None, 1.0, 2.0, {'abs_tol': 0.0, 'rel_tol': 0.1}, 0.9),
        (0.0, None, -1.0, {'abs_tol': 0.01, 'rel_tol': 0.0}, 0.01),
        (0.0, None, -1.0, {'abs_tol': 0.0, 'rel_tol': 0.1}, sys.float_info.min),
        (0.0, 1.0, 2.0, {'abs_tol': 0.01, 'rel_tol': 0.1}, 0.89),
        (0.0, 1.0, -1.0, {'abs_tol': 0.01, 'rel_tol': 0.1}, 0.11),
        (0.0, 1.0, 0.995, {'abs_tol': 0.01, 'rel_tol': 0.0}, 0.99),
        (0.0, 1.0, 0.995, {'abs_tol': 0.001, 'rel_tol': 0.0}, 0.995),
        (0.1, 0.2, 0.11, {'abs_tol': 0.1, 'rel_tol': 0.0}, 0.15),
    ],
)
def test_clip_close(
    xmin: float | None,
    xmax: float | None,
    x: float,
    kwargs: dict[str, float],
    res: float,
) -> None:
    assert isclose(clip_close(xmin, xmax, x, **kwargs), res)


@pytest.mark.parametrize('transform', [None, IdentityTransform()])
def test_trspace_linear(transform: Transform) -> None:
    start, end, count = 0, 1, 10
    res = trspace(transform, start, end, count)
    ref = np.linspace(start, end, count)
    assert_allclose(res, ref)


def test_trspace_log() -> None:
    start, end, count = 1, 1000, 10
    res = trspace(LogTransform(10), start, end, count)
    ref = np.logspace(log10(start), log10(end), count)
    assert_allclose(res, ref)
