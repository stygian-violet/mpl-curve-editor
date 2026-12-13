from unittest.mock import Mock

import numpy as np
import numpy.typing as npt
import pytest
from matplotlib.scale import LogTransform
from numpy.testing import assert_allclose

from mpl_curve_editor import Curve
from mpl_curve_editor import EndPointConstraint as C

ABS_TOL: float = 0.01
REL_TOL: float = 0.0


def test_curve_create() -> None:
    epc = C.FIXED_XY
    mock = Mock()
    mockx = Mock()
    mocky = Mock()
    xs = ys = [0, 1]
    curve = Curve(
        [xs, ys],
        epc,
        interpolator=mock,
        xtransform=mockx,
        ytransform=mocky,
        abs_tol=ABS_TOL,
        rel_tol=REL_TOL,
    )
    assert_allclose(curve.points, [xs, ys])
    assert curve.endpoint_constraint == epc
    assert curve.interpolator is mock
    assert curve.xtransform is mockx
    assert curve.ytransform is mocky
    assert curve.abs_tol == ABS_TOL
    assert curve.rel_tol == REL_TOL
    mock.assert_not_called()
    mockx.assert_not_called()
    mocky.assert_not_called()


@pytest.mark.parametrize(
    'points',
    [
        0,
        [0],
        [[0], [0, 0]],
        [[0], [0]],
        [[0, 0], [0, 0], [0, 0]],
        [[[0, 0], [0, 0]]],
    ],
)
def test_curve_create_error_shape(points: npt.ArrayLike) -> None:
    with pytest.raises(ValueError, match=r'.*\bshape\b.*'):
        Curve(points)


@pytest.mark.parametrize(
    'points',
    [
        [[0, 0], [0, 0]],
        [[0, 1, 0.5, 2], [0, 0, 0, 0]],
    ],
)
def test_curve_create_error_increasing(points: npt.ArrayLike) -> None:
    with pytest.raises(ValueError, match=r'.*\bincreasing\b.*'):
        Curve(points)


def test_curve_len() -> None:
    points = [[0, 1, 2], [2, 1, 0]]
    curve = Curve(points)
    assert len(curve) == len(points[0])


def test_curve_getitem() -> None:
    points = [[0, 1, 2], [2, 1, 0]]
    curve = Curve(points)
    assert_allclose(
        [curve[i] for i in range(len(points[0]))],
        list(zip(*points, strict=False)),
    )
    with pytest.raises(IndexError):
        curve[len(points[0])]


def test_curve_iter() -> None:
    points = [[0, 1, 2], [2, 1, 0]]
    curve = Curve(points)
    assert_allclose(list(curve), list(zip(*points, strict=False)))


def test_curve_setitem() -> None:
    curve = Curve([[0, 1], [0, 1]])
    curve.set = Mock()
    i, x, y = 0, 0.5, 1
    curve[i] = (x, y)
    curve.set.assert_called_once_with(i, x, y)


def test_curve_delitem() -> None:
    curve = Curve([[0, 1], [0, 1]])
    curve.remove = Mock()
    del curve[1]
    curve.remove.assert_called_once_with(1)


def test_curve_reset() -> None:
    points = [[0, 0.5, 1], [0, -1, 0]]
    curve = Curve(points)
    curve.points[0, 1] += 1
    with pytest.raises(AssertionError):
        assert_allclose(curve.points, points)
    curve.reset()
    assert_allclose(curve.points, points)


@pytest.mark.parametrize(
    ('x', 'y', 'atol', 'rtol', 'res'),
    [
        (0.0, 0.0, 0.01, 0.0, True),
        (0.0, 1.0, 0.01, 0.0, False),
        (0.0, 0.005, 0.01, 0.0, True),
    ],
)
def test_curve_is_close(
    x: float, y: float, atol: float, rtol: float, res: bool
) -> None:
    c = Curve([[0, 1], [0, 1]], abs_tol=atol, rel_tol=rtol)
    assert c.is_close(x, y) == res


@pytest.mark.parametrize(
    ('epc', 'x', 'y', 'x1', 'y1', 'i'),
    [
        (C.NONE, -1, 1, -1, 1, 0),
        (C.NONE, 2, 1, 2, 1, 3),
        (C.FIXED_X, 0.5, 0.25, 0.5, 0.25, 1),
        (C.FIXED_X, -1, 1, ABS_TOL, 1, 1),
        (C.FIXED_XY, 2, 2, 1.5 - ABS_TOL, 2, 2),
    ],
)
def test_curve_add(
    epc: C, x: float, y: float, x1: float, y1: float, i: int
) -> None:
    points = np.array([[0, 0.75, 1.5], [0, -1, 0.5]])
    curve = Curve(points, epc, rel_tol=REL_TOL, abs_tol=ABS_TOL)
    j = curve.add(x, y)
    ref = np.concatenate((points[:, :i], [[x1], [y1]], points[:, i:]), axis=1)
    assert_allclose(curve.points, ref)
    assert j == i


@pytest.mark.parametrize(
    ('epc', 'x', 'y', 'i'),
    [
        (C.NONE, -0.5 * ABS_TOL, 1, 0),
        (C.NONE, 1.5 + 0.5 * ABS_TOL, 1, 2),
        (C.FIXED_X, 0.75, 0, 1),
        (C.FIXED_X, 0.75 - 0.5 * ABS_TOL, 0, 1),
    ],
)
def test_curve_add_replace(epc: C, x: float, y: float, i: int) -> None:
    points = np.array([[0, 0.75, 1.5], [0, -1, 0.5]])
    curve = Curve(points, epc, rel_tol=REL_TOL, abs_tol=ABS_TOL)
    j = curve.add(x, y)
    points[1, i] = y
    assert_allclose(curve.points, points)
    assert j == i


@pytest.mark.parametrize(
    ('epc', 'i'),
    [
        (epc, i)
        for epc in (C.NONE, C.FIXED_X, C.FIXED_XY)
        for i in range(-3, 4)
        if epc == C.NONE or i not in {-1, 0, 3}
    ],
)
def test_curve_remove(epc: C, i: int) -> None:
    points = np.linspace((0, 1), (1, 0), 4).T
    curve = Curve(points, epc)
    curve.remove(i)
    if i < 0:
        i += points.shape[1]
    ref = np.concatenate((points[:, :i], points[:, i + 1 :]), axis=1)
    assert_allclose(curve.points, ref)


@pytest.mark.parametrize(
    ('epc', 'npoints', 'i'),
    [
        (C.NONE, 4, -5),
        (C.NONE, 4, 4),
        (C.NONE, 2, 0),
        (C.NONE, 2, 1),
        *((epc, 4, i) for epc in [C.FIXED_X, C.FIXED_XY] for i in [-1, 0, 3]),
    ],
)
def test_curve_remove_error(epc: C, npoints: int, i: int) -> None:
    points = np.linspace((0, 1), (1, 0), npoints).T
    curve = Curve(points, epc)
    with pytest.raises(IndexError):
        curve.remove(i)
    assert_allclose(curve.points, points)


@pytest.mark.parametrize(
    ('epc', 'reorder', 'i', 'x', 'y', 'j', 'x1', 'y1'),
    [
        (C.NONE, False, 1, 0.5, 0.5, 1, 0.5, 0.5),
        (C.NONE, False, 1, 1, 0, 1, 0.75 - ABS_TOL, 0),
        (C.NONE, False, 2, 0.1, 1, 2, 0.25 + ABS_TOL, 1),
        (C.NONE, True, 1, 0.75 + 0.5 * ABS_TOL, 0, 2, 0.75 + ABS_TOL, 0),
        (C.NONE, True, 2, 0.25 - 0.5 * ABS_TOL, 1, 1, 0.25 - ABS_TOL, 1),
        (C.NONE, False, 0, -1, -2, 0, -1, -2),
        (C.NONE, False, -1, 2, 3, 3, 2, 3),
        (C.FIXED_X, False, 0, 1, 1, 0, 0, 1),
        (C.FIXED_X, False, 3, 2, -0.5, 3, 1.5, -0.5),
        (C.FIXED_X, True, 1, 2, -0.5, 2, 1.5 - ABS_TOL, -0.5),
        (C.FIXED_X, True, 1, -2, -0.5, 1, ABS_TOL, -0.5),
        (C.FIXED_XY, False, 0, 1, 1, 0, 0, 0),
        (C.FIXED_XY, False, 3, 2, -0.5, 3, 1.5, 0.5),
    ],
)
def test_curve_set(
    epc: C,
    reorder: bool,
    i: int,
    x: float,
    y: float,
    j: int,
    x1: float,
    y1: float,
) -> None:
    points = np.array([[0, 0.25, 0.75, 1.5], [0, -0.5, -1, 0.5]])
    curve = Curve(np.copy(points), epc, abs_tol=ABS_TOL, rel_tol=REL_TOL)
    j_ = curve.set(i, x, y, reorder=reorder)
    ref = np.delete(points, i, axis=1)
    ref = np.insert(ref, j, (x1, y1), axis=1)
    assert_allclose(curve.points, ref)
    assert j_ == j


@pytest.mark.parametrize('i', [4, -5])
def test_curve_set_error(i: int) -> None:
    points = np.linspace((0, 1), (1, 0), 4).T
    curve = Curve(points)
    with pytest.raises(IndexError):
        curve.set(i, 0, 0)


def test_curve_eval() -> None:
    points = [[0, 1], [1, 0]]
    curve = Curve(points)
    xs = np.linspace(0, 1, 8)
    ys = curve(xs)
    assert_allclose(ys, 1 - xs)


def test_curve_eval_xtransform() -> None:
    points = [[1, 100], [1, 0]]
    curve = Curve(points)
    curve.xtransform = LogTransform(10)
    xs = np.logspace(0, 2, 8)
    ys = curve(xs)
    assert_allclose(ys, 1 - 0.5 * np.log10(xs))


def test_curve_eval_ytransform() -> None:
    points = [[0, 2], [1, 100]]
    curve = Curve(points)
    curve.ytransform = LogTransform(10)
    xs = np.linspace(0, 2, 8)
    ys = curve(xs)
    assert_allclose(ys, np.power(10, xs))


def test_curve_eval_interpolator() -> None:
    mock_value = Mock()
    mock_interp_instance = Mock(return_value=mock_value)
    mock_interp = Mock(return_value=mock_interp_instance)
    points = [[0, 1], [0, 0]]
    curve = Curve(points, interpolator=mock_interp)
    xs = Mock()
    ys = curve(xs)
    mock_interp.assert_called_once()
    assert_allclose(mock_interp.mock_calls[0][1], points)
    mock_interp_instance.assert_called_once_with(xs)
    assert ys is mock_value
    mock_interp.reset_mock()
    mock_interp_instance.reset_mock()
    ys = curve(xs)
    mock_interp.assert_not_called()
    mock_interp_instance.assert_called_once_with(xs)
    assert ys is mock_value


def test_curve_eval_interpolator_update() -> None:
    mock = Mock()
    curve = Curve([[0, 1], [0, 0]], interpolator=mock)
    xs = Mock()

    curve(xs)
    mock.assert_called_once()
    mock.reset_mock()

    curve.add(0.5, 0.5)
    curve(xs)
    mock.assert_called_once()
    mock.reset_mock()

    curve.remove(1)
    curve(xs)
    mock.assert_called_once()
    mock.reset_mock()

    curve.set(0, 0, 0.5)
    curve(xs)
    mock.assert_called_once()
    mock.reset_mock()

    curve.reset()
    curve(xs)
    mock.assert_called_once()
    mock.reset_mock()

    mock2 = Mock()
    curve.interpolator = mock2
    curve(xs)
    mock2.assert_called_once()
    mock.assert_not_called()
