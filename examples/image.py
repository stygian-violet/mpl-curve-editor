#!/usr/bin/env python3

import os
import sys

# Add ../src to module paths
sys.path.append(
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'
    )
)

from functools import partial

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.image import AxesImage

from mpl_curve_editor import Curve, CurveEditor, EndPointConstraint


def generate_image(
    size: int = 256,
    points: int = 8,
    seed: int = 13,
) -> np.ndarray:
    """Generate a random square image.

    Parameters
    ----------
    size : int, optional
        Image size in pixels.
    points : int, optional
        Number of random points used to generate the image.
    seed : int, optional
        Random seed.

    Returns
    -------
    ndarray of float64, shape (`size`, `size`)
        Generated image. The pixel values are in the [0, 1] interval.
    """
    xs_ = np.linspace(0, 1, size)
    xs, ys = np.meshgrid(xs_, xs_)
    xs2, ys2 = np.empty_like(xs), np.empty_like(ys)
    rng = np.random.default_rng(seed=seed)
    ps = rng.random((points, 2))
    res = np.ones_like(xs)
    for p in ps:
        np.subtract(xs, p[0], out=xs2)
        np.subtract(ys, p[1], out=ys2)
        np.hypot(xs2, ys2, out=xs2)
        np.minimum(res, xs2, out=res)
    res /= np.max(res)
    return res


def filter_image(image: np.ndarray, mpl_image: AxesImage, curve: Curve) -> None:
    """Apply a curve filter to an image and display it.

    Parameters
    ----------
    image : ndarray
        Image data.
    mpl_image: ~matplotlib.image.AxesObject
        Matplotlib object for displaying the image.
    curve : ~mpl_curve_editor.Curve
        Filter curve.
    """
    # Recompute the image
    filtered_image = curve(image)
    # Update the image widget
    mpl_image.set_data(filtered_image)
    # Redraw the image
    fig = mpl_image.get_figure()
    if fig is None:
        return
    if fig.canvas.supports_blit:
        ax = mpl_image.axes
        ax.draw_artist(mpl_image)
        fig.canvas.blit(ax.bbox)
    else:
        fig.canvas.draw_idle()


def main() -> None:
    # Switch to the ToolManager backend to allow the curve
    # editor to modify the toolbar
    plt.rcParams['toolbar'] = 'toolmanager'

    # Use the dark theme
    # plt.style.use('dark_background')

    # Create a curve with fixed endpoint x coordinates
    curve = Curve([[0, 1], [0, 1]], EndPointConstraint.FIXED_X)

    fig, (ax, img_ax) = plt.subplots(1, 2)
    fig.set_size_inches(10, 5.25)

    img_ax.set_aspect(1)
    img_ax.set_xticks([])
    img_ax.set_yticks([])

    # Generate and display a random image
    image = generate_image()
    mpl_image = img_ax.imshow(image)

    ax.set_aspect(1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel('Input brightness')
    ax.set_ylabel('Output brightness')

    # Compute the histogram of the image
    # and use it as a background for the curve editor
    counts, bins = np.histogram(image.reshape((-1,)), bins=256)
    counts = counts / np.max(counts)  # noqa: PLR6104
    ax.stairs(counts, bins, fill=True, color='#80808080')

    widget = CurveEditor(ax, curve)
    widget.on_change(partial(filter_image, image, mpl_image))

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
