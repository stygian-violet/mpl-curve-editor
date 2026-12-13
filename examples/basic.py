#!/usr/bin/env python3

import os
import sys

# Add ../src to module paths
sys.path.append(
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'
    )
)

from matplotlib import pyplot as plt

from mpl_curve_editor import Curve, CurveEditor


# Define a handler for curve change events
def curve_changed(curve: Curve) -> None:
    print(f'curve changed:\n{curve.points.T}\n')


def main() -> None:
    # Switch to the ToolManager backend to allow the curve
    # editor to modify the toolbar
    plt.rcParams['toolbar'] = 'toolmanager'

    # Use the dark theme
    # plt.style.use('dark_background')

    # Create a curve
    xs = [0, 0.5, 1]
    ys = [-1, -0.5, 1]
    curve = Curve([xs, ys])

    fig, ax = plt.subplots()
    # fig.set_size_inches(10, 5)

    # Create a curve editor
    widget = CurveEditor(ax, curve)
    # Handle curve change events
    widget.on_change(curve_changed)

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
