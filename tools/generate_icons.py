#!/usr/bin/env python3

import os
import re
from typing import Any

try:
    from freecad import app as FreeCAD  # type: ignore[import-not-found]
except ImportError:
    import FreeCAD  # type: ignore[import-not-found]

import Draft  # type: ignore[import-not-found]
from cairosvg import svg2pdf, svg2png  # type: ignore[import-not-found]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ICON_FILE = os.path.join(ROOT, 'src/icons/icons.FCStd')
ICON_DIR = os.path.join(ROOT, 'src/mpl_curve_editor/icons')

RE_ICON_NAME = r'^icon_(.*)$'
RE_PATH_D = r'\bd\s*=\s*["\'][^"\']+["\']'

ICON_SIZE_SVG = 72
ICON_SIZE_PNG = 24
ICON_SIZE_PNG_LARGE = 48
ICON_SIZE_PDF = 72

ICON_SVG = """<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" "http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd">
<svg width="{size}pt" height="{size}pt" viewBox="0 0 {size} {size}" version="1.1" xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">
  <g transform="translate({half_size},{half_size}) scale(1,-1)" style="fill:black;" fill-rule="evenodd">
    {path}
  </g>
</svg>
"""


def sketch_to_svg(sketch: Any) -> str:
    path = Draft.get_svg(sketch.Shape, linewidth=0, fillstyle='#000')
    m = re.search(RE_PATH_D, path)
    if m is None:
        msg = f'"d" attribute not found in {path}'
        raise ValueError(msg)
    path = f'<path {m.group()}/>'
    return ICON_SVG.format(
        path=path, size=ICON_SIZE_SVG, half_size=ICON_SIZE_SVG / 2
    )


def generate_icons() -> list[str]:
    icon_names = []
    doc = FreeCAD.openDocument(ICON_FILE)
    icons = doc.findObjects(Type='Sketcher::SketchObject', Label=RE_ICON_NAME)
    for icon in icons:
        m = re.match(RE_ICON_NAME, icon.Label)
        if m is None:
            continue
        name = m.group(1)
        icon_names.append(name)

        svg_path = os.path.join(ICON_DIR, f'{name}.svg')
        print(svg_path)
        svg = sketch_to_svg(icon)
        svg_data = svg.encode('utf-8')
        with open(svg_path, 'w', encoding='utf-8') as fp:
            fp.write(svg)

        svg_link_path = os.path.join(ICON_DIR, f'{name}-symbolic.svg')
        print(svg_link_path)
        os.symlink(os.path.basename(svg_path), svg_link_path)

        png_path = os.path.join(ICON_DIR, f'{name}.png')
        print(png_path)
        svg2png(
            bytestring=svg_data,
            write_to=png_path,
            output_width=ICON_SIZE_PNG,
            output_height=ICON_SIZE_PNG,
        )

        png_large_path = os.path.join(ICON_DIR, f'{name}_large.png')
        print(png_large_path)
        svg2png(
            bytestring=svg_data,
            write_to=png_large_path,
            output_width=ICON_SIZE_PNG_LARGE,
            output_height=ICON_SIZE_PNG_LARGE,
        )

        pdf_path = os.path.join(ICON_DIR, f'{name}.pdf')
        print(pdf_path)
        svg2pdf(
            bytestring=svg_data,
            write_to=pdf_path,
            output_width=ICON_SIZE_PDF,
            output_height=ICON_SIZE_PDF,
        )

    return icon_names


def main() -> None:
    print('Deleting existing icons...')
    for f in os.listdir(ICON_DIR):
        path = os.path.join(ICON_DIR, f)
        print(path)
        os.remove(path)

    print(f'\nGenerating icons from "{ICON_FILE}"...')
    icons = generate_icons()

    if not icons:
        print('\nNo icons found, exiting')


if __name__ == '__main__':
    main()
