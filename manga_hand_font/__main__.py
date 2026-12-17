"""Make a font that looks lettered by hand.

    manga-hand-font hand --sample bubble.png "WHAT IS THE MEANING OF THIS" -o hand.ttf
    manga-hand-font pen comic 14 -o comic.ttf
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from .hand import NotEnough, Sample, hand_font
from .pens import WIDTHS, Pen, pen_font
from .strokes import NIBS


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="manga-hand-font", description="Make a font that looks lettered by hand.")
    commands = parser.add_subparsers(dest="command", required=True)
    hand = commands.add_parser("hand", help="a font in the hand of lettered words: the net draws every other letter")
    hand.add_argument("--sample", nargs=2, action="append", required=True, metavar=("PICTURE", "TEXT"),
                      help="a picture of lettering in capitals and what it says; give more of one hand for a better font")
    pen = commands.add_parser("pen", help="a font drawn by a pen, without the net")
    pen.add_argument("kind", choices=list(NIBS))
    pen.add_argument("weight", type=int, help="stroke width, percent of the cap height: 8 to 28 read well")
    pen.add_argument("--width", type=int, choices=list(WIDTHS), default=100, help="percent of the usual letter width")
    for command in (hand, pen):
        command.add_argument("-o", "--out", type=Path, required=True, help="the font file to write, .ttf")
        command.add_argument("--name", help="the font's family name")
    args = parser.parse_args(argv)

    if args.command == "pen":
        path = pen_font(Pen(args.kind, args.weight, args.width), args.out, args.name)
        print(path)
        return 0
    samples = []
    for picture, text in args.sample:
        path = Path(picture)
        data = np.fromfile(path, np.uint8) if path.is_file() else np.empty(0, np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if image is None:
            parser.error(f"cannot read {picture}")
        samples.append(Sample(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), text.replace("\\n", "\n")))
    try:
        made = hand_font(samples, args.out, args.name)
    except NotEnough as error:
        print(error, file=sys.stderr)
        return 1
    print(f"{made.path}: {made.family}, from the letters {made.seen}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
