"""Fonts that look lettered by hand, drawn by a pen: a stick in the sand, comic lettering, a brush, torn letters.

A pen (see ``strokes``) of some kind and weight draws every letter, Latin and Cyrillic, and the outlines become an
ordinary TrueType font. No model is needed for them. The same pen always gives the same font.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .strokes import LETTERS, NIBS, Nib, baseline, draw, narrowed

WEIGHTS = (8, 10, 12, 14, 16, 18, 21, 24, 28)  # stroke widths that read well, percent of the cap height
WIDTHS = {100: "", 80: "Slim", 62: "Narrow"}   # percent of the pen's usual letter width, and the word for it
UNITS, CAPS = 1000, 700                        # of the font: an em, and the cap height in it
_SIZE = 350             # pixels of the cap height the outlines are traced at
_SMOOTH = 1.6           # pixels
_EXACT = 0.35           # pixels an outline may stray from what was drawn


@dataclass(frozen=True)
class Pen:
    kind: str               # stick, comic, brush or rough
    weight: int             # stroke width, percent of the cap height
    width: int = 100        # one of WIDTHS
    slanted: bool = False   # the letters lean to the right, as italic text does

    def __post_init__(self) -> None:
        if self.kind not in NIBS:
            raise ValueError(f"No pen {self.kind!r}: {', '.join(NIBS)}")
        if not 3 <= self.weight <= 40:
            raise ValueError("A pen's weight is 3 to 40 percent of the cap height")
        if self.width not in WIDTHS:
            raise ValueError(f"A pen's width is one of {', '.join(map(str, WIDTHS))}")

    @property
    def family(self) -> str:
        return f"Manga {self.kind.capitalize()} {self.weight} {WIDTHS[self.width]}".rstrip()

    @property
    def nib(self) -> Nib:
        return narrowed(NIBS[self.kind], self.width / 100)


def pens() -> list[Pen]:
    """Pens of every kind, weight and width; torn letters are narrow as they are."""
    return [Pen(kind, weight, width) for kind in NIBS for width in WIDTHS if width == 100 or kind != "rough"
            for weight in WEIGHTS]


def pen_font(pen: Pen, path: str | Path, family: str | None = None) -> Path:
    """Draw the alphabet with the pen and write it as a TrueType font."""
    nib, gap = pen.nib, round(pen.nib.gap * CAPS)
    letters = {}
    for char, letter in _characters().items():
        # A second drawing for the small letter, so that a word's letters differ as in handwriting.
        drawn = draw(letter, nib, pen.weight / 100, _SIZE, seed=1 if char == letter else 2)
        letters[char] = _outlines(drawn), gap // 2, gap - gap // 2
    path = Path(path)
    write_font(path, family or pen.family, letters, round(nib.space * CAPS))
    return path


def _outlines(image: np.ndarray) -> list[np.ndarray]:
    """Closed outlines of a drawn letter in font units: the letter's own clockwise, holes the other way."""
    found, _tree = cv2.findContours(cv2.compare(image, 127, cv2.CMP_GT), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    reach = int(4 * _SMOOTH)
    window = np.exp(-0.5 * (np.arange(-reach, reach + 1) / _SMOOTH) ** 2)
    window /= window.sum()
    outlines = []
    for contour in found:
        points = contour[:, 0].astype(np.float32)
        if len(points) < 4 * reach:
            continue  # a speck between two strokes
        around = np.vstack([points[-reach:], points, points[:reach]])
        points = np.column_stack([np.convolve(around[:, axis], window, "valid") for axis in (0, 1)]).astype(np.float32)
        points = cv2.approxPolyDP(points[:, None], _EXACT, True)[:, 0]
        points = np.column_stack([points[:, 0] + 0.5, baseline(_SIZE) - points[:, 1] - 0.5]) * (CAPS / _SIZE)
        outlines.append(np.rint(points).astype(int))
    return outlines


def _characters() -> dict[str, str]:
    """What the font holds: character to the letter drawn for it. Small letters are capitals too."""
    found = {char: char for char in LETTERS}
    for char in LETTERS:
        small = char.lower()
        if small != char and len(small) == 1:
            found[small] = char
    return found


def write_font(path: Path, family: str, letters: dict[str, tuple[list[np.ndarray], int, int]], space: int) -> None:
    """``letters``: outlines in font units and the white on the left and on the right of them."""
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.ttGlyphPen import TTGlyphPen

    empty = TTGlyphPen(None).glyph()
    glyphs, metrics = {".notdef": empty, "space": empty}, {".notdef": (500, 0), "space": (space, 0)}
    names = {32: "space", 0xA0: "space"}
    for char, (outlines, before, after) in letters.items():
        points = np.vstack(outlines)
        left, right = points[:, 0].min(), points[:, 0].max()
        glyph = TTGlyphPen(None)
        for outline in outlines:
            moved = [(int(x - left) + before, int(y)) for x, y in outline]
            glyph.moveTo(moved[0])
            for point in moved[1:]:
                glyph.lineTo(point)
            glyph.closePath()
        name = f"uni{ord(char):04X}"
        glyphs[name], metrics[name] = glyph.glyph(), (max(0, int(right - left) + before + after), before)
        names[ord(char)] = name
    font = FontBuilder(UNITS, isTTF=True)
    font.setupGlyphOrder(list(glyphs))
    font.setupCharacterMap(names)
    font.setupGlyf(glyphs)
    font.setupHorizontalMetrics(metrics)
    font.setupHorizontalHeader(ascent=950, descent=-250)
    font.setupNameTable({"familyName": family, "styleName": "Regular", "fullName": family,
                         "uniqueFontIdentifier": family, "psName": family.replace(" ", ""),
                         "version": "Version 1.000"})
    font.setupOS2(sTypoAscender=950, sTypoDescender=-250, usWinAscent=950, usWinDescent=250, sCapHeight=CAPS,
                  sxHeight=CAPS, fsSelection=0x40)
    font.setupPost()
    path.parent.mkdir(parents=True, exist_ok=True)
    font.save(str(path))
