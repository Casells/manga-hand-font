"""Find the letters of a known text in a picture of it, and tell which is which.

The text is known, so the picture's parts can be matched to its letters in reading order, by how each letter
looks in a few fonts and pens: a part far from every look of its letter is skipped.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .pens import Pen
from .strokes import LETTERS, draw

CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
MAX_LETTERS = 60        # more tell nothing new
TALLEST = 60            # pixels of a letter: larger lettering is compared smaller
_SIDE = 20              # pixels of a letter's shape
PIXELS = (_SIDE + 4) ** 2  # values in it
_SKIP = 0.42            # what a letter that was not found costs
_UNLIKE = 0.5           # letters further apart are not the same letter
_LEAN = 0.21            # how far slanted text leans
# Looks to tell letters apart by: pens, and common fonts where the system has them.
_PENS = (Pen("stick", 14), Pen("brush", 21), Pen("comic", 14, 80, True), Pen("comic", 16, 62), Pen("rough", 16),
         Pen("rough", 16, slanted=True))
_FONTS = ("arial", "georgia", "comic", "seguibl", "consola", "DejaVuSans", "DejaVuSerif", "NotoSerif-Regular",
          "LiberationSans-Regular", "LiberationSerif-Regular")
_FONT_DIRS = ("C:/Windows/Fonts", "/usr/share/fonts", "/usr/local/share/fonts", "/Library/Fonts",
              "/System/Library/Fonts/Supplemental")


@dataclass(frozen=True)
class Shape:
    """A letter blurred in a square, and how wide it was."""

    pixels: np.ndarray
    wide: float


def shape(mask: np.ndarray) -> Shape | None:
    x, y, w, h = cv2.boundingRect(mask)
    if w < 2 or h < 2:
        return None
    letter = mask[y:y + h, x:x + w].astype(np.float32) / 255
    small = cv2.resize(letter, (_SIDE, _SIDE), interpolation=cv2.INTER_AREA if min(w, h) >= _SIDE else cv2.INTER_LINEAR)
    return Shape(cv2.GaussianBlur(np.pad(small, 2), (0, 0), 0.9).ravel(), float(np.log(w / h)))


def unlike(a: Shape, b: Shape) -> float:
    """0 for the same shape; about 0.1 for the same letter of one font, 0.5 for another letter."""
    return 2.2 * float(np.abs(a.pixels - b.pixels).mean()) + 0.25 * min(1.2, abs(a.wide - b.wide))


def font_shapes(path: str | Path) -> dict[str, Shape]:
    """The shapes of a font's letters and digits (the body alone of i and j)."""
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(str(path), 72, index=0)
    found = {}
    for char in CHARS:
        left, top, right, bottom = font.getbbox(char)
        if right - left < 2 or bottom - top < 2:
            continue
        image = Image.new("L", (int(right - left) + 4, int(bottom - top) + 4))
        ImageDraw.Draw(image).text((2 - left, 2 - top), char, font=font, fill=255)
        mask = np.array(image)
        if char in "ij":
            _count, labels, stats, _centres = cv2.connectedComponentsWithStats(cv2.compare(mask, 127, cv2.CMP_GT))
            body = 1 + int(stats[1:, cv2.CC_STAT_HEIGHT].argmax()) if len(stats) > 1 else 0
            mask = np.where(labels == body, mask, 0).astype(np.uint8)
        if (outline := shape(mask)) is not None:
            found[char] = outline
    return found


def pen_shapes(pen: Pen) -> dict[str, Shape]:
    letters = {char: draw(char, pen.nib, pen.weight / 100, 72) for char in CHARS if char in LETTERS}
    drawn = {char: shape(sheared(letter) if pen.slanted else letter) for char, letter in letters.items()}
    return {char: found for char, found in drawn.items() if found is not None}


def sheared(letter: np.ndarray, lean: float = _LEAN) -> np.ndarray:
    """The same pixels leaning to the right, or to the left for a lean below 0."""
    height, width = letter.shape
    pad = round(abs(lean) * height) + 1
    matrix = np.float32([[1, -lean, max(0, lean) * height], [0, 1, 0]])
    return cv2.warpAffine(np.pad(letter, ((0, 0), (pad, pad))), matrix, (width + 3 * pad, height))


@lru_cache(maxsize=1)
def looks() -> tuple[dict[str, Shape], ...]:
    """The pens, and the common fonts this computer has."""
    found = []
    for folder in map(Path, _FONT_DIRS):
        if folder.is_dir():
            files = {path.stem.lower(): path for path in folder.rglob("*.tt[fc]")}
            for name in _FONTS:
                if name.lower() in files:
                    try:
                        found.append(font_shapes(files[name.lower()]))
                    except OSError:
                        pass
    return tuple(found) + tuple(pen_shapes(pen) for pen in _PENS)


def _colours(image: np.ndarray) -> Iterator[np.ndarray]:
    """Masks that may be the lettering: the image's main colours, one by one and darker or lighter ones together."""
    colours = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    some = colours[np.random.default_rng(1).choice(len(colours), min(len(colours), 6000), replace=False)]
    stop = cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0
    for count in (2, 3, 4):
        if len(some) < count:
            return
        _fit, _labels, centres = cv2.kmeans(some, count, None, stop, 2, cv2.KMEANS_PP_CENTERS)
        centres = centres[np.argsort(centres[:, 0])]
        nearest = np.argmin(((colours[:, None] - centres[None]) ** 2).sum(2), axis=1).reshape(image.shape[:2])
        for number in range(count):
            yield nearest == number
            if 0 < number < count - 1:
                yield nearest <= number
                yield nearest >= number


def _parts(mask: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int, int, int, int]]]:
    """Labels and (x, y, w, h, label) of the mask's parts that can be letters or words, not what lies behind them."""
    _count, labels, stats, _centres = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    height, width = mask.shape
    parts = []
    for label, (x, y, w, h, area) in enumerate(stats[1:].tolist(), start=1):
        edges = (x <= 0) + (y <= 0) + (x + w >= width) + (y + h >= height)
        if edges >= 2 or (edges and max(w / width, h / height) > 0.9) or h < 7 or area < 15:
            continue
        parts.append((x, y, w, h, label))
    return labels, parts


def _reading_order(parts: list[tuple]) -> list[tuple]:
    """Line by line, left to right."""
    usual = float(np.median([part[3] for part in parts]))
    lines: list[list[tuple]] = []
    for part in sorted(parts, key=lambda part: part[1] + part[3] / 2):
        middle = part[1] + part[3] / 2
        for line in lines:
            near = min(line, key=lambda other: abs(other[0] - part[0]))
            if abs(middle - near[1] - near[3] / 2) < 0.5 * usual:
                line.append(part)
                break
        else:
            lines.append([part])
    lines.sort(key=lambda line: np.mean([part[1] + part[3] / 2 for part in line]))
    return [part for line in lines for part in sorted(line, key=lambda part: part[0])]


def _aligned(shapes: list[Shape], text: str, known: tuple[dict[str, Shape], ...]) -> tuple[float, list[tuple[int, int]]]:
    """Which shape is which letter of the text, both in reading order: the cost per letter and the pairs."""
    count, length = len(shapes), len(text)
    pixels, wide = np.stack([item.pixels for item in shapes]), np.array([item.wide for item in shapes])
    far = np.ones((count, length))
    columns: dict[str, np.ndarray] = {}
    for at, char in enumerate(text):
        if char not in columns:
            column = np.ones(count)
            for table in known:
                if char in table:
                    letter = table[char]
                    gap = (2.2 * np.abs(pixels - letter.pixels).mean(axis=1)
                           + 0.25 * np.minimum(1.2, np.abs(wide - letter.wide)))
                    column = np.minimum(column, gap)
            columns[char] = column
        far[:, at] = columns[char]
    costs = [[0.0] * (length + 1) for _row in range(count + 1)]
    for at in range(1, length + 1):
        costs[0][at] = at * _SKIP
    for row in range(1, count + 1):
        line, above, gaps = costs[row], costs[row - 1], far[row - 1].tolist()
        line[0] = row * _SKIP
        for at in range(1, length + 1):
            line[at] = min(above[at - 1] + gaps[at - 1], above[at] + _SKIP, line[at - 1] + _SKIP)
    row, at, pairs = count, length, []
    while row and at:
        if costs[row][at] == costs[row - 1][at - 1] + float(far[row - 1, at - 1]):
            row, at = row - 1, at - 1
            if far[row, at] < _UNLIKE:
                pairs.append((row, at))
        elif costs[row][at] == costs[row - 1][at] + _SKIP:
            row -= 1
        else:
            at -= 1
    return costs[count][length] / max(1, length), pairs[::-1]


def coverage(image: np.ndarray, letter: np.ndarray, at: tuple[int, int], pad: int = 2) -> np.ndarray | None:
    """How much of each pixel the letter covers (0 to 1), with ``pad`` pixels around its box.

    The colours a letter was found by may take in all of its soft edges or none, which are much of a thin
    stroke: this is measured by the letter's own colour and the one around it. The pad is cut at the image's edge.
    """
    height, width = letter.shape
    y, x = max(0, at[0] - pad), max(0, at[1] - pad)
    piece = image[y:at[0] + height + pad, x:at[1] + width + pad].astype(np.float32)
    mask = np.zeros(piece.shape[:2], np.uint8)
    mask[at[0] - y:at[0] - y + height, at[1] - x:at[1] - x + width] = letter
    grown = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    inner, around = cv2.erode(mask, np.ones((3, 3), np.uint8)) > 0, (grown > 0) & (cv2.dilate(mask, np.ones((3, 3), np.uint8)) == 0)
    if np.count_nonzero(inner) < 5 or np.count_nonzero(around) < 5:
        return None
    ink, paper = np.median(piece[inner], axis=0), np.median(piece[around], axis=0)
    apart = float(((ink - paper) ** 2).sum())
    if apart < 400:
        return None
    return (np.clip(((piece - paper) @ (ink - paper)) / apart, 0, 1) * (grown > 0)).astype(np.float32)


def fitted(image: np.ndarray, text: str) -> np.ndarray:
    """The sample at a size that is quick to compare: letters about TALLEST pixels high at most."""
    lines = max(1, len([line for line in text.split("\n") if line.strip()]))
    letters = max(1, len(text.replace("\n", "")))
    height, width = image.shape[:2]
    tall = min(height / lines, 1.7 * (height * width / letters) ** 0.5)
    if tall <= TALLEST:
        return image
    return cv2.resize(image, None, fx=TALLEST / tall, fy=TALLEST / tall, interpolation=cv2.INTER_AREA)


@dataclass(frozen=True)
class Found:
    """A letter of the text and where it is in the sample."""

    char: str
    index: int                  # in the text, of the characters in CHARS
    mask: np.ndarray            # 255 where the letter is, the size of its box
    shape: Shape
    at: tuple[int, int]         # row and column of the box


def find(image: np.ndarray, text: str, known: tuple[dict[str, Shape], ...], mask: np.ndarray | None = None) -> list[Found]:
    """The letters of ``text`` in the sample, told apart by how they look in ``known``.

    ``mask``: where the lettering is, when that is known; else its colour is looked for."""
    text = "".join(char for char in text if char in CHARS)[:MAX_LETTERS]
    best = None
    for mask in (_colours(image) if mask is None else [mask]) if text else ():
        labels, parts = _parts(mask)
        if not parts:
            continue
        tall = np.percentile([part[3] for part in parts], 80)
        parts = [part for part in parts if 0.45 * tall <= part[3] <= 1.8 * tall]
        if not 0.4 * len(text) <= len(parts) <= 2.2 * len(text) + 4:
            continue
        found = []
        for x, y, w, h, label in _reading_order(parts):
            letter = np.where(labels[y:y + h, x:x + w] == label, 255, 0).astype(np.uint8)
            if (outline := shape(letter)) is not None:
                found.append((letter, outline, (y, x)))
        if not found:
            continue
        cost, pairs = _aligned([outline for _letter, outline, _at in found], text, known)
        if pairs and (best is None or cost < best[0]):
            best = cost, [Found(text[at], at, *found[row]) for row, at in pairs]
    return best[1] if best is not None else []
