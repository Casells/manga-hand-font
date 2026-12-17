"""How close the net's letters are to the real ones of fonts it has never seen, next to what there is without it.

    python -m training.check set weights.pt sheet.png

For every held face the net and the rivals see the same few Latin capitals, worn as on a page, and answer with the
Ukrainian alphabet. ``pen``: the pen closest to those capitals. ``font``: the closest font of the ones
the net was taught on. Numbers are ``letters.unlike`` (0.1 the same letter, 0.5 another one) and the shared area.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

from manga_hand_font.pens import Pen, pens
from manga_hand_font.letters import sheared as _sheared, shape, unlike
from manga_hand_font.strokes import baseline, draw
from training.data import CAPS, FOOT, SIDE, UKRAINIAN
from training.train import Hands, covered, distance

SHOWN = 8


def pen_picture(pen: Pen, char: str) -> np.ndarray:
    ink = draw(char, pen.nib, pen.weight / 100, CAPS)
    ink = _sheared(ink) if pen.slanted else ink
    columns = np.flatnonzero(ink.max(0) > 20)
    ink = ink[:, columns[0]:columns[-1] + 1][:, :SIDE]
    image, top, left = np.zeros((SIDE, SIDE), np.uint8), round(FOOT - baseline(CAPS)), (SIDE - ink.shape[1]) // 2
    rows = slice(max(0, top), min(SIDE, top + len(ink)))
    image[rows, left:left + ink.shape[1]] = ink[rows.start - top:rows.stop - top]
    return image


def share(a: np.ndarray, b: np.ndarray) -> float:
    """The area both letters cover, of all they cover, at the best place from side to side."""
    a, b = a > 127, b > 127
    return max(np.count_nonzero((moved := np.roll(b, by, 1)) & a) / max(1, np.count_nonzero(moved | a)) for by in range(-3, 4))


def main(folder: str, weights: str, sheet: str) -> None:
    from manga_hand_font.net import drawn as ask
    from manga_hand_font.net import load

    net = load(Path(weights))
    hands, taught = Hands(folder, 7, held=True), Hands(folder, 7)
    at = [hands.chars.index(char) for char in UKRAINIAN]
    every = [Pen(pen.kind, pen.weight, pen.width, slanted) for pen in pens() for slanted in (False, True)]
    drawn: dict[tuple, np.ndarray] = {}

    def pen_letter(pen, char):
        if (pen, char) not in drawn:
            drawn[pen, char] = pen_picture(pen, char)
        return drawn[pen, char]

    rivals = [face for kind, groups in taught.kinds.items() if kind != "latin" for group in groups.values() for face in group]
    shapes = {}

    def known(key, image):
        if key not in shapes:
            shapes[key] = shape(image)
        return shapes[key]

    def closest(shown, seen, options, letter):
        def far(option):
            return np.mean([unlike(one, found) if (found := known((option, char), letter(option, char))) is not None else 1
                            for char, one in zip(shown, seen)])
        return min(options, key=far)

    rows, totals = [], []
    for kind, groups in hands.kinds.items():
        for group, faces in groups.items():
            for face in faces[:: max(1, len(faces) // 2)][:2]:
                if kind == "latin" or not hands.there[face, at].all():
                    continue
                shown = hands.rng.choice(hands.latin, SHOWN, replace=False)
                worn = np.stack([hands._worn(distance(hands.letters[face, char])) for char in shown])
                seen = [shape(cv2.compare(image, 0.5, cv2.CMP_GT)) for image in worn]     # as ``letters.find`` gives them
                told = ask(list(zip(worn, hands.plain[shown] / 255)), hands.plain[at] / 255, net)
                made = (covered(told) * 255).astype(np.uint8)
                names = [hands.chars[char] for char in shown]
                pen = closest(names, seen, every, pen_letter)
                font = closest(shown, seen, rivals, lambda option, char: taught.letters[option, char])
                real = hands.letters[face, at]
                answers = made, np.stack([pen_letter(pen, char) for char in UKRAINIAN]), taught.letters[font, at]
                result = []
                for answer in answers:
                    gaps = [unlike(shape(one), shape(a)) if one.max() > 127 else 1 for one, a in zip(answer, real)]
                    result += [float(np.mean(gaps)), float(np.mean([share(a, one) for one, a in zip(answer, real)]))]
                totals.append(result)
                print(f"{hands.faces[face]['name'].split('/')[-1][:34]:34}", " ".join(f"{value:.3f}" for value in result),
                      pen.family, "|", taught.faces[font]["family"], flush=True)
                if len(rows) < 4 * 14:
                    some = [UKRAINIAN.index(char) for char in "АБГДЕЄЖЗИЇЙКЛМНПРУФЦЧШЮЯ"]
                    blank = np.zeros((SIDE, 40), np.uint8)
                    for letters in (real, *answers):
                        head = (worn * 255).astype(np.uint8) if letters is real else np.zeros((SHOWN, SIDE, SIDE), np.uint8)
                        rows.append(np.hstack([*head, blank, *letters[some]]))
                    rows.append(np.full((8, rows[-1].shape[1]), 60, np.uint8))
    print("mean: net, pen, font (unlike, share):", " ".join(f"{value:.3f}" for value in np.mean(totals, 0)))
    print("net beats pen on", sum(row[0] < row[2] for row in totals), "and font on", sum(row[0] < row[4] for row in totals),
          "of", len(totals))
    picture = 255 - np.vstack(rows)
    cv2.imwrite(sheet, cv2.resize(picture, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA))


if __name__ == "__main__":
    main(*sys.argv[1:])
