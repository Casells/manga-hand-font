"""Fonts come out whole, with Cyrillic, and in the hand they were made from. The samples are drawn by the pens."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from manga_hand_font import NotEnough, Pen, Sample, hand_font, pen_font
from manga_hand_font.__main__ import main
from manga_hand_font.strokes import LETTERS, NIBS, baseline, draw

UKRAINIAN = "АБВГҐДЕЄЖЗИІЇЙКЛМНОПРСТУФХЦЧШЩЬЮЯ"
TEXT = "THE QUICK BROWN FOX\nJUMPS OVER THE LAZY DOG"


def lettered(text: str, kind: str = "brush", weight: float = 0.2, caps: int = 48) -> np.ndarray:
    """Dark letters of a pen on light paper, line under line, as in a speech bubble."""
    lines = []
    for line in text.split("\n"):
        pieces = []
        for char in line:
            if char == " ":
                pieces.append(np.zeros((round(2.05 * caps), round(0.45 * caps)), np.uint8))
                continue
            ink = draw(char, NIBS[kind], weight, caps)
            columns = np.flatnonzero(ink.max(0))
            pieces += [ink[:, columns[0]:columns[-1] + 1], np.zeros((ink.shape[0], round(0.12 * caps)), np.uint8)]
        lines.append(np.hstack(pieces))
    wide = max(line.shape[1] for line in lines)
    ink = np.vstack([np.pad(line, ((0, 0), ((wide - line.shape[1]) // 2, (wide - line.shape[1] + 1) // 2))) for line in lines])
    ink = np.pad(ink, 24).astype(np.float32)[..., None] / 255
    return (255 * (1 - ink) + ink * np.array((24, 22, 30))).round().astype(np.uint8)


def _stroke(font: str, char: str = "H") -> float:
    """The letter's stroke width, a share of its height, as the font draws it."""
    face = ImageFont.truetype(font, 200)
    left, top, right, bottom = face.getbbox(char)
    image = Image.new("L", (int(right - left) + 8, int(bottom - top) + 8))
    ImageDraw.Draw(image).text((4 - left, 4 - top), char, font=face, fill=255)
    return _width(np.array(image) > 127)


def _width(mask: np.ndarray) -> float:
    inside = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)
    ridge = inside[(inside > 0.9) & (inside >= cv2.dilate(inside, np.ones((3, 3), np.uint8)) - 1e-6)]
    return 2 * float(np.median(ridge)) / cv2.boundingRect(mask.astype(np.uint8))[3]


def _chars(path) -> set[str]:
    with TTFont(path) as font:
        return {chr(code) for code in font.getBestCmap()}


def test_a_pen_gives_a_font_with_latin_cyrillic_and_small_letters(tmp_path):
    path = pen_font(Pen("comic", 14), tmp_path / "comic.ttf")
    chars = _chars(path)
    assert set(LETTERS) <= chars and set(UKRAINIAN.lower()) <= chars and {" ", "a", "z"} <= chars
    with TTFont(path) as font:
        assert font["name"].getDebugName(1) == "Manga Comic 14"
    assert 0.09 < _stroke(str(path)) < 0.2
    with pytest.raises(ValueError):
        Pen("pencil", 14)


def test_the_net_draws_every_letter_in_the_hand_of_a_sample(tmp_path):
    made = hand_font([Sample(lettered(TEXT), TEXT)], tmp_path / "hand.ttf", "Sample Hand")
    assert made.family == "Sample Hand" and len(made.seen) >= 20
    assert set(UKRAINIAN) | set(UKRAINIAN.lower()) <= _chars(made.path)
    lettered_h = _width(draw("H", NIBS["brush"], 0.2, 200) > 127)
    for char in "HЖШЯ":
        assert 0.6 * lettered_h < _stroke(str(made.path), char) < 1.6 * lettered_h, char


def test_heavier_lettering_gives_a_heavier_font(tmp_path):
    light = hand_font([Sample(lettered(TEXT, "comic", 0.09), TEXT)], tmp_path / "light.ttf")
    heavy = hand_font([Sample(lettered(TEXT, "comic", 0.22), TEXT)], tmp_path / "heavy.ttf")
    for char in "HДЖ":
        assert _stroke(str(heavy.path), char) > 1.5 * _stroke(str(light.path), char)


def test_too_few_letters_are_refused():
    with pytest.raises(NotEnough):
        hand_font([Sample(lettered("ABBA OBA"), "ABBA OBA")], "never.ttf")
    with pytest.raises(NotEnough):
        hand_font([Sample(lettered("THE QUICK BROWN FOX"), "the quick brown fox")], "never.ttf")  # not in capitals


def test_the_command_line_writes_both_kinds(tmp_path, capsys):
    picture = tmp_path / "бульбашка.png"
    cv2.imencode(".png", cv2.cvtColor(lettered(TEXT), cv2.COLOR_RGB2BGR))[1].tofile(picture)
    assert main(["hand", "--sample", str(picture), TEXT.replace("\n", " "), "-o", str(tmp_path / "hand.ttf")]) == 0
    assert "from the letters" in capsys.readouterr().out and (tmp_path / "hand.ttf").is_file()
    assert main(["pen", "rough", "16", "-o", str(tmp_path / "rough.ttf"), "--name", "Torn"]) == 0
    with TTFont(tmp_path / "rough.ttf") as font:
        assert font["name"].getDebugName(1) == "Torn"
    assert main(["hand", "--sample", str(picture), "ABBA", "-o", str(tmp_path / "few.ttf")]) == 1
    with pytest.raises(SystemExit):
        main(["hand", "--sample", str(tmp_path / "none.png"), TEXT, "-o", str(tmp_path / "x.ttf")])


def test_both_files_of_weights_say_the_same():
    torch = pytest.importorskip("torch")
    from manga_hand_font.hand import drawn as by_onnx
    from manga_hand_font.hand import plain
    from manga_hand_font.net import drawn as by_torch

    seen = [(draw(char, NIBS["brush"], 0.2, 72)[:128, :128].astype(np.float32) / 255, plain(char) / 255) for char in "HOW"]
    seen = [(np.pad(picture, ((0, 128 - len(picture)), (0, 128 - picture.shape[1]))), theirs.astype(np.float32))
            for picture, theirs in seen]
    asked = np.stack([plain(char) for char in "ЖЯ"]).astype(np.float32) / 255
    with torch.inference_mode():
        assert np.abs(by_onnx(seen, asked) - by_torch(seen, asked)).max() < 0.02  # pixels; on a graphics card too
    assert baseline(10) > 0
