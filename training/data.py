"""Letters of many fonts as pictures of one size, to teach the net on.

    python -m training.data training/fonts.json fonts out

``fonts.json`` lists the files: [kind, family, category, path, size, sha]; ``fonts`` holds them. The
fonts are Google's, under the OFL, the Apache or the Ubuntu licence; ``out`` gets pictures only.
"""

from __future__ import annotations

import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from manga_hand_font.hand import CAPS, FOOT, SIDE

LATIN = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
UKRAINIAN = "АБВГҐДЕЄЖЗИІЇЙКЛМНОПРСТУФХЦЧШЩЬЮЯ"
CHARS = LATIN + UKRAINIAN + "ЁЪЫЭ" + "0123456789" + "!?.,-:;…'\"()«»/—*"
_GRID = re.compile("pixel|pressstart|handjet|tiny5|silkscreen|vt323|dotgothic|micro5|jersey|jacquard|workbench|sixtyfour"
                   "|doto|geo-|bungee(hairline|inline|outline|shade|spice|tint)|monoton|nabla|honk|foldit", re.I)
_PLAIN = "HITLEMNCUS"                 # letters that are one piece with no holes, unless the font is hollow or textured


def group_of(family: str) -> str:
    """Fonts drawn over the same letters share the first word of their names, if anything."""
    words = family.lower().split()
    return words[0] if len(words[0]) > 2 or len(words) == 1 else " ".join(words[:2])


def _faces(path: Path) -> list[ImageFont.FreeTypeFont]:
    """The font with capitals ``CAPS`` pixels high: light, middle and heavy when one file holds its weights."""
    font = ImageFont.truetype(str(path), 200)
    try:
        axes = font.get_variation_axes()
    except OSError:
        axes = []
    names = [axis["name"].decode() if isinstance(axis["name"], bytes) else axis["name"] for axis in axes]
    usual = [axis["default"] for axis in axes]
    looks = [usual]
    if "Weight" in names:
        at = names.index("Weight")
        low, high = axes[at]["minimum"], axes[at]["maximum"]
        looks = [[*usual[:at], weight, *usual[at + 1:]] for weight in sorted({low, (low + high) // 2, high})]
    found = []
    for look in looks:
        if look:
            font.set_variation_by_axes(look)
        top = -font.getbbox("H", anchor="ls")[1]
        if top < 20:
            continue
        face = ImageFont.truetype(str(path), 200 * CAPS / top)  # font_variant() would forget the weight
        if look:
            face.set_variation_by_axes(look)
        found.append(face)
    return found


def _known(path: Path) -> set[str]:
    from fontTools.ttLib import TTFont

    with TTFont(path, lazy=True) as font:
        return {char for char in CHARS if ord(char) in (font.getBestCmap() or {})}


def picture(font: ImageFont.FreeTypeFont, char: str) -> np.ndarray | None:
    """The letter in the middle of its picture, on the line; None for no letter, or one too large for it."""
    left, top, right, bottom = font.getbbox(char, anchor="ls")
    if right - left < 2 or bottom - top < 2 or right - left > SIDE - 4 or top < 2 - FOOT or bottom > SIDE - 2 - FOOT:
        return None
    image = Image.new("L", (SIDE, SIDE))
    ImageDraw.Draw(image).text(((SIDE - right + left) / 2 - left, FOOT), char, font=font, fill=255, anchor="ls")
    pixels = np.asarray(image)
    return pixels if pixels.max() > 127 else None


def _hollow(pictures: dict[str, np.ndarray]) -> bool:
    bad = 0
    for char in _PLAIN:
        if char in pictures:
            ink = cv2.compare(pictures[char], 127, cv2.CMP_GT)
            bad += cv2.connectedComponents(ink)[0] > 2 or cv2.connectedComponents(255 - ink, connectivity=4)[0] > 2
    return bad >= 3


def read(task: tuple) -> list[tuple]:
    folder, (kind, family, category, path, _size, _sha) = task
    if _GRID.search(path):
        return []
    file = Path(folder) / path.replace("/", "__")
    try:
        known, found = _known(file), []
        if not set(LATIN) <= known:
            return []
        for number, font in enumerate(_faces(file)):
            pictures = {char: image for char in known if (image := picture(font, char)) is not None}
            if len(set(LATIN) & set(pictures)) < 24 or _hollow(pictures):
                continue
            found.append((f"{path}#{number}", family, category, pictures))
        return found
    except Exception as error:  # one bad file must not stop the rest
        print("skipped", path, repr(error)[:100], file=sys.stderr)
        return []


def main(pick: str, folder: str, out: str) -> None:
    tasks = [(folder, row) for row in json.loads(Path(pick).read_text("utf-8"))]
    target, about = Path(out), []
    target.mkdir(parents=True, exist_ok=True)
    with Pool(14) as pool, (target / "letters.bin").open("wb") as file, (target / "there.bin").open("wb") as there:
        for faces in pool.imap(read, tasks, chunksize=4):
            for name, family, category, pictures in faces:
                file.write(np.stack([pictures.get(char, np.zeros((SIDE, SIDE), np.uint8)) for char in CHARS]).tobytes())
                there.write(np.array([char in pictures for char in CHARS], np.uint8).tobytes())
                about.append({"name": name, "family": family, "category": category, "group": group_of(family),
                              "ukrainian": sum(char in pictures for char in UKRAINIAN)})
    (target / "about.json").write_text(json.dumps({"chars": CHARS, "faces": about}, ensure_ascii=False), "utf-8")
    whole = [face for face in about if face["ukrainian"] >= 31]
    print(len(about), "faces of", len({face["family"] for face in about}), "families;", len(whole), "with Ukrainian, of",
          len({face["family"] for face in whole}), "families in", len({face["group"] for face in whole}), "groups")


if __name__ == "__main__":
    main(*sys.argv[1:])
