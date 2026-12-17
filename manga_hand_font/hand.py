"""A font in the hand of some lettering: its letters are cut out of the samples, and a net draws the rest alike.

The net sees up to 20 letters of the hand, each beside the same letter by an even pen, and draws every other
letter, Cyrillic included, as distances to its edge. The distances between letters and words are measured on the
samples too.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from .letters import CHARS, MAX_LETTERS, Shape, coverage, find, fitted, looks, shape, unlike
from .pens import write_font
from .strokes import LETTERS, NIBS, baseline, draw

WEIGHTS = Path(__file__).resolve().parent / "weights" / "hand.onnx"
SIDE, CAPS, FOOT = 128, 72, 100     # a letter's picture, its cap height and the row it stands on, in pixels
REACH = 8.0                         # pixels from the edge at which the net's distances are cut off
_AT_ONCE = 24                       # letters drawn at a time
_FLAT = set("ABDEFHIKLMNPRTVWXYZ")  # capitals that are exactly as high as the cap height
_CAPITALS = 0.85                    # share of capitals in a text that is lettered in them, though read with mistakes
ENOUGH = 8                          # different letters a font is made from, at least
LARGE = 70                          # cap height in pixels of lettering seen so well that fewer letters will do
_FEW = 6                            # so many
_NEARER = 0.8                       # how much nearer its colour must be to the fill's than to any other
_SHOWN = 20                         # letters the net is shown at once, at most
_TALL = 800                         # capitals in font units
_UNITS = _TALL / CAPS               # of the font, in a pixel of a picture
_APART = 0.01                       # white every letter keeps on either side at least, in cap heights
_DOTS = 0.45                        # cap heights from one dot of an ellipsis to the next
_FINER = 5                          # times an outline is traced finer than the net draws
_SMOOTH, _EXACT = 1.6, 0.4          # of the finer pixels: how much an outline is smoothed and may stray
_CRUMB = 0.4                        # of the full stop's area: a smaller piece of a letter is dirt
_PEN = 0.06 * CAPS                  # half a stroke of the plain letters
_UNTAUGHT = "’‘”“„[]–~+=%#&№"         # signs the net never saw in training: it would draw blots
_DEEP = 0.22 * CAPS                 # white beside a letter that still counts as a part of the gap


@dataclass(frozen=True)
class Sample:
    """A picture of some lettering and what it says."""

    image: np.ndarray                   # RGB or grey, 8 bits: the text alone, without much else around it
    text: str                           # its words, in capitals as they are lettered
    mask: np.ndarray | None = None      # True where the letters are, when that is known; else they are found by colour


@dataclass(frozen=True)
class HandFont:
    path: Path
    family: str
    seen: str       # the letters taken from the samples


class NotEnough(ValueError):
    """The samples show too few letters of the hand to draw the rest from."""


@dataclass
class _Text:
    """What one sample shows of its hand."""

    letters: list[tuple[str, np.ndarray, Shape]]        # capital, its picture (0 to 1), its shape
    gaps: list[tuple[str, str, float]]                  # neighbours and the space between them, in cap heights
    spaces: list[tuple[str, str, float]]                # the same over a space between words
    caps: float = 0.0                                   # cap height on the page, in pixels


@dataclass
class _Hand:
    found: list[_Text] = field(default_factory=list)

    def letters(self) -> dict[str, list[tuple[np.ndarray, Shape]]]:
        every: dict[str, list] = {}
        for text in self.found:
            for char, picture, outline in text.letters:
                every.setdefault(char, []).append((picture, outline))
        return every


def hand_font(samples: Sequence[Sample], path: str | Path, family: str | None = None) -> HandFont:
    """Write a TrueType font in the hand of the samples' lettering, which must be one hand.

    Raises ``NotEnough`` when the samples show fewer than 8 different letters (6 of large lettering).
    """
    hand = _Hand([text for sample in samples if (text := read(sample)) is not None])
    seen = "".join(sorted(hand.letters()))
    if not hand.found or len(seen) < (_FEW if max(text.caps for text in hand.found) >= LARGE else ENOUGH):
        raise NotEnough(f"Letters found: {seen or 'none'}. A font needs {ENOUGH} different ones at least.")
    letters, digest = _alphabet(), sha256(b"2")
    answers = []
    for seed in (1, 2):     # small letters are drawn by other letters of the hand, so that a word's letters differ
        shown = _shown(hand, seed)
        for char, picture in shown:
            digest.update(char.encode() + (picture * 255).astype(np.uint8).tobytes())
        far = drawn([(picture, letters[char]) for char, picture in shown], np.stack(list(letters.values())))
        answers.append(_signs(hand, _stick(hand, _clean(dict(zip(letters, far))))))
    family = family or f"Hand {digest.hexdigest()[:8]}"
    path = Path(path)
    _build(hand, *answers, path, family)
    return HandFont(path, family, seen)


def read(sample: Sample) -> _Text | None:
    """The letters of a sample in capitals; None when they cannot be told apart."""
    image, text = _rgb(sample.image), sample.text
    letters = [char for char in text if char.isalpha()]
    if not letters or sum(char == char.upper() for char in letters) < _CAPITALS * len(letters):
        return None
    text = "".join(char.upper() if len(char.upper()) == 1 else char for char in text)     # the rest were misread
    high = image.shape[0]
    if sample.mask is None:
        image = fitted(image, text)
        mask = None
    else:
        mask = np.asarray(sample.mask, bool)
        image = np.repeat(cv2.GaussianBlur(np.where(mask, 0, 255).astype(np.uint8), (0, 0), 0.7)[..., None], 3, axis=2)
    found = find(image, text, looks(), mask)
    places = [at for at, char in enumerate(text) if char in CHARS][:MAX_LETTERS]
    tall = [one.mask.shape[0] for one in found if one.char in _FLAT]
    if len(found) < max(3, 0.6 * len(places)) or not tall:
        return None
    caps = float(np.median(tall))
    result = _Text([], [], [], caps / image.shape[0] * high)
    for one in found:
        if not one.char.isalpha() or not 0.8 < one.mask.shape[0] / caps < 1.25 or _pronoun(text, places[one.index]):
            continue
        cover = coverage(image, one.mask, one.at, pad=max(2, round(caps / 12)))
        picture = _placed(cover, CAPS / caps, hangs=one.char == "Q") if cover is not None else None
        if picture is not None and (outline := shape(cv2.compare(picture, 0.5, cv2.CMP_GT))) is not None:
            result.letters.append((one.char, picture, outline))
    for one, other in zip(found, found[1:]):
        space = (other.at[1] - one.at[1] - one.mask.shape[1]) / caps
        level = abs(other.at[0] + other.mask.shape[0] - one.at[0] - one.mask.shape[0]) < 0.3 * caps
        if other.index != one.index + 1 or not level or not -0.4 < space < 1.5:
            continue
        between = text[places[one.index] + 1:places[other.index]]
        if not between:
            result.gaps.append((one.char, other.char, space))
        elif between == " ":
            result.spaces.append((one.char, other.char, space))
    return result if result.letters else None


def filled(image: np.ndarray, fill: tuple, others: Sequence[tuple]) -> np.ndarray:
    """A mask for ``Sample``: where the picture has the colour ``fill`` rather than one of the ``others``, such as
    the letters' outline and the paper. Large outlined letters drawn close together are told apart so."""
    soft = cv2.GaussianBlur(np.ascontiguousarray(_rgb(image)), (0, 0), 0.7).astype(np.float32)
    far = [np.linalg.norm(soft - np.float32(colour), axis=2) for colour in (fill, *others)]
    ink = (far[0] < _NEARER * np.min(far[1:], axis=0)).astype(np.uint8)
    return cv2.medianBlur(ink, 5) > 0


def _rgb(image: np.ndarray) -> np.ndarray:
    if image.dtype != np.uint8:
        raise ValueError("The picture must have 8 bits a channel")
    if image.ndim == 2:
        image = image[..., None]
    return np.ascontiguousarray(np.repeat(image[..., :1], 3, axis=2) if image.shape[2] < 3 else image[..., :3])


def _placed(cover: np.ndarray, scale: float, hangs: bool = False) -> np.ndarray | None:
    """The letter enlarged to the usual cap height, in the middle of its picture and on the line."""
    ways = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    large = cv2.resize(cover, None, fx=scale, fy=scale, interpolation=ways)
    rows, columns = np.flatnonzero(large.max(1) > 0.5), np.flatnonzero(large.max(0) > 0.5)
    if not rows.size or not columns.size or columns[-1] - columns[0] > SIDE - 6 or rows[-1] - rows[0] > 1.35 * CAPS:
        return None
    down = FOOT - CAPS - rows[0] if hangs else FOOT - 1 - rows[-1]
    matrix = np.float32([[1, 0, SIDE / 2 - (columns[0] + columns[-1] + 1) / 2], [0, 1, down]])
    return np.clip(cv2.warpAffine(large, matrix, (SIDE, SIDE)), 0, 1)


def _pronoun(text: str, at: int) -> bool:
    """Whether it is the word I (or I'm): comics letter it with bars, unlike the I inside words, which is what
    other languages need."""
    return text[at] == "I" and not text[at - 1:at].isalpha() and not text[at + 1:at + 2].isalpha()


def _shown(hand: _Hand, seed: int = 1) -> list[tuple[str, np.ndarray]]:
    """Letters for the net: the most usual ones of each kind, and second ones while there are few kinds."""
    rng, ranked = np.random.default_rng(seed), {}
    for char, seen in hand.letters().items():
        middle = Shape(np.median([one.pixels for _picture, one in seen], axis=0), float(np.median([one.wide for _p, one in seen])))
        ranked[char] = [picture for picture, _one in sorted(seen, key=lambda item: unlike(item[1], middle))]
    chars = list(ranked)
    rng.shuffle(chars)
    found = [(char, ranked[char][0]) for char in chars]
    for place in range(1, 3):
        found += [(char, ranked[char][place]) for char in chars if len(ranked[char]) > 2 * place and len(found) < _SHOWN]
    return found[:max(_SHOWN, 1)]


# --- the net and its letters

def plain(char: str) -> np.ndarray:
    """The letter by an even pen, on the line and in the middle of its picture (0 to 255)."""
    large = 4 * CAPS
    ink = draw(char, replace(NIBS["comic"], wobble=0, uneven=0, rise=0, flat=0), 0.12, large)
    columns = np.flatnonzero(ink.max(0))
    ink = cv2.resize(ink[:, columns[0]:columns[-1] + 1], None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)[:, :SIDE]
    image, top = np.zeros((SIDE, SIDE), np.uint8), round(FOOT - baseline(large) / 4)
    rows, left = slice(max(0, top), min(SIDE, top + len(ink))), (SIDE - ink.shape[1]) // 2
    image[rows, left:left + ink.shape[1]] = ink[rows.start - top:rows.stop - top]
    return image


@lru_cache(maxsize=1)
def _alphabet() -> dict[str, np.ndarray]:
    return {char: plain(char).astype(np.float32) / 255 for char in LETTERS}


@lru_cache(maxsize=1)
def _session():
    import onnxruntime

    return onnxruntime.InferenceSession(str(WEIGHTS), providers=["CPUExecutionProvider"])


def drawn(seen: list[tuple[np.ndarray, np.ndarray]], plain: np.ndarray) -> np.ndarray:
    """Every letter of ``plain`` (count, 128, 128) in the hand of the letters ``seen``, each given with its plain
    one, all 0 to 1. The answer: pixels to the edge, above 0 inside the letter."""
    letters, theirs = (np.stack(part).astype(np.float32)[None] for part in zip(*seen))
    told = [_session().run(None, {"letters": letters, "their_plain": theirs,
                                  "plain": np.ascontiguousarray(plain[at:at + _AT_ONCE], np.float32)[None]})[0][0]
            for at in range(0, len(plain), _AT_ONCE)]
    return np.concatenate(told) * REACH


def _stick(hand: _Hand, drawn: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """I as a mere stroke, the left stem of H, unless the hand has feet or is seen to put bars on it: comic fonts give
    a capital I bars, so the net does too, and in other languages that letter is inside words."""
    seen = [np.ptp(np.flatnonzero((picture > 0.5).any(0))) for char, picture, _one in _letters(hand) if char == "I"]
    lean = _lean_of(hand)
    if len(seen) >= 3 and np.median(seen) > (0.4 + lean) * CAPS:
        return drawn
    far, across = drawn["H"], np.arange(SIDE)
    rows = np.flatnonzero((far > 0).any(1))
    if len(rows) < CAPS / 2:
        return drawn
    first = (far[rows] > 0).argmax(1)
    long = np.array([np.argmax(np.append(far[row, at:], -1) <= 0) for row, at in zip(rows, first)])
    stem = float(np.median(long))
    middle = np.median(first) + lean * (np.median(rows) - rows)
    bar = np.convolve(long > 1.2 * stem, np.ones(9), "same") > 0    # with the corners it makes
    free = ~bar & (np.abs(first - middle) < stem)    # without the bar, and not where only the right stem is
    if free.sum() < CAPS / 3 or long[rows >= FOOT - 5].max(initial=0) > 1.5 * stem:
        return drawn                # feet
    right = np.interp(np.arange(SIDE), rows[free], (first + long)[free] - 0.5)
    stroke = np.minimum(far, right[:, None] - across).astype(np.float32)
    inked = np.flatnonzero((stroke > 0).any(0))
    stroke = np.roll(stroke, SIDE // 2 - (inked[0] + inked[-1] + 1) // 2, axis=1)
    drawn = drawn | {char: stroke for char in "IІ" if char in drawn}
    if "Ї" in drawn:                # with the net's dots over it
        top = FOOT - CAPS - 3
        drawn["Ї"] = np.vstack([np.maximum(drawn["Ї"][:top], stroke[:top]), stroke[top:]])
    return drawn


def _clean(drawn: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Without the specks the net leaves beside a letter: pieces much smaller than the hand's full stop."""
    least = _CRUMB * (drawn["."] > 0).sum()
    clean = {}
    for char, far in drawn.items():
        count, labels, stats, _centres = cv2.connectedComponentsWithStats((far > 0).astype(np.uint8))
        sizes = stats[:, cv2.CC_STAT_AREA]
        specks = [at for at in range(1, count) if sizes[at] < min(least, sizes[1:].max())]
        clean[char] = np.where(np.isin(labels, specks), -1, far).astype(np.float32) if specks else far
    return clean


def _signs(hand: _Hand, drawn: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The signs the net was not taught, by the even pen: as thick and as leaning as the hand."""
    inked = drawn["H"] > 0
    inked = inked[inked.any(1)]
    if not len(inked):
        return drawn
    stems = [np.argmin(np.append(row[row.argmax():], False)) for row in inked]     # the left one, row by row
    lean, middle = _lean_of(hand), FOOT - CAPS / 2
    half = float(np.median(stems)) / 2 / np.hypot(1, lean)
    matrix = np.float32([[1, -lean, lean * middle], [0, 1, 0]])

    def parts(far: np.ndarray) -> int:
        return len(cv2.findContours((far > 0).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0])

    signs = {}
    for char in _UNTAUGHT:
        ink = (_alphabet()[char] > 0.5).astype(np.uint8)
        far = cv2.distanceTransform(ink, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - ink, cv2.DIST_L2, 5)
        far += np.where(ink > 0, -0.5, 0.5)
        own, grown = parts(far), half - _PEN
        while grown > 0 and parts(far + grown) != own:    # two strokes of a bold sign must not run together
            grown -= 0.5
        signs[char] = cv2.warpAffine((far + grown).astype(np.float32), matrix, (SIDE, SIDE), borderValue=-float(SIDE))
    return drawn | signs


def _letters(hand: _Hand):
    return (letter for text in hand.found for letter in text.letters)


# --- from distances to a font

def _outlines(far: np.ndarray) -> list[np.ndarray]:
    """Closed outlines in font units: the letter's own clockwise, holes the other way."""
    large = cv2.resize(far.astype(np.float32), None, fx=_FINER, fy=_FINER, interpolation=cv2.INTER_CUBIC)
    found, _tree = cv2.findContours((large > 0).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    reach = int(4 * _SMOOTH)
    window = np.exp(-0.5 * (np.arange(-reach, reach + 1) / _SMOOTH) ** 2)
    window /= window.sum()
    result = []
    for contour in found:
        points = contour[:, 0].astype(np.float32)
        if len(points) < 8 * _FINER or cv2.contourArea(contour) < (2.5 * _FINER) ** 2:
            continue  # a speck
        around = np.vstack([points[-reach:], points, points[:reach]])
        points = np.column_stack([np.convolve(around[:, axis], window, "valid") for axis in (0, 1)]).astype(np.float32)
        points = cv2.approxPolyDP(points[:, None], _EXACT, True)[:, 0]
        points = np.column_stack([points[:, 0] + 0.5, FOOT * _FINER - points[:, 1] - 0.5]) * (_UNITS / _FINER)
        result.append(np.rint(points).astype(int))
    return result


def _lean_of(hand: _Hand) -> float:
    """How far the hand's upright strokes lean to the right, a share of the height: upright ones stand over
    each other, which makes the columns of the letters differ the most."""
    pictures = [picture for char, picture in _shown(hand) if char in "HIEFLNTUDRBPKM"] or [picture for _c, picture in _shown(hand)]
    rows = np.arange(SIDE, dtype=np.float32)

    def sharp(lean: float) -> float:
        matrix = np.float32([[1, lean, -lean * FOOT], [0, 1, 0]])
        return sum(float((cv2.warpAffine(picture.astype(np.float32), matrix, (SIDE, len(rows))).sum(0) ** 2).sum()) for picture in pictures)

    leans = np.arange(-0.06, 0.48, 0.03)
    best = float(leans[int(np.argmax([sharp(float(lean)) for lean in leans]))])
    return best if best >= 0.09 else 0.0


@dataclass(frozen=True)
class _Edges:
    """A letter's sides as if it stood upright, in cap heights from its picture's middle at the line."""

    left: float
    right: float
    white: tuple[float, float]      # what it leaves inside its box: A's neighbours may come closer than H's
    box: tuple[float, float]        # its sides as it is


def _edges(far: np.ndarray, lean: float) -> _Edges:
    ink = far > 0
    columns, rows = np.flatnonzero(ink.any(0)), np.flatnonzero(ink.any(1))
    shift = lean * (FOOT - 0.5 - rows)
    first, last = ink[rows].argmax(1) - shift, ink.shape[1] - ink[rows][:, ::-1].argmax(1) - shift
    left, right = float(first.min()), float(last.max())
    body = (rows >= FOOT - CAPS) & (rows < FOOT)
    white = tuple(float(np.minimum(side[body], _DEEP).mean()) / CAPS if body.any() else 0.0 for side in (first - left, right - last))
    return _Edges((left - SIDE / 2) / CAPS, (right - SIDE / 2) / CAPS, white,
                  ((columns[0] - SIDE / 2) / CAPS, (columns[-1] + 1 - SIDE / 2) / CAPS))


def _spacing(hand: _Hand, letters: dict[str, _Edges]) -> tuple[float, float, float]:
    """(gap, how much of a letter's own white counts in it, space between words), as the samples have them."""
    def upright(pairs):
        for a, b, space in pairs:
            if a in letters and b in letters:
                one, other = letters[a], letters[b]
                yield one.white[1] + other.white[0], space + other.left - other.box[0] - one.right + one.box[1]

    pairs = [pair for text in hand.found for pair in upright(text.gaps)]
    gap, part = 0.2, 0.6
    if len(pairs) >= 4:
        white, seen = np.array(pairs).T
        spread = float(((white - white.mean()) ** 2).sum())
        if spread > 0 and len(pairs) >= 12:
            part = float(np.clip(-((white - white.mean()) * (seen - np.median(seen))).sum() / spread, 0.2, 1.0))
        gap = float(np.median(seen + part * white))
    wide = [space + part * white - gap for text in hand.found for white, space in upright(text.spaces)]
    return gap, part, float(np.clip(np.median(wide), 0.15, 0.8)) if len(wide) >= 5 else 0.32


def _build(hand: _Hand, drawn: dict[str, np.ndarray], second: dict[str, np.ndarray], path: Path, family: str) -> None:
    """Write the font. ``drawn``: distances for every character; ``second``: the same drawn once more, for small letters."""
    lean = _lean_of(hand)
    edges = {char: _edges(far, lean) for char, far in drawn.items() if (far > 0).any()}
    gap, part, space = _spacing(hand, edges)
    usual = float(np.median([side for char, one in edges.items() if char.isalpha() for side in one.white]))
    letters = {}

    def add(char: str, far: np.ndarray) -> None:
        traced = _outlines(far) if (far > 0).any() else []
        if not traced:
            return
        one = _edges(far, lean)
        white = one.white if char.isalnum() else (usual, usual)     # a mark is low or high: nothing comes closer to it
        before = max(_APART, gap / 2 - part * white[0]) + one.box[0] - one.left
        after = max(_APART, gap / 2 - part * white[1]) + one.right - one.box[1]
        letters[char] = traced, round(before * _TALL), round(after * _TALL)

    for char, far in drawn.items():
        add(char, far)
        small = char.lower()
        if small != char and len(small) == 1:
            add(small, second.get(char, far))
    if "." in letters:      # in lettering the dots of an ellipsis stand apart
        dot, before, after = letters["."]
        white = round(_DOTS * _TALL) - int(np.ptp(np.vstack(dot)[:, 0]))
        letters["."] = dot, white // 2, white - white // 2
        if white <= before + after:
            letters["."] = dot, before, after
        pitch = int(np.ptp(np.vstack(dot)[:, 0])) + sum(letters["."][1:])
        letters["…"] = [outline + [place * pitch, 0] for place in range(3) for outline in dot], *letters["."][1:]
    write_font(path, family, letters, round(space * _TALL))
