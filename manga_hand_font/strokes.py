"""Letters as strokes of a pen, for fonts that look lettered by hand.

Each letter is a few strokes of a pen's centre line; a pen of some weight, evenness and nib draws
them. Cap height is 1, the baseline is 0 and y grows up. A stroke is a list of points: plain points
are joined by straight lines, "~" by a curve, "@" by a closed curve, and a single point is a dot.

Thread: any
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

_STEM = ".05,1 .05,0"  # downwards, as a hand draws: a brush runs out at the foot
_O = "@.33,1 .1,.84 .03,.5 .1,.16 .33,0 .56,.16 .63,.5 .56,.84"
_C = "~.59,.82 .46,.97 .27,1 .09,.82 .03,.5 .09,.18 .27,0 .47,.03 .61,.19"
_P = "~.05,1 .38,.98 .56,.76 .42,.51 .05,.46"
_LOW = "~.05,.56 .4,.54 .57,.28 .42,.04 .05,0"
_BREVE = "~.17,1.27 .31,1.17 .46,1.27"
_DOTS = (".13,1.22", ".43,1.22")
_THREE = ("~.04,.85 .2,.99 .4,.96 .5,.77 .4,.57 .2,.52", "~.2,.52 .44,.49 .56,.27 .43,.04 .21,0 .02,.15")
_U = (".02,1 .31,.4", ".58,1 .28,.32 .08,0")
_I = (".05,1 .05,0 .58,1 .58,0",)
_SHA = (".05,1 .05,0 .8,0 .8,1", ".42,1 .42,0")

LETTERS: dict[str, tuple[str, ...]] = {
    "A": ("0,0 .34,1 .68,0", ".13,.33 .56,.33"),
    "B": (_STEM, "~.05,1 .36,.98 .5,.78 .36,.57 .05,.53", "~.05,.53 .42,.51 .58,.27 .42,.03 .05,0"),
    "C": (_C,),
    "D": (_STEM, "~.05,1 .34,.95 .57,.73 .62,.46 .51,.18 .3,.03 .05,0"),
    "E": (_STEM, ".05,1 .5,1", ".05,.52 .43,.52", ".05,0 .53,0"),
    "F": (_STEM, ".05,1 .52,1", ".05,.52 .44,.52"),
    "G": (_C, ".35,.46 .62,.46 .62,.08"),
    "H": (_STEM, ".58,1 .58,0", ".05,.5 .58,.5"),
    "I": (_STEM,),
    "J": ("~.4,1 .41,.65 .4,.3 .32,.05 .17,0 .02,.16",),
    "K": (_STEM, ".55,1 .07,.44", ".2,.58 .59,0"),
    "L": (".05,1 .05,0 .52,0",),
    "M": (".03,0 .1,1 .4,.32 .7,1 .77,0",),
    "N": (".05,0 .05,1 .58,0 .58,1",),
    "O": (_O,),
    "P": (_STEM, _P),
    "Q": (_O, ".4,.26 .68,-.06"),
    "R": (_STEM, _P, ".26,.47 .59,0"),
    "S": ("~.55,.84 .41,.98 .2,.98 .06,.8 .13,.61 .33,.51 .53,.38 .57,.2 .44,.02 .22,0 .03,.15",),
    "T": ("0,1 .62,1", ".31,1 .31,0"),
    "U": ("~.04,1 .04,.6 .07,.22 .3,0 .53,.22 .56,.6 .56,1",),
    "V": ("0,1 .32,0 .64,1",),
    "W": ("0,1 .2,0 .42,.72 .64,0 .84,1",),
    "X": ("0,0 .58,1", ".02,1 .6,0"),
    "Y": ("0,1 .3,.48", ".6,1 .3,.48 .3,0"),
    "Z": (".02,1 .54,1 0,0 .57,0",),
    "Б": (_STEM, ".05,1 .5,1", _LOW),
    "Г": (".05,0 .05,1 .52,1",),
    "Ґ": (".05,0 .05,1 .47,1 .5,1.2",),
    "Д": (".1,0 .21,.45 .27,1 .6,1 .6,0", "0,-.17 0,0 .73,0 .73,-.17"),
    "Є": (_C, ".05,.52 .42,.52"),
    "Ё": (_STEM, ".05,1 .5,1", ".05,.52 .43,.52", ".05,0 .53,0", *_DOTS),
    "Ж": (".42,1 .42,0", ".04,1 .38,.51 0,0", ".8,1 .46,.51 .84,0"),
    "З": _THREE,
    "И": _I,
    "Й": (*_I, _BREVE),
    "Ї": (".2,1 .2,0", ".05,1.22", ".35,1.22"),
    "Л": ("0,0 .14,.35 .24,1 .58,1 .58,0",),
    "П": (".05,0 .05,1 .58,1 .58,0",),
    "У": _U,
    "Ў": (*_U, _BREVE),
    "Ф": ("@.4,.86 .12,.77 .03,.53 .12,.3 .4,.2 .68,.3 .77,.53 .68,.77", ".4,1.04 .4,-.04"),
    "Ц": (".05,1 .05,0 .57,0 .57,1", ".57,0 .7,0 .7,-.18"),
    "Ч": ("~.04,1 .06,.68 .2,.49 .54,.52", ".55,1 .55,0"),
    "Ш": _SHA,
    "Щ": (*_SHA, ".8,0 .93,0 .93,-.18"),
    "Ъ": ("0,1 .2,1 .2,0", "~.2,.56 .55,.54 .72,.28 .57,.04 .2,0"),
    "Ы": (_STEM, "~.05,.56 .33,.54 .47,.28 .35,.04 .05,0", ".73,1 .73,0"),
    "Ь": (_STEM, _LOW),
    "Э": ("~.04,.82 .17,.97 .36,1 .54,.82 .6,.5 .54,.18 .36,0 .16,.03 .02,.19", ".21,.52 .58,.52"),
    "Ю": (_STEM, ".05,.5 .26,.5", "@.55,1 .33,.84 .27,.5 .33,.16 .55,0 .77,.16 .83,.5 .77,.84"),
    "Я": (".56,1 .56,0", "~.56,1 .22,.98 .05,.75 .2,.51 .56,.47", ".32,.48 .02,0"),
    "0": ("@.3,1 .1,.84 .04,.5 .1,.16 .3,0 .5,.16 .56,.5 .5,.84",),
    "1": (".04,.78 .24,1 .24,0",),
    "2": ("~.04,.78 .16,.97 .36,.97 .49,.78 .42,.55 .22,.28 .03,0", ".03,0 .52,0"),
    "3": _THREE,
    "4": (".42,0 .42,1 0,.3 .56,.3",),
    "5": (".48,1 .1,1 .07,.56", "~.07,.56 .3,.63 .5,.5 .55,.28 .42,.05 .2,0 .02,.12"),
    "6": ("~.47,.95 .25,.85 .08,.55 .05,.28 .15,.04 .32,0 .5,.13 .52,.36 .38,.55 .2,.52 .07,.34",),
    "7": ("0,1 .52,1 .17,0",),
    "8": ("@.3,.53 .1,.68 .1,.88 .3,1 .5,.88 .5,.68 .3,.53 .06,.34 .07,.12 .3,0 .53,.12 .54,.34",),
    "9": ("~.1,.05 .3,.13 .48,.42 .52,.72 .42,.96 .25,1 .07,.87 .05,.64 .19,.45 .37,.48 .5,.66",),
    "!": (".05,1 .05,.32", ".05,.02"),
    "?": ("~.03,.8 .15,.97 .35,.97 .48,.78 .4,.58 .24,.44 .23,.3", ".23,.02"),
    ".": (".05,.02",),
    ",": (".1,.05 .02,-.16",),
    ":": (".05,.02", ".05,.5"),
    ";": (".1,.05 .02,-.16", ".09,.5"),
    "…": (".05,.02", ".33,.02", ".61,.02"),
    "'": (".05,1.02 .04,.74",),
    "’": (".09,1.02 .03,.76",),
    "‘": (".03,1.02 .09,.76",),
    "\"": (".05,1.02 .04,.74", ".25,1.02 .24,.74"),
    "”": (".09,1.02 .03,.76", ".29,1.02 .23,.76"),
    "“": (".03,1.02 .09,.76", ".23,1.02 .29,.76"),
    "„": (".1,.05 .02,-.16", ".3,.05 .22,-.16"),
    "«": (".2,.72 .02,.46 .2,.2", ".44,.72 .26,.46 .44,.2"),
    "»": (".02,.72 .2,.46 .02,.2", ".26,.72 .44,.46 .26,.2"),
    "(": ("~.2,1.08 .07,.8 .02,.46 .07,.12 .2,-.16",),
    ")": ("~.02,1.08 .15,.8 .2,.46 .15,.12 .02,-.16",),
    "[": (".22,1.06 .04,1.06 .04,-.12 .22,-.12",),
    "]": (".02,1.06 .2,1.06 .2,-.12 .02,-.12",),
    "-": ("0,.45 .32,.45",),
    "–": ("0,.45 .52,.45",),
    "—": ("0,.45 .85,.45",),
    "~": ("~0,.42 .14,.56 .3,.46 .46,.36 .6,.5",),
    "/": ("0,-.06 .42,1.06",),
    "+": (".25,.2 .25,.74", "0,.47 .5,.47"),
    "=": ("0,.6 .48,.6", "0,.32 .48,.32"),
    "*": (".2,1 .2,.56", ".02,.89 .38,.67", ".38,.89 .02,.67"),
    "%": ("@.14,.98 .02,.8 .14,.62 .26,.8", "@.6,.38 .48,.2 .6,.02 .72,.2", ".64,1 .1,0"),
    "#": (".2,.95 .1,.05", ".46,.95 .36,.05", ".04,.66 .56,.66", "0,.33 .52,.33"),
    "&": ("~.62,0 .4,.28 .15,.62 .12,.85 .26,1 .4,.86 .32,.64 .08,.42 .03,.2 .18,0 .38,.04 .58,.36",),
    "№": (".05,0 .05,1 .5,0 .5,1", "@.8,.72 .68,.53 .8,.34 .92,.53", ".68,.14 .92,.14"),
}
LETTERS |= {new: LETTERS[old] for new, old in zip("АВЕІКМНОРСТХ", "ABEIKMHOPCTX")}


@dataclass(frozen=True)
class Nib:
    """How a pen draws. Sizes are shares of the cap height, ``ends`` of the stroke's own width."""

    wobble: float                     # how far the hand strays from the letter
    uneven: float                     # how much the stroke's width changes along it
    ends: tuple[float, float] = (1, 1)  # width where a stroke starts and where it ends
    tail: float = 0.4                 # share of the stroke over which it runs out
    flat: float = 0                   # 0 a round nib, towards 1 a flat one held at an angle
    width: float = 1                  # letters wider or narrower than usual
    round: float = 1                  # and round ones more so
    rise: float = 0                   # how far bars climb to the right
    gap: float = 0.15                 # between letters
    space: float = 0.457              # between words
    turn: float = 0                   # degrees a letter may lean
    bounce: float = 0                 # how far a letter may leave the line
    rough: float = 0                  # how torn the edges are, as a dry brush leaves them
    reach: float = 0                  # how far upright strokes may run past the letter's top and foot
    lean: float = 0                   # how far letters lean to the right, whatever the text's slant
    clear: float = 0                  # least light between two stems: narrow heavy letters get wider for it


NIBS = {
    "stick": Nib(wobble=0.012, uneven=0.06, width=1.06, round=1.1, rise=0.015, turn=1, bounce=0.008),
    "comic": Nib(wobble=0.004, uneven=0.025, flat=0.1, width=1.2, round=1.15, rise=0.05, gap=0.14),
    "brush": Nib(wobble=0.01, uneven=0.07, ends=(0.8, 0.14), tail=0.62, flat=0.16, width=0.86, round=1.05, rise=0.07,
                 gap=0.06, turn=3, bounce=0.03),
    "rough": Nib(wobble=0.012, uneven=0.13, ends=(0.75, 0.12), tail=0.26, flat=0.38, width=0.56, rise=0.1, gap=0.03,
                 space=0.3, turn=2.5, bounce=0.035, rough=0.2, reach=0.12, lean=0.06, clear=0.07),
}
# How far apart the closest stems of a letter are, where it is less than usual.
_STEMS = {"Ш": 0.375, "Щ": 0.375, "Ж": 0.36, "М": 0.36, "M": 0.36, "W": 0.32, "Ф": 0.37, "Ы": 0.42, "Ю": 0.3,
          "N": 0.36, "И": 0.36, "Й": 0.36, "№": 0.36}
_STEM_GAP = 0.5
_ROUND = set("CGMOQSWСМОЄЗЭФЮ0")
_CLEAR = 0.07         # between the stems of letters drawn narrower than the pen's own
_STEP = 0.01          # of the cap height, between two marks of the pen
_NIB_ANGLE = -35
_LOWEST, _HIGHEST = -0.45, 1.6  # of what is drawn, around the letters


def narrowed(nib: Nib, width: float) -> Nib:
    """The same hand writing narrower letters."""
    if width == 1:
        return nib
    return replace(nib, width=nib.width * width, gap=nib.gap * width ** 0.5, space=nib.space * width ** 0.5,
                   clear=max(nib.clear, _CLEAR))


def _path(stroke: str) -> np.ndarray:
    """Points of the stroke, ``_STEP`` apart."""
    points = np.array([[float(value) for value in pair.split(",")] for pair in stroke.lstrip("~@").split()])
    if len(points) == 1:
        return points
    if stroke[0] in "~@":
        ring = stroke[0] == "@"
        around = (np.vstack([points[-1:], points, points[:2]]) if ring
                  else np.vstack([2 * points[0] - points[1], points, 2 * points[-1] - points[-2]]))
        at = np.linspace(0, 1, 16, endpoint=False)[:, None]
        curve = [0.5 * (2 * b + (c - a) * at + (2 * a - 5 * b + 4 * c - d) * at ** 2
                        + (3 * b - a - 3 * c + d) * at ** 3)
                 for a, b, c, d in zip(around, around[1:], around[2:], around[3:])]
        points = np.vstack([*curve, points[:1] if ring else points[-1:]])
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    even = np.linspace(0, along[-1], max(2, round(along[-1] / _STEP)))
    return np.column_stack([np.interp(even, along, points[:, axis]) for axis in (0, 1)])


def length(text: str) -> float:
    """How long the strokes of the text's letters are together, in cap heights; 0 for letters without strokes."""
    return sum(len(_path(stroke)) for char in text.upper() for stroke in LETTERS.get(char, ())) * _STEP


def _drift(rng: np.random.Generator, count: int, length: int) -> np.ndarray:
    """Smooth random values around 0, about 1 large, that change over ``length`` steps."""
    half = 2 * length
    window = np.exp(-0.5 * (np.arange(-half, half + 1) / (length / 2)) ** 2)
    return np.convolve(rng.normal(0, 1, count + 2 * half), window / np.sqrt((window ** 2).sum()), "valid")


def _torn(image: np.ndarray, rough: float, size: int, rng: np.random.Generator) -> np.ndarray:
    """The drawn letter with its edges torn along the strokes, most of which run down."""
    height, width = image.shape
    field = np.zeros((height, width), np.float32)
    for across, down, part in ((0.06, 0.22, 0.8), (0.025, 0.08, 0.35)):
        cells = rng.normal(0, part, (round(height / size / down) + 2, round(width / size / across) + 2))
        field += cv2.resize(cells.astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC)
    soft = cv2.GaussianBlur(image.astype(np.float32) / 255, (0, 0), 0.022 * size)
    torn = (soft - 0.5 + rough * 0.45 * field * (soft > 0.04)) * 0.05 * size + 0.5  # an edge about a pixel wide
    return np.rint(np.clip(torn, 0, 1) * 255).astype(np.uint8)


def draw(char: str, nib: Nib, weight: float, size: int, seed: int = 1) -> np.ndarray:
    """The letter's coverage (0 to 255) with a cap height of ``size`` pixels, in its own column range.

    Row 0 is ``_HIGHEST`` above the baseline. The same seed gives the same letter.
    """
    rng = np.random.default_rng((seed, ord(char)))
    wide = nib.width * (nib.round if char in _ROUND else 1)
    if nib.clear:
        wide = max(wide, (0.9 * weight + nib.clear) / _STEMS.get(char, _STEM_GAP))
    paths = [_path(stroke) * (wide, 1) for stroke in LETTERS[char]]
    side = 0.3 + weight
    width = max(path[:, 0].max() for path in paths) + 2 * side
    image = np.zeros((round((_HIGHEST - _LOWEST) * size), round(width * size)), np.uint8)
    turn = np.radians(rng.normal(0, nib.turn))
    middle, lift = np.array([width / 2 - side, 0.5]), (0, rng.normal(0, nib.bounce))
    spin = np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
    for path in paths:
        if nib.reach and len(path) > 1 and path[0, 1] - path[-1, 1] > 0.6:  # drawn downwards
            over = np.abs(rng.normal(0, nib.reach, 2))
            path = path * (1, 1 + over.sum() / (path[0, 1] - path[-1, 1])) - (0, over[1])
        count = len(path)
        if count == 1:
            thick = np.array([1.25])
        else:
            path = path + np.column_stack([_drift(rng, count, 55), _drift(rng, count, 55)]) * nib.wobble
            path = path + rng.normal(0, 0.8 * nib.wobble, 2)
            along = np.linspace(0, 1, count)
            swell = np.clip(along * max(count * _STEP, 0.3) / 0.2, 0, 1)
            out = np.clip((1 - along) / nib.tail, 0, 1)
            thick = np.minimum(nib.ends[0] + (1 - nib.ends[0]) * np.sin(swell * np.pi / 2),
                               nib.ends[1] + (1 - nib.ends[1]) * np.sin(out * np.pi / 2))
            thick = thick * (1 + nib.uneven * _drift(rng, count, 40))
        path = (path - middle) @ spin + middle + lift
        path[:, 1] += nib.rise * (path[:, 0] - middle[0])
        path[:, 0] += nib.lean * (path[:, 1] - middle[1])
        for (x, y), part in zip(path, thick):
            across = max(0.02, weight * part) * size
            centre = (x + side) * size, (_HIGHEST - y) * size
            cv2.ellipse(image, (centre, (across, across * (1 - nib.flat)), _NIB_ANGLE), 255, -1, cv2.LINE_AA)
    return _torn(image, nib.rough, size, rng) if nib.rough else image


def baseline(size: int) -> float:
    """The row of the baseline in what ``draw`` returns."""
    return _HIGHEST * size
