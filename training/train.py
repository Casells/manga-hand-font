"""Teach the net on the letters ``data.py`` collected. Needs CUDA.

    python -m training.train set out.pt --steps 60000 [--start earlier.pt]

Whole groups of fonts (``HELD``) are never shown to it, to measure it on them.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from pathlib import Path

import cv2
import numpy as np

from manga_hand_font.hand import plain
from manga_hand_font.strokes import LETTERS
from training.data import CAPS, FOOT, LATIN, SIDE, UKRAINIAN

HELD = {"balsamiq", "pangolin", "neucha", "comic", "underdog", "istok", "oswald", "lobster", "comfortaa", "tektur",
        "spectral", "commissioner", "play", "kelly"}
SEEN, DRAWN = 10, 4                 # letters shown of a hand, at most, and letters it must draw
_SHARES = {"drawn": 0.34, "sans": 0.30, "latin": 0.24, "serif": 0.08, "mono": 0.04}


def distance(ink: np.ndarray) -> np.ndarray:
    """Pixels to the edge of the letter, above 0 inside. ``ink``: 0 to 255, half covered at the edge."""
    inside = cv2.compare(ink, 127, cv2.CMP_GT)
    far = cv2.distanceTransform(inside, cv2.DIST_L2, 5) - cv2.distanceTransform(255 - inside, cv2.DIST_L2, 5)
    far -= np.sign(far) * 0.5
    near = np.abs(far) <= 0.6       # there the picture itself says how far the edge is
    far[near] = ink[near].astype(np.float32) / 255 - 0.5
    return far


def opened(far: np.ndarray, off: float) -> np.ndarray:
    """Distances to what a round nib of the radius ``off`` can draw inside the letter."""
    return distance((covered(far - off) * 255).astype(np.uint8)) + off


def thinnest(letters: list[np.ndarray]) -> float:
    """Half the width of the thin strokes: the largest round nib that still draws nearly all of the letters."""
    fars = [distance(ink) for ink in letters]
    whole = sum(float(covered(far).sum()) for far in fars)
    found = 0.5
    for off in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 7.5, 9):
        if sum(float(covered(opened(far, off)).sum()) for far in fars) < 0.94 * whole:
            break
        found = off
    return found


def covered(far: np.ndarray) -> np.ndarray:
    return np.clip(far + 0.5, 0, 1)


class Hands:
    """Endless lettering: fonts of the set, changed as a whole so that there are many more hands than fonts."""

    def __init__(self, folder: str, seed: list[int] | int, held: bool = False) -> None:
        about = json.loads((Path(folder) / "about.json").read_text("utf-8"))
        self.chars, self.faces = about["chars"], about["faces"]
        shape = len(self.faces), len(self.chars)
        self.letters = np.memmap(Path(folder) / "letters.bin", np.uint8, "r").reshape(*shape, SIDE, SIDE)
        self.there = np.fromfile(Path(folder) / "there.bin", np.uint8).reshape(shape).astype(bool)
        self.there &= np.array([char in LETTERS for char in self.chars])
        self.plain = np.stack([plain(char) if char in LETTERS else np.zeros((SIDE, SIDE), np.uint8) for char in self.chars])
        self.latin = np.array([self.chars.index(char) for char in LATIN])
        self.cyrillic = np.array([self.chars.index(char) for char in UKRAINIAN + "ЁЪЫЭ"])
        self.rng = np.random.default_rng(seed)
        self.thin: dict[int, float] = {}
        self.kinds: dict[str, dict[str, list[int]]] = {kind: {} for kind in _SHARES}
        bars = [self.chars.index(char) for char in "EFHN"]
        for number, face in enumerate(self.faces):
            if (self.letters[number, bars] > 127).mean() * SIDE * SIDE > 0.78 * CAPS * CAPS:
                continue        # blocks with slits rather than letters
            if (face["group"] in HELD) == held:
                self.kinds[self._kind(face)].setdefault(face["group"], []).append(number)

    @staticmethod
    def _kind(face: dict) -> str:
        if face["ukrainian"] < 31:
            return "latin"
        if face["category"] in ("Handwriting", "Display"):
            return "drawn"
        return {"Serif": "serif", "Monospace": "mono"}.get(face["category"], "sans")

    def _change(self, face: int):
        """One change for all the letters of a hand: width, slant, weight, round corners."""
        rng = self.rng
        wide = float(np.exp(rng.uniform(np.log(0.6), np.log(1.2)))) if rng.random() < 0.6 else 1.0
        lean = float(rng.uniform(-0.05, 0.34)) if rng.random() < 0.45 else 0.0
        weight = float(rng.uniform(-2.2, 3.2)) if rng.random() < 0.5 else 0.0
        soft = float(rng.uniform(0.15, 0.95)) if rng.random() < 0.6 else 0.0
        wave = rng.normal(0, 1, (2, 5, 5)).astype(np.float32) * (rng.uniform(0.5, 2.2) if rng.random() < 0.4 else 0)
        thin = self.thin[face] * min(1.0, wide)
        soft, weight = soft * thin, max(weight, -0.4 * thin, 2.2 - thin)     # no hairlines in lettering
        middle = SIDE / 2
        matrix = np.float32([[wide, -lean, middle - wide * middle + lean * (FOOT - CAPS / 2)], [0, 1, 0]])
        down, right = np.mgrid[0:SIDE, 0:SIDE].astype(np.float32)
        sway = [cv2.resize(one, (SIDE, SIDE), interpolation=cv2.INTER_CUBIC) for one in wave]

        def change(ink: np.ndarray) -> np.ndarray:
            if wave.any():
                ink = cv2.remap(ink, right + sway[0], down + sway[1], cv2.INTER_LINEAR)
            if wide != 1 or lean:
                ink = cv2.warpAffine(ink, matrix, (SIDE, SIDE), flags=cv2.INTER_LINEAR)
            far = distance(ink)
            if soft:            # corners as round as a nib leaves them
                far = opened(far, soft)
            if weight:
                far = far + weight
            return far
        return change

    def _worn(self, far: np.ndarray) -> np.ndarray:
        """The letter as it is found on a page: small, resized, placed a little off."""
        rng = self.rng
        turn, size = rng.normal(0, 1.2), np.exp(rng.normal(0, 0.03))
        matrix = cv2.getRotationMatrix2D((SIDE / 2, FOOT - CAPS / 2), turn, size)
        matrix[:, 2] += rng.normal(0, 1.2, 2)
        ink = cv2.warpAffine(covered(far + rng.normal(0, 0.35)).astype(np.float32), matrix, (SIDE, SIDE))
        side = int(np.exp(rng.uniform(np.log(24), np.log(110))))      # a cap height of 14 to 62 pixels
        small = cv2.resize(ink, (side, side), interpolation=cv2.INTER_AREA)
        small = small + rng.normal(0, rng.uniform(0, 0.06), small.shape)
        ink = cv2.resize(small.astype(np.float32), (SIDE, SIDE), interpolation=cv2.INTER_CUBIC)
        if rng.random() < 0.5:
            ink = (ink - 0.5) * rng.uniform(1, 4) + 0.5
        if rng.random() < 0.15:
            x, y = rng.integers(8, SIDE - 8, 2)
            cv2.circle(ink, (int(x), int(y)), int(rng.integers(1, 4)), 1.0 if rng.random() < 0.5 else 0.0, -1)
        return np.clip(ink, 0, 1)

    def sample(self):
        rng = self.rng
        kinds = [kind for kind in _SHARES if self.kinds[kind]]
        share = np.array([_SHARES[kind] for kind in kinds])
        groups = self.kinds[str(rng.choice(kinds, p=share / share.sum()))]
        face = int(rng.choice(groups[str(rng.choice(list(groups)))]))
        if face not in self.thin:
            self.thin[face] = thinnest([self.letters[face, self.chars.index(char)] for char in "AENS"])
        if self.thin[face] < 1:
            return self.sample()        # hairlines break when they are changed
        has = self.there[face]
        latin, cyrillic = self.latin[has[self.latin]], self.cyrillic[has[self.cyrillic]]
        other = np.setdiff1d(np.flatnonzero(has), np.r_[latin, cyrillic])
        count = int(rng.integers(2, SEEN + 1))
        pool = latin if rng.random() < 0.85 else np.flatnonzero(has)
        shown = rng.choice(pool, min(count, len(pool)), replace=False)
        asked = []
        for _ in range(DRAWN):
            lot = rng.random()
            among = cyrillic if len(cyrillic) and lot < 0.75 else other if len(other) and lot > 0.9 else latin
            asked.append(int(rng.choice(among)))
        change = self._change(face)
        letters, theirs = [], []
        for char in np.resize(shown, SEEN):     # a letter met again is worn in another way, as on a page
            letters.append((self._worn(change(self.letters[face, char])) * 255).astype(np.uint8))
            theirs.append(self.plain[char])
        truth = np.stack([np.clip(change(self.letters[face, char]), -8, 8) for char in asked]).astype(np.float16)
        return np.stack(letters), np.stack(theirs), self.plain[asked], truth


def _draw(queue, folder: str, seed: list[int], batch: int) -> None:
    cv2.setNumThreads(1)
    hands = Hands(folder, seed)
    while True:
        queue.put([np.stack(values) for values in zip(*(hands.sample() for _ in range(batch)))])


def loss_of(told, truth):
    """``told`` in shares of REACH, ``truth`` in pixels."""
    import torch

    from manga_hand_font.net import REACH

    told = told.float() * REACH
    near = torch.exp(-truth.abs() / 2.5)
    off = ((told.clamp(-REACH, REACH) - truth).abs() * (0.15 + near)).mean()
    mask, ink = torch.sigmoid(told * 2.2), (truth + 0.5).clamp(0, 1)
    over = 1 - (2 * (mask * ink).sum((-2, -1)) + 20) / (mask.sum((-2, -1)) + ink.sum((-2, -1)) + 20)
    return 0.5 * off + over.mean(), off.item(), over.mean().item()


def train(folder: str, target: str, steps: int, batch: int, seed: int, workers: int, start: str | None, rate: float) -> None:
    import torch

    from manga_hand_font.net import Net

    torch.backends.cudnn.benchmark = True
    net = Net().cuda()
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f} M weights", flush=True)
    if start:
        net.load_state_dict({key: value.float() if value.is_floating_point() else value
                             for key, value in torch.load(start, weights_only=True).items()})
    optimizer = torch.optim.AdamW(net.parameters(), rate, weight_decay=0.01, betas=(0.9, 0.98))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, rate, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler()
    mean = {key: value.clone() for key, value in net.state_dict().items()}
    queue = multiprocessing.Queue(24)
    drawing = [multiprocessing.Process(target=_draw, args=(queue, folder, [seed, number], batch), daemon=True)
               for number in range(workers)]
    for process in drawing:
        process.start()
    began, told_of, waited = time.time(), [], 0.0
    try:
        for step in range(1, steps + 1):
            asked = time.time()
            letters, theirs, plains, truth = (torch.from_numpy(values).cuda() for values in queue.get(timeout=180))
            waited += time.time() - asked
            with torch.autocast("cuda", torch.float16):
                told = net(plains.float() / 255, net.look_at(letters.float() / 255, theirs.float() / 255))
            loss, *parts = loss_of(told, truth.float())
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            slow = min(0.999, step / (step + 100))
            with torch.no_grad():
                for key, value in net.state_dict().items():
                    if value.is_floating_point():
                        mean[key].lerp_(value, 1 - slow)
            told_of.append(parts)
            if step % 250 == 0 or step == steps:
                off, over = np.mean(told_of, 0)
                print(f"{step} off {off:.4f} over {over:.4f} {time.time() - began:.0f}s waited {waited:.0f}s", flush=True)
                told_of = []
            if step % 2500 == 0 or step == steps:
                torch.save({key: value.half() if value.is_floating_point() else value for key, value in mean.items()}, target)
    finally:
        for process in drawing:
            process.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder"), parser.add_argument("target")
    parser.add_argument("--steps", type=int, default=60000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--start")
    parser.add_argument("--rate", type=float, default=4e-4)
    given = parser.parse_args()
    train(given.folder, given.target, given.steps, given.batch, given.seed, given.workers, given.start, given.rate)
