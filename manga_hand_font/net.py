"""A net that has seen a few letters of some lettering and draws any other letter in the same hand.

It is given the letter as an even pen draws it (``hand.plain``), and the letters found, each beside
its plain one. It answers with distances to the letter's edge, which are traced far finer than the picture is.
``training/`` teaches it, on open fonts. ``weights/hand.pt`` holds its weights for PyTorch, and
``weights/hand.onnx`` the same net for ONNX Runtime, which ``hand`` uses.

This module needs PyTorch.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

REACH = 8.0         # pixels from the edge at which a distance is cut off; distances are given as shares of it
WEIGHTS = Path(__file__).resolve().parent / "weights" / "hand.pt"
_AT_ONCE = 24       # letters drawn at a time
_SIZES = 64, 128, 256      # channels of pictures 64, 32 and 16 pixels wide: the net works on squares of 2x2 pixels


def _conv(inside: int, outside: int, step: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(inside, outside, 3, step, 1, bias=False), nn.BatchNorm2d(outside), nn.SiLU(inplace=True))


class _Twice(nn.Module):
    """Two convolutions over what came in; ``style`` sets how strong and how bright each channel is."""

    def __init__(self, size: int, style: int = 0) -> None:
        super().__init__()
        self.a, self.b = nn.Conv2d(size, size, 3, padding=1), nn.Conv2d(size, size, 3, padding=1)
        self.norm_a, self.norm_b = nn.BatchNorm2d(size), nn.BatchNorm2d(size)
        self.style = nn.Linear(style, 2 * size) if style else None
        if self.style is not None:
            nn.init.zeros_(self.style.weight), nn.init.zeros_(self.style.bias)

    def forward(self, x, style=None):
        y = self.norm_b(self.b(F.silu(self.norm_a(self.a(x)))))
        if self.style is not None:
            more, plus = self.style(style)[:, :, None, None].chunk(2, 1)
            y = y * (1 + more) + plus
        return x + F.silu(y)


class _Encoder(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.inp = _conv(4 * channels + 2, _SIZES[0])
        self.down = nn.ModuleList(_conv(above, size, 2) for above, size in zip(_SIZES, _SIZES[1:]))
        self.same = nn.ModuleList(_Twice(size) for size in _SIZES)

    def forward(self, x):
        x = F.pixel_unshuffle(x, 2)
        side = torch.linspace(-1, 1, x.shape[-1], device=x.device, dtype=x.dtype)
        place = torch.stack(torch.meshgrid(side, side, indexing="ij")).expand(x.shape[0], -1, -1, -1)
        x = self.same[0](self.inp(torch.cat([x, place], 1)))
        kept = [x]
        for down, same in zip(self.down, self.same[1:]):
            x = same(down(x))
            kept.append(x)
        return kept


class _Look(nn.Module):
    """Places of the letter being drawn look at each other and at places of the letters seen."""

    def __init__(self, size: int, heads: int = 8) -> None:
        super().__init__()
        self.heads = heads
        self.norms = nn.ModuleList(nn.LayerNorm(size) for _ in range(4))
        self.asks, self.holds = nn.ModuleList(), nn.ModuleList()
        for _ in range(2):
            self.asks.append(nn.Linear(size, size))
            self.holds.append(nn.Linear(size, 2 * size))
        self.out = nn.ModuleList(nn.Linear(size, size) for _ in range(2))
        self.more = nn.Sequential(nn.Linear(size, 3 * size), nn.GELU(), nn.Linear(3 * size, size))

    def _attend(self, number, x, seen):
        def split(values):
            return values.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        key, value = self.holds[number](seen).chunk(2, -1)
        found = F.scaled_dot_product_attention(split(self.asks[number](x)), split(key), split(value))
        return self.out[number](found.transpose(1, 2).flatten(2))

    def forward(self, x, seen):
        """``x``: (hands * many, places, size); the many letters of one hand share what is ``seen`` of it."""
        own = self.norms[0](x)
        x = x + self._attend(0, own, own)
        asked = self.norms[1](x).unflatten(0, (len(seen), -1)).flatten(1, 2)
        x = x + self._attend(1, asked, self.norms[2](seen)).reshape(x.shape)
        return x + self.more(self.norms[3](x))


class Net(nn.Module):
    def __init__(self, looks: int = 4) -> None:
        super().__init__()
        size = _SIZES[-1]
        self.plain, self.seen = _Encoder(1), _Encoder(2)
        self.place = nn.Parameter(torch.randn(1, 16 * 16, size) * 0.02)
        self.looks = nn.ModuleList(_Look(size) for _ in range(looks))
        self.hand = nn.Sequential(nn.Linear(size, size), nn.SiLU(), nn.Linear(size, size))
        self.up, self.join, self.draw = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for below, above in zip(_SIZES[::-1], _SIZES[::-1][1:]):
            self.up.append(nn.Conv2d(below, above, 1))
            self.join.append(_conv(2 * above, above))
            self.draw.append(_Twice(above, size))
        self.out = nn.Sequential(nn.Conv2d(_SIZES[0], 4, 3, padding=1), nn.PixelShuffle(2))

    def look_at(self, letters, plain):
        """What the hand is like. ``letters`` and their ``plain`` ones: (hands, count, side, side), 0 to 1."""
        hands, count = letters.shape[:2]
        found = self.seen(torch.stack([letters, plain], 2).flatten(0, 1))[-1].flatten(2).transpose(1, 2)
        seen = (found + self.place).unflatten(0, (hands, count))
        return seen.flatten(1, 2), self.hand(seen.mean((1, 2)))

    def forward(self, plain, hand):
        """Letters (hands, many, side, side) in each hand, as distances: above 0 inside."""
        seen, style = hand[0], hand[1].repeat_interleave(plain.shape[1], 0)
        kept = self.plain(plain.flatten(0, 1)[:, None])
        x = kept[-1].flatten(2).transpose(1, 2) + self.place
        for look in self.looks:
            x = look(x, seen)
        x = x.transpose(1, 2).unflatten(2, (16, 16))
        for up, join, draw, same in zip(self.up, self.join, self.draw, kept[-2::-1]):
            x = F.interpolate(up(x), scale_factor=2, mode="bilinear", align_corners=False)
            x = draw(join(torch.cat([x, same], 1)), style)
        return self.out(x)[:, 0].unflatten(0, plain.shape[:2])


def load(weights: Path = WEIGHTS) -> Net:
    net = Net()
    net.load_state_dict({key: value.float() if value.is_floating_point() else value
                         for key, value in torch.load(weights, map_location="cpu", weights_only=True).items()})
    return net.eval()


@lru_cache(maxsize=1)
def _known() -> Net:
    return load(WEIGHTS)


def drawn(seen: list[tuple[np.ndarray, np.ndarray]], plain: np.ndarray, net: Net | None = None) -> np.ndarray:
    """Every letter of ``plain`` in the hand of the letters ``seen``, each given with its plain one (0 to 1).

    The answer: pixels to the edge, above 0 inside the letter. On the graphics card where there is room on it.
    """
    net = net if net is not None else _known()
    for device in ("cuda", "cpu") if torch.cuda.is_available() else ("cpu",):
        try:
            with torch.inference_mode():
                net.to(device)
                found, theirs = (torch.from_numpy(np.stack(part)).float().to(device)[None] for part in zip(*seen))
                hand = net.look_at(found, theirs)
                asked = torch.from_numpy(plain).float().to(device)
                told = [net(asked[at:at + _AT_ONCE][None], hand)[0].float().cpu() for at in range(0, len(asked), _AT_ONCE)]
            return torch.cat(told).numpy() * REACH
        except torch.OutOfMemoryError:
            if device == "cpu":
                raise
        finally:
            net.to("cpu")       # the card is left free
    raise RuntimeError("no device")
