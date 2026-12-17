"""Write ``weights/hand.onnx`` from ``weights/hand.pt``, and check that both give the same answers.

    python training/export.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from manga_hand_font.hand import WEIGHTS as ONNX  # noqa: E402
from manga_hand_font.net import load  # noqa: E402


class _Whole(torch.nn.Module):
    """What the hand is like and the letters drawn in it, in one graph."""

    def __init__(self) -> None:
        super().__init__()
        self.net = load()

    def forward(self, letters, their_plain, plain):
        return self.net(plain, self.net.look_at(letters, their_plain))


def main() -> None:
    import onnxruntime
    # The exporter adds functions written in onnxscript, when that is installed; this net has none.
    from torch.onnx._internal.torchscript_exporter import onnx_proto_utils

    onnx_proto_utils._add_onnxscript_fn = lambda proto, _ops: proto
    whole, rng = _Whole().eval(), np.random.default_rng(1)

    def given(seen: int, asked: int) -> tuple[np.ndarray, ...]:
        return tuple(rng.random((1, count, 128, 128), np.float32) for count in (seen, seen, asked))

    torch.onnx.export(whole, tuple(map(torch.from_numpy, given(12, 24))), str(ONNX), opset_version=17, dynamo=False,
                      input_names=["letters", "their_plain", "plain"], output_names=["distance"],
                      dynamic_axes={"letters": {1: "seen"}, "their_plain": {1: "seen"}, "plain": {1: "asked"},
                                    "distance": {1: "asked"}})
    session = onnxruntime.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    for seen, asked in ((12, 24), (5, 7), (20, 3)):
        letters, theirs, plain = given(seen, asked)
        with torch.inference_mode():
            want = whole(*map(torch.from_numpy, (letters, theirs, plain))).numpy()
        got = session.run(None, {"letters": letters, "their_plain": theirs, "plain": plain})[0]
        assert np.abs(want - got).max() < 1e-4, (seen, asked)
    print(ONNX, ONNX.stat().st_size // 2 ** 20, "MB")


if __name__ == "__main__":
    main()
