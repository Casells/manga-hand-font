# Manga hand font

Make a font in the hand of a comic's lettering from a few lettered words, Cyrillic included. A small neural network
sees the letters of the sample and draws every other letter alike: the Latin capitals it did not see, the Ukrainian,
Russian and Belarusian alphabets, digits and punctuation. Or make a hand-lettered font with no sample at all, drawn
by a pen.

![A sample, the real font and the font drawn from the sample](docs/example.png)

The network was given only the Latin lines; the Ukrainian lines below them are in the real font and in the font it
drew. Pangolin and Balsamiq Sans (both under the SIL Open Font License) were never shown to it in training. The last
line is a pen, without the network.

## What it does

- **`hand`**: you give a picture of lettering in capitals and what it says. It finds the letters, puts each on a
  common line and size, and the network draws the whole alphabet in that hand. The spacing between letters and
  words is measured on the picture too. You get a TrueType font with capitals and small letters (drawn a second
  time, so that the letters of a word differ a little, as by hand).
- **`pen`**: a font drawn by one of four pens (a stick in the sand, comic lettering, a brush, torn letters) at any
  weight. No network is used.

Every font holds 106 characters and their small letters: Latin and Cyrillic capitals, digits, punctuation, quotes,
brackets, dashes and a few signs.

## Install

```
pip install git+https://github.com/Casells/manga-hand-font
```

Python 3.10 or newer. It needs NumPy, OpenCV, ONNX Runtime, fontTools and Pillow, and runs on the processor: a font
from a sample takes about 15 seconds.

## Use

```
manga-hand-font hand --sample bubble.png "WHERE DID YOU PUT MY SWORD?!" -o hand.ttf
manga-hand-font pen comic 14 -o comic.ttf
```

Give `--sample` again for more lettering of the same hand: the more different letters it sees, the closer the rest
come out. It needs 8 different letters at least, 6 of large lettering. `pen` takes the kind (`stick`, `comic`,
`brush`, `rough`), the stroke width in percent of the cap height (8 to 28 read well) and `--width 80` or `62` for
narrower letters. `--name` sets the font's family name.

From Python:

```python
import cv2
from manga_hand_font import Pen, Sample, hand_font, pen_font

bubble = cv2.cvtColor(cv2.imread("bubble.png"), cv2.COLOR_BGR2RGB)
made = hand_font([Sample(bubble, "WHERE DID YOU PUT MY SWORD?!")], "hand.ttf")
made.family, made.seen    # the font's name, and the letters taken from the sample

pen_font(Pen("brush", 18), "brush.ttf")
```

A sample is the text alone, cut close around it. The letters are found by their colour; when that does not work,
as for large outlined letters drawn close together, give `Sample(..., mask=...)` with True where the letters are.
`filled(picture, fill, [outline, paper])` makes such a mask from the colours.

## Limits

- Lettering in capitals, as comics have it. Letters that touch each other are skipped, so joined script does not work.
- One hand at a time: samples lettered by different hands give a font of neither.
- The network draws clean edges: a rough, dry brush comes out smooth.
- Signs it was not taught (quotes, brackets, `+ = % # & №` and dashes) are drawn by an even pen as heavy and as
  slanted as the hand.

## The model

8.6 million weights, in two files with the same answers: `weights/hand.onnx`, which the package uses, and, for
PyTorch, `weights/hand.pt` with `manga_hand_font.net.load()`.

| | |
|---|---|
| Input `letters` | `1 × seen × 128 × 128`: up to 20 letters of the hand, 0 to 1, cap height 72 pixels, standing on row 100 |
| Input `their_plain` | the same letters by an even pen, in the same places |
| Input `plain` | `1 × asked × 128 × 128`: the letters to draw, by the even pen (`manga_hand_font.hand.plain`) |
| Output `distance` | `1 × asked × 128 × 128`: distance to the letter's edge in units of 8 pixels, above 0 inside |

A U-Net looks at each letter to draw; attention lets its places look at each other and at the letters seen. The
outlines are traced from the distances five times finer than the picture.

## Training

The network was taught on 1115 font files from [Google Fonts](https://github.com/google/fonts), under the SIL Open
Font License, the Apache License and the Ubuntu Font Licence, listed in `training/fonts.json`. Whole groups of fonts
(`HELD` in `training/train.py`) were kept out, to measure it on them. No comic pages were used.

```
python -m training.fetch training/fonts.json fonts      # each file checked by its git hash
python -m training.data training/fonts.json fonts set   # the letters as pictures
python -m training.train set hand.pt --steps 60000      # needs CUDA
python -m training.check set hand.pt sheet.png          # the held-out fonts, next to the closest pen and font
python training/export.py                               # weights/hand.onnx from weights/hand.pt
```

## License

[GPL-3.0](LICENSE), the code and the weights.
