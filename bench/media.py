"""Demo frames (bench/runs/demo/frames) -> side-by-side video + montage. Run in the WSL venv: python bench/media.py"""

from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
SRC, FIG = HERE / "runs" / "demo" / "frames", HERE.parent / "presentation" / "figures"
TXT = {"A": "Pick up the coffee cup and put it in the coffee machine", "B": "Put the fork in the microwave",
       "C": "Put the mug in the dishwasher"}
W, H = 640, 480
font = lambda s: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", s)  # noqa: E731


def frames(p, k):
    return [Image.open(f).convert("RGB").resize((W, H)) for f in sorted(SRC.glob(f"{p}_{k}_*.jpg"))]


def label(img, text, color):
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, W, 34), fill=(18, 18, 28))
    d.text((10, 7), text, font=font(17), fill=color)
    return img


vid = imageio.get_writer(FIG / "demo-side-by-side.mp4", fps=6, macro_block_size=8)
cells = []
for k in "ABC":
    a, b = frames("home", k), frames("fresh", k)
    n = max(len(a), len(b)) + 6
    for i in range(n):
        im = Image.new("RGB", (2 * W, H + 40), (18, 18, 28))
        im.paste(label(a[min(i, len(a) - 1)].copy(), "ROBOT 1 - context layer", (60, 190, 110)), (0, 40))
        im.paste(label(b[min(i, len(b) - 1)].copy(), "ROBOT 2 - no context", (235, 140, 50)), (W, 40))
        ImageDraw.Draw(im).text((10, 9), f'{k}: "{TXT[k]}"', font=font(19), fill=(235, 235, 240))
        vid.append_data(np.asarray(im))
    cells.append((a[-1], b[-1]))
vid.close()
m = Image.new("RGB", (3 * W, 2 * H), "white")
for j, (a, b) in enumerate(cells):
    m.paste(label(a, f"{'ABC'[j]}  Robot 1 (context layer)", (60, 190, 110)), (j * W, 0))
    m.paste(label(b, f"{'ABC'[j]}  Robot 2 (no context)", (235, 140, 50)), (j * W, H))
m.resize((1500, 750)).save(FIG / "demo_montage.jpg", quality=88)
print("ok")
