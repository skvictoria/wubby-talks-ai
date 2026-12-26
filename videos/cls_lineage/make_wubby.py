"""Cut wubby (character + laptop) out of the channel banner and remove the background.

The background is flood-filled from the crop border over bright pixels; the character's dark
outline stops the fill, so light areas inside it (face, laptop) stay opaque.
Output: assets/wubby.png (RGBA) and assets/wubby_r.png (mirrored: laptop on the right). Run from anywhere:
    .venv/bin/python videos/cls_lineage/make_wubby.py [banner.png]
"""
import sys
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
BANNER = Path(sys.argv[1] if len(sys.argv) > 1 else
              Path.home() / "Downloads" / "wubby-talks-ai-youtube-banner-2560x1440.png")
BOX = (1540, 560, 1865, 885)   # character + laptop + heart, without the speech bubbles
LUM_BG = 175                   # brighter than this and connected to the border = background
# extra background seeds (banner coords) for pockets the outline encloses: between laptop and arm
SEEDS = [(1681, 847)]
SCALE = 3                      # upscale before cutting so the alpha edge is smoother


def main():
    im = Image.open(BANNER).convert("RGB").crop(BOX)
    im = im.resize((im.width * SCALE, im.height * SCALE), Image.LANCZOS)
    a = np.asarray(im).astype(np.float32)
    lum = a @ np.array([0.299, 0.587, 0.114], np.float32)
    passable = lum > LUM_BG
    h, w = lum.shape
    bg = np.zeros((h, w), bool)
    q = deque()
    for y in range(h):
        for x in (0, w - 1):
            if passable[y, x] and not bg[y, x]:
                bg[y, x] = True
                q.append((y, x))
    for x in range(w):
        for y in (0, h - 1):
            if passable[y, x] and not bg[y, x]:
                bg[y, x] = True
                q.append((y, x))
    for bx, by in SEEDS:
        x, y = (bx - BOX[0]) * SCALE, (by - BOX[1]) * SCALE
        if passable[y, x] and not bg[y, x]:
            bg[y, x] = True
            q.append((y, x))
    while q:
        y, x = q.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and passable[ny, nx] and not bg[ny, nx]:
                bg[ny, nx] = True
                q.append((ny, nx))
    alpha = Image.fromarray(np.where(bg, 0, 255).astype(np.uint8))
    # drop specks of leftover background, then soften the edge by a pixel
    alpha = alpha.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    alpha = alpha.filter(ImageFilter.GaussianBlur(1.2))
    out = im.convert("RGBA")
    out.putalpha(alpha)
    out = out.crop(out.getbbox())
    path = HERE / "assets" / "wubby.png"
    path.parent.mkdir(exist_ok=True)
    out.save(path)
    out.transpose(Image.FLIP_LEFT_RIGHT).save(path.with_name("wubby_r.png"))
    print(path, out.size)


if __name__ == "__main__":
    main()
