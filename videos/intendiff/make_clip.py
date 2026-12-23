"""Build the short intro "video" (JPEG frame sequence) for TwoUncertainties.

If the generated clips in GENERATED_CLIPS exist (see genvideo/PROMPTS.md), they are trimmed,
cropped to the Fig. 1 aspect ratio and joined; --seconds optionally retimes the result.
Four key frames (KEY_TIMES) are also saved to assets/clip_keys/ for the other scenes.

Otherwise a clip is synthesised from the three Fig. 1 frames:
  shot 1  frame0, slow pan from the coffee maker to the child's hands
  morph   frame0 -> frame1, motion-interpolated with ffmpeg minterpolate
  shot 2  frame1, slow push-in toward the cup
  cut
  shot 3  frame2, close-up that pulls back to the full frame (badge "3" appears last)

The windows avoid the numbered badge in the bottom-right corner until the final pull-back.
Output: assets/clip/0000.jpg ... (FPS frames per second). Run from anywhere:
    .venv/bin/python videos/intendiff/make_clip.py
"""
import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
OUT = ASSETS / "clip"
GENERATED = HERE / "genvideo" / "output"
KEYS = ASSETS / "clip_keys"
# (file, start s, end s): the generated clip jumps back to the cup for its last 5 frames, so stop at 4.79 s
# (file, start s, end s, crop x offset); each 1280x720 clip is cropped to 914x720 (Fig. 1 aspect).
#  1. cup clip: skip its first second (a packet shot); stop while the cup is held at the chest
#     (from 3.75 s the cup vanishes into the hands)
#  2. packet clip: start while the cup is held (before 1.0 s the cup flies in); stop before it
#     jumps back to the cup at 4.8 s
GENERATED_CLIPS = [
    ("Child_holding_ceramic_cup_2b9c1fcb.mp4", 1.25, 3.5, 250),
    ("Child_opening_coffee_packet_c3e95838.mp4", 1.0, 4.79, 366),
]
TARGET_SECONDS = 5.0
# times in the joined clip before retiming: hands clasped, holding the cup, reaching for the packet,
# last frame (tearing the packet)
KEY_TIMES = [0.05, 1.75, 3.4, None]
FPS = 24
SIZE = (914, 720)          # output frame size (Fig. 1 aspect ≈ 1.27)
SRC = (500, 395)


def load(i):
    return Image.open(ASSETS / f"frame{i}.png").convert("RGB").resize(SRC, Image.LANCZOS)


def window(img, s, cx, cy):
    """Crop a window of zoom s centred at (cx, cy) (fractions of the image) and resize."""
    w, h = SRC[0] / s, SRC[1] / s
    x0, y0 = cx * SRC[0] - w / 2, cy * SRC[1] - h / 2
    return img.transform(SIZE, Image.EXTENT, (x0, y0, x0 + w, y0 + h), Image.BICUBIC)


def smooth(u):
    return u * u * (3 - 2 * u)


def lerp(a, b, u):
    return tuple(x + (y - x) * u for x, y in zip(a, b))


def shot(img, start, end, seconds, ease=smooth):
    n = round(seconds * FPS)
    return [window(img, *lerp(start, end, ease(k / (n - 1)))) for k in range(n)]


def morph(a: Image.Image, b: Image.Image, seconds: float):
    """In-between frames from a to b (exclusive of both ends) via ffmpeg motion interpolation."""
    n = round(seconds * FPS)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        a.save(tmp / "in0.png")
        b.save(tmp / "in1.png")
        b.save(tmp / "in2.png")
        subprocess.run([
            "ffmpeg", "-v", "error", "-y", "-framerate", "1", "-i", str(tmp / "in%d.png"),
            "-vf", f"minterpolate=fps={n + 1}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1:scd=none",
            str(tmp / "m%03d.png"),
        ], check=True)
        return [Image.open(tmp / f"m{k:03d}.png").convert("RGB").copy() for k in range(2, n + 1)]


def from_generated(clips, seconds):
    """Trim, crop and join the generated clips; retime to `seconds` if given."""
    inputs, chain, total = [], "", 0.0
    for k, (name, t0, t1, cx) in enumerate(clips):
        inputs += ["-i", str(GENERATED / name)]
        chain += f"[{k}:v]trim={t0}:{t1},setpts=PTS-STARTPTS,crop=914:720:{cx}:0,scale={SIZE[0]}:{SIZE[1]},setsar=1[v{k}];"
        total += t1 - t0
    speed = total / seconds if seconds else 1.0
    chain += "".join(f"[v{k}]" for k in range(len(clips))) + f"concat=n={len(clips)}:v=1:a=0,"
    chain += f"setpts=PTS/{speed:.4f},fps={FPS}"
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", chain,
                        "-q:v", "2", str(Path(tmp) / "%04d.jpg")], check=True)
        frames = [Image.open(f).convert("RGB").copy() for f in sorted(Path(tmp).glob("*.jpg"))]
    return frames, speed


def save_keys(frames, speed):
    if KEYS.exists():
        shutil.rmtree(KEYS)
    KEYS.mkdir(parents=True)
    for i, t in enumerate(KEY_TIMES):
        k = len(frames) - 1 if t is None else min(round(t / speed * FPS), len(frames) - 1)
        frames[k].save(KEYS / f"key{i}.jpg", quality=95)


def synthesised():
    f0, f1, f2 = load(0), load(1), load(2)
    # (zoom, cx, cy); with zoom >= 1.35 and cy <= 0.37 the window stays above the badge
    s1a, s1b = (1.35, 0.63, 0.37), (1.35, 0.40, 0.37)
    s2a, s2b = s1b, (1.5, 0.56, 0.36)
    s3a, s3b = (1.4, 0.45, 0.42), (1.0, 0.5, 0.5)

    frames = []
    frames += shot(f0, s1a, s1b, 1.2)
    frames += morph(window(f0, *s1b), window(f1, *s2a), 0.4)
    frames += shot(f1, s2a, s2b, 1.0)
    frames += shot(f2, s3a, s3a, 0.4)
    frames += shot(f2, s3a, s3b, 1.0)
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=TARGET_SECONDS, help="retime the generated clip to this length")
    args = ap.parse_args()

    if all((GENERATED / name).exists() for name, *_ in GENERATED_CLIPS):
        frames, speed = from_generated(GENERATED_CLIPS, args.seconds)
        save_keys(frames, speed)
        print(f"generated clips: {[c[0] for c in GENERATED_CLIPS]}  (speed x{speed:.2f}), keys -> {KEYS}")
    else:
        frames = synthesised()
        if KEYS.exists():
            shutil.rmtree(KEYS)

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    for k, fr in enumerate(frames):
        fr.save(OUT / f"{k:04d}.jpg", quality=92)
    print(f"{len(frames)} frames, {len(frames) / FPS:.2f} s -> {OUT}")


if __name__ == "__main__":
    main()
