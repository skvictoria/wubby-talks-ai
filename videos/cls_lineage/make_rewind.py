"""Frames of the VLM short for the WubbyRewind intro (fast-forward to the CLS scene).

    assets/rewind/0000.jpg ...  N_FRAMES frames spread evenly over 0 .. STOP_AT seconds (960 px wide)
    assets/rewind_stop.png      the frame at STOP_AT in full resolution (the freeze frame)

Run from anywhere (render media/VLMShort.mp4 first, see the README):
    .venv/bin/python videos/cls_lineage/make_rewind.py
"""
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "media" / "VLMShort.mp4"
OUT = HERE / "assets" / "rewind"
STOP_AT = 22.0   # s: the CLS bar and "+1 learned token (no pixels)" are on screen
N_FRAMES = 66    # shown in ~2.2 s at 30 fps


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    fps = N_FRAMES / STOP_AT
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-t", str(STOP_AT), "-i", str(SRC),
                    "-vf", f"fps={fps},scale=960:-1", "-q:v", "3", "-start_number", "0",
                    str(OUT / "%04d.jpg")], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(STOP_AT), "-i", str(SRC),
                    "-frames:v", "1", str(HERE / "assets" / "rewind_stop.png")], check=True)
    print(len(list(OUT.glob("*.jpg"))), "frames ->", OUT)


if __name__ == "__main__":
    main()
