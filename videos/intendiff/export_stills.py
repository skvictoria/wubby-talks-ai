"""Export every step of the talk scenes as high-resolution PNG stills (e.g. for the poster).

A still is saved after every animation (``Scene.play``) and at the end of the scene;
a step that looks exactly like the previous one is skipped.

Run from the repo root:
    .venv/bin/python videos/intendiff/export_stills.py                 # all talk scenes
    .venv/bin/python videos/intendiff/export_stills.py TwoUncertainties  # just one
Options (env vars):
    STILLS_RES=3840x2160   output resolution (default 4K)
    STILLS_TRANSPARENT=1   transparent background instead of black

Output: media/stills/<Scene>/<NN>.png
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCENE_FILE = Path(__file__).resolve().parent / "intendiff_wacv.py"
OUT = ROOT / "media" / "stills"

TALK_SCENES = [
    "IntenDiffTitle",
    "TwoUncertainties",
    "SubIntentionHierarchy",
    "IntentionDiffusion",
    "VLMAlignmentLinked",
    "IntentionSpaceLinked",
    "ActionDiffusionLinked",
    "SampleComparison",
    "MainResults",
    "AblationLadder",
    "IntenDiffRecap",
]


def run_one(scene: str) -> None:
    """Runs inside a child process: patch Scene.play, then hand over to manimgl."""
    # manimgl reads sys.argv when it is first imported, so set it before any import
    res = os.environ.get("STILLS_RES", "3840x2160")
    argv = ["manimgl", str(SCENE_FILE), scene, "-w", "-s", "-r", res]
    if os.environ.get("STILLS_TRANSPARENT"):
        argv.append("-t")
    sys.argv = argv
    from manimlib.scene.scene import Scene

    out_dir = OUT / scene
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()
    state = {"n": 0, "last": None}

    def snap(self: Scene) -> None:
        self.update_frame(force_draw=True)
        img = self.camera.get_image()
        digest = hashlib.md5(img.tobytes()).hexdigest()
        if digest == state["last"]:
            return
        state["last"] = digest
        state["n"] += 1
        img.save(out_dir / f"{state['n']:02d}.png")

    orig_play = Scene.play
    orig_tear_down = Scene.tear_down

    def play(self, *args, **kwargs):
        orig_play(self, *args, **kwargs)
        snap(self)

    def tear_down(self):
        snap(self)
        orig_tear_down(self)

    Scene.play = play
    Scene.tear_down = tear_down

    from manimlib.__main__ import main
    main()
    print(f"{scene}: {state['n']} stills -> {out_dir}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        run_one(sys.argv[2])
    else:
        scenes = sys.argv[1:] or TALK_SCENES
        for sc in scenes:
            subprocess.run([sys.executable, __file__, "--child", sc], cwd=ROOT, check=True)
