"""
One token to summarize them all: BERT -> ViT -> CLIP -> LLaVA -> SigLIP

Scene plan and narration: videos/cls_lineage/PLAN.md

Assets (made by the scripts next to this file):
    make_wubby.py   wubby cut out of the channel banner -> assets/wubby.png, assets/wubby_r.png
    make_rewind.py  frames of media/VLMShort.mp4 up to the CLS scene -> assets/rewind/, assets/rewind_stop.png

Render:
    manimgl videos/cls_lineage/cls_lineage.py WubbyRewind -w --hd
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from manimlib import *

ASSETS = Path(__file__).resolve().parent / "assets"
KO_FONT = "Apple SD Gothic Neo"
CLS_COLOR = BLUE_B      # same as the VLM video
HIGHLIGHT = YELLOW

VLM_SHORT_SECONDS = 102.87   # length of media/VLMShort.mp4
REWIND_STOP = 22.0           # where make_rewind.py stops (keep in sync)
# CLS bar in the freeze frame, as fractions of the frame (x from the left, y from the top)
CLS_BOX = (0.040, 0.214, 0.333, 0.377)
CURIOUS_PNG = "노트북 영상을 궁금히 보는 워비.png"   # puzzled wubby (transparent, laptop on the left)


class WubbyRewind(Scene):
    """~7 s intro: wubby watches the VLM video (fast for us, normal for her), stops on the CLS token
    and wonders "CLS?". Her laptop is on the left in both drawings, so she sits bottom right
    and the big screen (what her laptop shows) is on the left."""

    def construct(self):
        # --- layout: the video on a big screen (left), wubby at her laptop (bottom right)
        scr_w = 8.6
        scr_h = scr_w * 9 / 16
        scr_c = np.array([-2.35, 0.75, 0])
        frames = [ImageMobject(str(f)).set_width(scr_w).move_to(scr_c)
                  for f in sorted((ASSETS / "rewind").glob("*.jpg"))]
        stop = ImageMobject(str(ASSETS / "rewind_stop.png")).set_width(scr_w).move_to(scr_c)
        screen = Rectangle(width=scr_w, height=scr_h).move_to(scr_c).set_stroke(GREY_B, 3)
        wubby = ImageMobject(str(ASSETS / "wubby.png")).set_height(3.7)
        wubby.to_corner(DR, buff=0).shift(0.4 * LEFT + 0.05 * UP)
        curious = ImageMobject(str(ASSETS / CURIOUS_PNG)).set_height(5.3)
        curious.to_corner(DR, buff=0).shift(0.15 * LEFT + 0.05 * DOWN)

        # progress bar of the whole VLM video under the screen
        bar_y = screen.get_bottom()[1] - 0.28
        x0, x1 = screen.get_left()[0], screen.get_right()[0]
        track = Line([x0, bar_y, 0], [x1, bar_y, 0]).set_stroke(GREY_D, 6)
        t = ValueTracker(0.0)   # seconds into the VLM video

        def x_at(sec):
            return x0 + (x1 - x0) * sec / VLM_SHORT_SECONDS

        played = always_redraw(lambda: Line([x0, bar_y, 0], [max(x_at(t.get_value()), x0 + 1e-3), bar_y, 0])
                               .set_stroke(RED_C, 6))
        head = always_redraw(lambda: Dot([x_at(t.get_value()), bar_y, 0], radius=0.08, fill_color=WHITE))
        pause = VGroup(*(Rectangle(width=0.09, height=0.3).set_fill(WHITE, 1).set_stroke(width=0)
                         for _ in range(2))).arrange(RIGHT, buff=0.09)
        pause.move_to(screen.get_corner(UL) + np.array([0.45, -0.4, 0]))

        player = Group(frames[0])

        def show_frame(m):
            k = min(int(t.get_value() / REWIND_STOP * len(frames)), len(frames) - 1)
            if m.submobjects[0] is not frames[k]:
                m.set_submobjects([frames[k]])

        # --- 0.0-0.3 s: fade in
        self.play(FadeIn(player), ShowCreation(screen), FadeIn(track), FadeIn(wubby, shift=0.3 * UP),
                  run_time=0.3)
        # --- 0.3-2.5 s: the first 22 s of the VLM video go by
        self.add(played, head)
        player.add_updater(show_frame)
        self.play(t.animate.set_value(REWIND_STOP), rate_func=linear, run_time=2.2)
        player.clear_updaters()
        played.clear_updaters()
        head.clear_updaters()

        # --- 2.5 s: she pauses on the CLS frame
        self.remove(player)
        self.add(stop, pause)
        l, r, top, bot = CLS_BOX
        tl = screen.get_corner(UL)
        cls_box = Rectangle(width=(r - l) * scr_w, height=(bot - top) * scr_h)
        cls_box.move_to(tl + np.array([(l + r) / 2 * scr_w, -(top + bot) / 2 * scr_h, 0]))
        cls_box = SurroundingRectangle(cls_box, buff=0.06).set_stroke(HIGHLIGHT, 4)
        self.play(ShowCreation(cls_box), run_time=0.2)
        self.play(cls_box.animate.set_stroke(opacity=0.2), rate_func=there_and_back, run_time=0.3)

        # --- 3.0-3.6 s: wubby leans in, puzzled (the drawing has its own pink "?")
        self.play(FadeOut(wubby, scale=1.1), FadeIn(curious, scale=0.85), run_time=0.6, rate_func=smooth)

        # --- 3.6-7.0 s: speech bubble, then a long look at the curious wubby
        words = Text("CLS?", font_size=46, weight=BOLD, fill_color=BLACK)
        body = RoundedRectangle(width=words.get_width() + 0.6, height=words.get_height() + 0.5,
                                corner_radius=0.3).set_fill(WHITE, 1).set_stroke(GREY_B, 2)
        words.move_to(body)
        tail = Polygon([-0.18, 0, 0], [0.18, 0, 0], [0.3, -0.42, 0]).set_fill(WHITE, 1).set_stroke(width=0)
        tail.next_to(body.get_bottom(), DOWN, buff=-0.02).shift(0.3 * RIGHT)
        bubble = VGroup(tail, body, words)
        bubble.next_to(curious.get_corner(UL), RIGHT, buff=0).shift(0.35 * UP + 0.2 * LEFT)
        self.play(GrowFromPoint(bubble, tail.get_bottom()), run_time=0.3)
        # a gentle bob while we look at her
        self.play(curious.animate.shift(0.08 * UP), rate_func=there_and_back, run_time=1.5)
        self.play(curious.animate.shift(0.08 * UP), rate_func=there_and_back, run_time=1.6)
