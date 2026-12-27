"""
One token to summarize them all: BERT -> ViT -> CLIP -> LLaVA -> SigLIP

Scene plan and narration: videos/cls_lineage/PLAN.md

Assets (made by the scripts next to this file):
    make_wubby.py   wubby cut out of the channel banner -> assets/wubby.png, assets/wubby_r.png
    make_rewind.py  frames of media/VLMShort.mp4 up to the CLS scene -> assets/rewind/, assets/rewind_stop.png

Render:
    manimgl videos/cls_lineage/cls_lineage.py WubbyRewind LineageTitle -w --hd
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from manimlib import *

ASSETS = Path(__file__).resolve().parent / "assets"
HIGHLIGHT = YELLOW
# same palette as the VLM video
CLS_COLOR = BLUE_B
VISION_COLOR = BLUE_D
TEXT_COLOR = ORANGE
QUERY_COLOR = GREEN_C

VLM_SHORT_SECONDS = 102.87   # length of media/VLMShort.mp4
REWIND_STOP = 22.0           # where make_rewind.py stops (keep in sync)
# CLS bar in the freeze frame, as fractions of the frame (x from the left, y from the top)
CLS_BOX = (0.040, 0.214, 0.333, 0.377)
CURIOUS_PNG = "노트북 영상을 궁금히 보는 워비.png"   # puzzled wubby (transparent, laptop on the left)

TITLE = "One token to summarize them all"   # working title


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def token(color, size=0.24, opacity=0.9) -> Square:
    return Square(size).set_fill(color, opacity).set_stroke(WHITE, 1, opacity=0.5)


def token_row(colors, size=0.24, buff=0.05) -> VGroup:
    return VGroup(*(token(c, size) for c in colors)).arrange(RIGHT, buff=buff)


def cls_chip(height=0.5) -> VGroup:
    """The CLS bar of the VLM video as a standalone mobject."""
    body = RoundedRectangle(width=height * 3.2, height=height, corner_radius=height * 0.2)
    body.set_fill(CLS_COLOR, 1).set_stroke(WHITE, 1.5)
    label = Text("CLS", font_size=40 * height / 0.5, weight=BOLD, fill_color=BLACK).move_to(body)
    return VGroup(body, label)


def rewind_layout() -> SimpleNamespace:
    """Every mobject of WubbyRewind in its final place (shared so LineageTitle starts on that frame)."""
    n = SimpleNamespace()
    scr_w = 8.6
    scr_h = scr_w * 9 / 16
    scr_c = np.array([-2.35, 0.75, 0])
    n.scr_w, n.scr_h = scr_w, scr_h
    n.frames = [ImageMobject(str(f)).set_width(scr_w).move_to(scr_c)
                for f in sorted((ASSETS / "rewind").glob("*.jpg"))]
    n.stop = ImageMobject(str(ASSETS / "rewind_stop.png")).set_width(scr_w).move_to(scr_c)
    n.screen = Rectangle(width=scr_w, height=scr_h).move_to(scr_c).set_stroke(GREY_B, 3)
    n.wubby = ImageMobject(str(ASSETS / "wubby.png")).set_height(3.7)
    n.wubby.to_corner(DR, buff=0).shift(0.4 * LEFT + 0.05 * UP)
    n.curious = ImageMobject(str(ASSETS / CURIOUS_PNG)).set_height(5.3)
    n.curious.to_corner(DR, buff=0).shift(0.15 * LEFT + 0.05 * DOWN)

    # progress bar of the whole VLM video under the screen
    n.bar_y = n.screen.get_bottom()[1] - 0.28
    n.x0, n.x1 = n.screen.get_left()[0], n.screen.get_right()[0]
    n.track = Line([n.x0, n.bar_y, 0], [n.x1, n.bar_y, 0]).set_stroke(GREY_D, 6)
    n.x_at = lambda sec: n.x0 + (n.x1 - n.x0) * sec / VLM_SHORT_SECONDS
    n.pause = VGroup(*(Rectangle(width=0.09, height=0.3).set_fill(WHITE, 1).set_stroke(width=0)
                       for _ in range(2))).arrange(RIGHT, buff=0.09)
    n.pause.move_to(n.screen.get_corner(UL) + np.array([0.45, -0.4, 0]))

    # the CLS bar inside the freeze frame
    l, r, top, bot = CLS_BOX
    tl = n.screen.get_corner(UL)
    n.cls_rect = Rectangle(width=(r - l) * scr_w, height=(bot - top) * scr_h)
    n.cls_rect.move_to(tl + np.array([(l + r) / 2 * scr_w, -(top + bot) / 2 * scr_h, 0]))
    n.cls_box = SurroundingRectangle(n.cls_rect, buff=0.06).set_stroke(HIGHLIGHT, 4)

    # speech bubble
    words = Text("CLS?", font_size=46, weight=BOLD, fill_color=BLACK)
    body = RoundedRectangle(width=words.get_width() + 0.6, height=words.get_height() + 0.5,
                            corner_radius=0.3).set_fill(WHITE, 1).set_stroke(GREY_B, 2)
    words.move_to(body)
    tail = Polygon([-0.18, 0, 0], [0.18, 0, 0], [0.3, -0.42, 0]).set_fill(WHITE, 1).set_stroke(width=0)
    tail.next_to(body.get_bottom(), DOWN, buff=-0.02).shift(0.3 * RIGHT)
    n.bubble = VGroup(tail, body, words)
    n.bubble.next_to(n.curious.get_corner(UL), RIGHT, buff=0).shift(0.35 * UP + 0.2 * LEFT)
    n.bubble_tip = tail.get_bottom()
    return n


# ---------------------------------------------------------------------------
# 0 · Intro
# ---------------------------------------------------------------------------
class WubbyRewind(Scene):
    """~7 s intro: wubby watches the VLM video (fast for us, normal for her), stops on the CLS token
    and wonders "CLS?". Her laptop is on the left in both drawings, so she sits bottom right
    and the big screen (what her laptop shows) is on the left."""

    def construct(self):
        n = rewind_layout()
        t = ValueTracker(0.0)   # seconds into the VLM video
        played = always_redraw(lambda: Line([n.x0, n.bar_y, 0],
                                            [max(n.x_at(t.get_value()), n.x0 + 1e-3), n.bar_y, 0])
                               .set_stroke(RED_C, 6))
        head = always_redraw(lambda: Dot([n.x_at(t.get_value()), n.bar_y, 0], radius=0.08, fill_color=WHITE))
        player = Group(n.frames[0])

        def show_frame(m):
            k = min(int(t.get_value() / REWIND_STOP * len(n.frames)), len(n.frames) - 1)
            if m.submobjects[0] is not n.frames[k]:
                m.set_submobjects([n.frames[k]])

        # --- 0.0-0.3 s: fade in
        self.play(FadeIn(player), ShowCreation(n.screen), FadeIn(n.track), FadeIn(n.wubby, shift=0.3 * UP),
                  run_time=0.3)
        # --- 0.3-2.5 s: the first 22 s of the VLM video go by
        self.add(played, head)
        player.add_updater(show_frame)
        self.play(t.animate.set_value(REWIND_STOP), rate_func=linear, run_time=2.2)
        for m in (player, played, head):
            m.clear_updaters()

        # --- 2.5 s: she pauses on the CLS frame
        self.remove(player)
        self.add(n.stop, n.pause)
        self.play(ShowCreation(n.cls_box), run_time=0.2)
        self.play(n.cls_box.animate.set_stroke(opacity=0.2), rate_func=there_and_back, run_time=0.3)

        # --- 3.0-3.6 s: wubby leans in, puzzled (the drawing has its own pink "?")
        self.play(FadeOut(n.wubby, scale=1.1), FadeIn(n.curious, scale=0.85), run_time=0.6, rate_func=smooth)

        # --- 3.6-7.0 s: speech bubble, then a long look at the curious wubby
        self.play(GrowFromPoint(n.bubble, n.bubble_tip), run_time=0.3)
        self.play(n.curious.animate.shift(0.08 * UP), rate_func=there_and_back, run_time=1.5)
        self.play(n.curious.animate.shift(0.08 * UP), rate_func=there_and_back, run_time=1.6)


# ---------------------------------------------------------------------------
# 1 · Title + lineage timeline
# ---------------------------------------------------------------------------
LINEAGE = [
    # name, year, how it gets one vector
    ("BERT", "2018", "[CLS] up front"),
    ("ViT", "2020", "CLS on patches"),
    ("CLIP", "2021", "CLS + EOS"),
    ("LLaVA", "2023", "no summary"),
    ("SigLIP", "2023", "attention pooling"),
]


def lineage_glyph(i: int) -> VGroup:
    """Tiny picture of where each model's summary lives (CLS / summary in blue, outlined yellow)."""
    s = 0.27
    if i == 0:   # BERT: [CLS] + text tokens
        row = token_row([CLS_COLOR] + [TEXT_COLOR] * 4, s)
        row[0].set_stroke(HIGHLIGHT, 3)
        return row
    if i == 1:   # ViT: CLS + patch tokens
        row = token_row([CLS_COLOR] + [VISION_COLOR] * 4, s)
        row[0].set_stroke(HIGHLIGHT, 3)
        return row
    if i == 2:   # CLIP: image row summarised by CLS, text row by the last token (EOS)
        img = token_row([CLS_COLOR] + [VISION_COLOR] * 4, s)
        txt = token_row([TEXT_COLOR] * 4 + [CLS_COLOR], s)
        img[0].set_stroke(HIGHLIGHT, 3)
        txt[-1].set_stroke(HIGHLIGHT, 3)
        return VGroup(img, txt).arrange(DOWN, buff=0.08)
    if i == 3:   # LLaVA: CLS dropped, every patch token goes on
        row = token_row([CLS_COLOR] + [VISION_COLOR] * 4, s)
        row[0].set_opacity(0.25)
        cross = VGroup(Line(UL, DR), Line(UR, DL)).set_stroke(RED, 3).set_height(s * 1.1).move_to(row[0])
        for tk in row[1:]:
            tk.set_stroke(HIGHLIGHT, 3)
        return VGroup(row, cross)
    # SigLIP: no CLS; a learned query outside the sequence looks at every token once
    row = token_row([VISION_COLOR] * 5, s)
    q = Dot(radius=0.09, fill_color=QUERY_COLOR).next_to(row, UP, buff=0.32).set_stroke(HIGHLIGHT, 2)
    lines = VGroup(*(Line(q.get_center(), tk.get_top(), buff=0.03).set_stroke(QUERY_COLOR, 1.5)
                     for tk in row))
    return VGroup(lines, row, q)


class LineageTitle(Scene):
    """Starts on the last frame of WubbyRewind: the CLS bar leaves the screen, becomes the title,
    and the five-model timeline unrolls; ends on the question of the video."""

    def construct(self):
        n = rewind_layout()
        played = Line([n.x0, n.bar_y, 0], [n.x_at(REWIND_STOP), n.bar_y, 0]).set_stroke(RED_C, 6)
        head = Dot([n.x_at(REWIND_STOP), n.bar_y, 0], radius=0.08, fill_color=WHITE)
        self.add(n.stop, n.screen, n.track, played, head, n.pause, n.cls_box, n.curious, n.bubble)

        # --- the CLS bar lifts off the paused video
        chip = cls_chip(n.cls_rect.get_height())
        chip.stretch_to_fit_width(n.cls_rect.get_width()).move_to(n.cls_rect)
        chip[0].set_stroke(HIGHLIGHT, 3)   # its outline takes over from the yellow box
        self.remove(n.cls_box)
        self.add(chip)
        rest = Group(n.stop, n.screen, n.track, played, head, n.pause)
        self.play(
            FadeOut(rest),
            FadeOut(n.bubble, shift=0.2 * UP),
            FadeOut(n.curious, shift=0.6 * DOWN),
            chip.animate.scale(1.25),
            run_time=0.8,
        )

        # --- ... and becomes the title
        title = Text(TITLE, font_size=46, weight=BOLD)
        big_chip = cls_chip(0.62)
        head_row = VGroup(big_chip, title).arrange(RIGHT, buff=0.35).to_edge(UP, buff=0.55)
        self.play(Transform(chip, big_chip), run_time=0.7)
        self.play(Write(title), run_time=1.0)

        # --- timeline: BERT -> ViT -> CLIP -> LLaVA -> SigLIP
        xs = np.linspace(-5.6, 5.6, len(LINEAGE))
        line_y = 0.55
        axis = Arrow([xs[0] - 0.9, line_y, 0], [xs[-1] + 0.9, line_y, 0], buff=0,
                     stroke_width=3, fill_color=GREY_C).set_color(GREY_C)
        nodes = []
        for i, (name, year, how) in enumerate(LINEAGE):
            x = xs[i]
            dot = Dot([x, line_y, 0], radius=0.09, fill_color=CLS_COLOR if i != 3 else GREY_B)
            nm = Text(name, font_size=34, weight=BOLD).next_to(dot, UP, buff=0.25)
            yr = Text(year, font_size=22, fill_color=GREY_B).next_to(dot, DOWN, buff=0.2)
            gl = lineage_glyph(i).move_to([x, line_y - 1.25, 0])
            cap = Text(how, font_size=23, fill_color=GREY_A).next_to(gl, DOWN, buff=0.22)
            cap.set_y(line_y - 2.25)
            nodes.append(VGroup(dot, nm, yr, gl, cap))
        self.play(GrowArrow(axis), run_time=0.6)
        self.play(LaggedStart(*(FadeIn(nd, shift=0.25 * UP) for nd in nodes), lag_ratio=0.45), run_time=3.2)
        self.wait(0.6)

        # --- the question of the video
        squash = VGroup(
            token_row([VISION_COLOR] * 5, 0.26),
            Arrow(ORIGIN, 1.0 * RIGHT, buff=0, stroke_width=3).set_color(GREY_A),
            token(CLS_COLOR, 0.26).set_stroke(HIGHLIGHT, 3),
        ).arrange(RIGHT, buff=0.22)
        q1 = Text("N tokens → 1 vector: how?", font_size=34, weight=BOLD)
        q2 = Text("...and when shouldn't we?", font_size=28, fill_color=GREY_A)
        question = VGroup(VGroup(squash, q1).arrange(RIGHT, buff=0.45), q2).arrange(DOWN, buff=0.2)
        question.to_edge(DOWN, buff=0.45)
        self.play(FadeIn(squash[0]), run_time=0.3)
        self.play(GrowArrow(squash[1]),
                  ReplacementTransform(squash[0].copy(), squash[2]), Write(q1), run_time=1.0)
        self.wait(0.5)
        # "when not to": light up LLaVA, the one that keeps every token
        llava = nodes[3]
        self.play(FadeIn(q2, shift=0.15 * UP),
                  llava.animate.scale(1.12),
                  *(nd.animate.set_opacity(0.45) for j, nd in enumerate(nodes) if j != 3),
                  run_time=0.8)
        self.wait(2.0)


# ---------------------------------------------------------------------------
# 2 · Why one vector?
# ---------------------------------------------------------------------------
WORDS = ["I", "love", "AI"]
# toy transformer output H (N=3, d=4); column sums are multiples of 3 so the mean is clean
H = np.array([
    [0.2, -0.5, 0.9, 0.1],
    [0.8, 0.6, -0.2, 0.7],
    [0.5, 0.2, 0.5, -0.5],
])
H_MEAN = H.mean(axis=0)   # [0.5, 0.1, 0.4, 0.1]
CELL_W, CELL_H = 0.82, 0.5


def value_cell(v: float | None, w=CELL_W, h=CELL_H) -> VGroup:
    """One matrix entry: tinted blue (positive) or red (negative) by size; None = empty slot."""
    box = Rectangle(width=w, height=h).set_stroke(GREY_B, 1.5)
    if v is None:
        box.set_fill(BLACK, 1).set_stroke(GREY_C, 1.5)
        return VGroup(box)
    box.set_fill(BLUE_E if v >= 0 else RED_E, 0.25 + 0.6 * min(abs(v), 1))
    num = Text(f"{v:.1f}", font_size=24).move_to(box)
    return VGroup(box, num)


def value_row(values, **kw) -> VGroup:
    return VGroup(*(value_cell(v, **kw) for v in values)).arrange(RIGHT, buff=0)


class WhyOneVector(Scene):
    """A transformer gives N vectors, but classification and search want one of fixed size.
    The easy answer is the mean; its flaw (every token weighs 1/N) sets up the CLS token."""

    def construct(self):
        # --- tokens -> transformer -> one output vector per token
        headline = Text("A transformer gives one vector per token", font_size=36, weight=BOLD)
        headline.to_edge(UP, buff=0.45)
        rows = VGroup(*(value_row(r) for r in H)).arrange(DOWN, buff=0.12).move_to([-0.4, 0.6, 0])
        toks = VGroup()
        for w, row in zip(WORDS, rows):
            box = RoundedRectangle(width=1.15, height=CELL_H, corner_radius=0.08)
            box.set_fill(TEXT_COLOR, 0.85).set_stroke(WHITE, 1)
            lab = Text(w, font_size=26, weight=BOLD, fill_color=BLACK).move_to(box)
            toks.add(VGroup(box, lab).move_to([-5.7, row.get_y(), 0]))
        tf = RoundedRectangle(width=1.7, height=rows.get_height() + 0.5, corner_radius=0.15)
        tf.set_fill(GREY_E, 1).set_stroke(GREY_B, 2).move_to([-3.4, rows.get_y(), 0])
        tf_lab = Text("Transformer", font_size=24).rotate(PI / 2).move_to(tf)
        arrows_in = VGroup(*(Arrow(t.get_right(), [tf.get_left()[0], t.get_y(), 0], buff=0.1,
                                   stroke_width=3).set_color(GREY_B) for t in toks))
        arrows_out = VGroup(*(Arrow([tf.get_right()[0], r.get_y(), 0], r.get_left(), buff=0.1,
                                    stroke_width=3).set_color(GREY_B) for r in rows))
        shape = Tex("(N, d) = (3, 4)", font_size=34).next_to(rows, UP, buff=0.25)
        h_lab = Tex("H", font_size=40).next_to(rows, LEFT, buff=0.15).shift(0.0 * UP)
        h_lab.next_to(shape, LEFT, buff=0.3)

        self.play(FadeIn(headline), LaggedStart(*(FadeIn(t, shift=0.2 * RIGHT) for t in toks), lag_ratio=0.2),
                  run_time=0.8)
        self.play(LaggedStart(*(GrowArrow(a) for a in arrows_in), lag_ratio=0.1),
                  FadeIn(tf), FadeIn(tf_lab), run_time=0.7)
        self.play(LaggedStart(*(GrowArrow(a) for a in arrows_out), lag_ratio=0.1),
                  LaggedStart(*(FadeIn(r, shift=0.2 * RIGHT) for r in rows), lag_ratio=0.2), run_time=0.9)
        self.play(Write(shape), FadeIn(h_lab), run_time=0.6)
        self.wait(0.6)

        # --- but the tasks want ONE vector of a fixed size
        head2 = Text("...but many tasks want ONE vector", font_size=36, weight=BOLD).move_to(headline)
        slot = value_row([None] * 4).move_to([4.4, 0.6, 0])
        slot_q = Text("?", font_size=36, fill_color=GREY_B).move_to(slot)
        slot_shape = Tex("(1, d) = (1, 4)", font_size=34).next_to(slot, UP, buff=0.25)
        def task(name, detail):
            arrow = Arrow(ORIGIN, 0.8 * DOWN, buff=0, stroke_width=3).set_color(GREY_B)
            lab = VGroup(Text(name, font_size=26, weight=BOLD),
                         Text(detail, font_size=20, fill_color=GREY_A)).arrange(DOWN, buff=0.08)
            return VGroup(arrow, lab.next_to(arrow, DOWN, buff=0.12))

        task_a = task("classify", "positive / negative?")
        task_b = task("search", "similar sentences?")
        tasks = VGroup(task_a, task_b).arrange(RIGHT, buff=0.6, aligned_edge=UP).next_to(slot, DOWN, buff=0.3)
        tasks.set_x(slot.get_x())
        self.play(FadeTransform(headline, head2), FadeIn(slot), FadeIn(slot_q), Write(slot_shape),
                  run_time=0.8)
        self.play(LaggedStart(FadeIn(task_a, shift=0.15 * DOWN), FadeIn(task_b, shift=0.15 * DOWN),
                              lag_ratio=0.4), run_time=0.9)
        self.wait(0.4)

        # --- N changes from sentence to sentence, d does not
        n_vals = ["(N, d) = (3, 4)", "(N, d) = (7, 4)", "(N, d) = (512, 4)"]
        n_note = Text("N changes with the sentence.  d doesn't.", font_size=24, fill_color=GREY_A)
        n_note.next_to(rows, DOWN, buff=0.4).align_to(toks, LEFT)
        self.play(FadeIn(n_note), run_time=0.4)
        for txt in n_vals[1:]:
            new = Tex(txt, font_size=34).move_to(shape)
            self.play(Transform(shape, new), run_time=0.45)
            self.wait(0.15)
        self.play(Transform(shape, Tex(n_vals[0], font_size=34).move_to(shape)), FadeOut(n_note), run_time=0.4)

        # --- the easy answer: average the rows (mean pooling)
        head3 = Text("Easiest answer: take the average", font_size=36, weight=BOLD).move_to(head2)
        mean_row = value_row(H_MEAN).move_to([-0.4, -2.0, 0])
        formula = Tex(R"\bar{h} = \frac{1}{N} \sum_{i=1}^{N} h_i", font_size=36)
        formula.next_to(mean_row, LEFT, buff=0.55)
        copies = rows.copy()
        self.play(FadeTransform(head2, head3), run_time=0.5)
        self.play(*(c.animate.move_to(mean_row).set_opacity(0.5) for c in copies), Write(formula), run_time=0.9)
        # the first column worked out
        col0 = VGroup(*(r[0] for r in rows))
        col_box = SurroundingRectangle(col0, buff=0.05).set_stroke(HIGHLIGHT, 3)
        col_calc = Tex(R"\frac{0.2 + 0.8 + 0.5}{3} = 0.5", font_size=30, fill_color=HIGHLIGHT)
        col_calc.next_to(mean_row, DOWN, buff=0.35).align_to(mean_row, LEFT)
        self.play(ShowCreation(col_box), run_time=0.4)
        self.play(ReplacementTransform(copies, mean_row), Write(col_calc), run_time=0.9)
        mean_lab = Text("mean pooling", font_size=24, fill_color=GREY_A).next_to(mean_row, RIGHT, buff=0.3)
        self.play(FadeIn(mean_lab), FadeOut(col_box), run_time=0.4)
        self.wait(0.3)
        # it fits the slot: one vector, always (1, 4)
        filled = mean_row.copy()
        self.play(filled.animate.move_to(slot), FadeOut(slot_q), run_time=0.8)
        check = Text("✓", font_size=40, fill_color=GREEN).next_to(slot, RIGHT, buff=0.2)
        self.play(FadeIn(check, scale=0.5), run_time=0.3)
        self.wait(0.5)

        # --- the catch: every token weighs the same, 1/N
        head4 = Text("...but every token counts the same", font_size=36, weight=BOLD).move_to(head3)
        weights = VGroup(*(Tex(R"\times \tfrac{1}{3}", font_size=30, fill_color=HIGHLIGHT)
                           .next_to(r, RIGHT, buff=0.25) for r in rows))
        self.play(FadeTransform(head3, head4), FadeOut(col_calc), run_time=0.5)
        self.play(LaggedStart(*(FadeIn(w, shift=0.1 * LEFT) for w in weights), lag_ratio=0.25), run_time=0.8)
        # "I" weighs as much as "love"
        self.play(Indicate(toks[0], color=HIGHLIGHT), Indicate(toks[1], color=HIGHLIGHT), run_time=0.9)
        self.wait(0.4)

        # --- teaser: what if the model learned its own summary?
        head5 = Text("What if the model learned its own summary?", font_size=36, weight=BOLD).move_to(head4)
        new_tok = RoundedRectangle(width=1.15, height=CELL_H, corner_radius=0.08)
        new_tok.set_fill(CLS_COLOR, 0.9).set_stroke(HIGHLIGHT, 3)
        new_q = Text("?", font_size=28, weight=BOLD, fill_color=BLACK).move_to(new_tok)
        new_slot = VGroup(new_tok, new_q).next_to(toks, UP, buff=0.12)
        self.play(FadeTransform(head4, head5),
                  FadeOut(VGroup(weights, formula, mean_lab, check)),
                  mean_row.animate.set_opacity(0.35), filled.animate.set_opacity(0.35),
                  run_time=0.6)
        self.play(FadeIn(new_slot, shift=0.3 * DOWN, scale=1.3), run_time=0.6)
        self.play(Transform(new_q, Text("CLS", font_size=22, weight=BOLD, fill_color=BLACK).move_to(new_tok)),
                  run_time=0.5)
        self.wait(1.5)


# ---------------------------------------------------------------------------
# 3 · BERT: the birth of [CLS], and how NSP teaches it to summarize
# ---------------------------------------------------------------------------
SEP_COLOR = GREY_C
SEG_B_COLOR = GREEN_C
TOK_STEP, TOK_W, TOK_H = 1.1, 0.98, 0.5
TOK_X0, TOK_Y = -5.75, -2.7
ENC_BOTTOM, ENC_TOP = TOK_Y + 0.5, TOK_Y + 2.0     # encoder box spans these y values
OUT_Y = ENC_TOP + 0.42                             # one output vector per token
CLF_Y = OUT_Y + 1.55                               # classifier head + probability bars


def word_token(word: str, color, x: float, text_color=BLACK) -> VGroup:
    box = RoundedRectangle(width=TOK_W, height=TOK_H, corner_radius=0.08)
    box.set_fill(color, 0.9).set_stroke(WHITE, 1)
    lab = Text(word, font_size=22 if len(word) < 6 else 19, weight=BOLD, fill_color=text_color)
    lab.move_to(box)
    if lab.get_width() > TOK_W - 0.1:
        lab.set_width(TOK_W - 0.1)
    return VGroup(box, lab).move_to([x, TOK_Y, 0])


def tok_x(i: int) -> float:
    return TOK_X0 + i * TOK_STEP


def bert_row(words) -> VGroup:
    """[CLS] / [SEP] get their own colours, everything else is a text token."""
    row = VGroup()
    for i, w in enumerate(words):
        if w == "[CLS]":
            row.add(word_token(w, CLS_COLOR, tok_x(i)))
        elif w == "[SEP]":
            row.add(word_token(w, SEP_COLOR, tok_x(i)))
        else:
            row.add(word_token(w, TEXT_COLOR, tok_x(i)))
    return row


def encoder_box(n_tokens: int) -> Rectangle:
    left, right = tok_x(0) - TOK_STEP / 2, tok_x(n_tokens - 1) + TOK_STEP / 2
    box = Rectangle(width=right - left, height=ENC_TOP - ENC_BOTTOM)
    box.move_to([(left + right) / 2, (ENC_TOP + ENC_BOTTOM) / 2, 0])
    return box.set_fill(GREY_E, 0.85).set_stroke(GREY_B, 2)


def attention_from_cls(n_tokens: int, color=CLS_COLOR, weights=None) -> VGroup:
    """Lines inside the encoder from the CLS output (top) to every input token (bottom)."""
    top = np.array([tok_x(0), ENC_TOP - 0.12, 0])
    weights = weights if weights is not None else [0.9] * n_tokens
    return VGroup(*(Line(top, [tok_x(i), ENC_BOTTOM + 0.12, 0])
                    .set_stroke(color, 1.5 + 2.5 * w, opacity=0.35 + 0.6 * w)
                    for i, w in zip(range(n_tokens), weights)))


def output_row(n_tokens: int) -> VGroup:
    outs = VGroup(*(token(GREY_B, 0.3, 0.5).move_to([tok_x(i), OUT_Y, 0]) for i in range(n_tokens)))
    outs[0].set_fill(CLS_COLOR, 1).set_stroke(HIGHLIGHT, 3)
    return outs


def prob_bars(labels, p: ValueTracker, origin, width=2.3, colors=(GREEN_C, RED_C)) -> VGroup:
    """Two horizontal probability bars (p, 1 - p), redrawn from the tracker."""
    def build():
        g = VGroup()
        for k, (lab, val) in enumerate(zip(labels, (p.get_value(), 1 - p.get_value()))):
            y = origin[1] + (0.24 - 0.48 * k)
            name = Text(lab, font_size=22).move_to([origin[0], y, 0], aligned_edge=LEFT)
            x0 = origin[0] + 1.35
            bar = Rectangle(width=max(width * val, 0.01), height=0.3).set_stroke(width=0)
            bar.set_fill(colors[k], 0.9).move_to([x0, y, 0], aligned_edge=LEFT)
            num = Text(f"{val:.2f}", font_size=20, fill_color=GREY_A).next_to(bar, RIGHT, buff=0.12)
            g.add(VGroup(name, bar, num))
        return g
    return always_redraw(build)


class BertCLS(Scene):
    """BERT puts an empty [CLS] token in front; fine-tuning reads only its output C.
    Pre-training (NSP) is what makes C a summary: only C answers IsNext / NotNext,
    so the error flows back through C and its attention to both sentences. Twist at the end."""

    def construct(self):
        # =============================== 1. the birth of [CLS]
        headline = Text("BERT (2018): put an empty token in front", font_size=36, weight=BOLD)
        headline.to_edge(UP, buff=0.45)
        words1 = ["[CLS]", "I", "love", "AI", "[SEP]"]
        row = bert_row(words1)
        self.play(FadeIn(headline), LaggedStart(*(FadeIn(t, shift=0.2 * UP) for t in row[1:4]), lag_ratio=0.15),
                  run_time=0.8)
        # [CLS] drops in at the front, [SEP] closes the sentence
        self.play(FadeIn(row[0], shift=0.6 * DOWN, scale=1.3), FadeIn(row[4], shift=0.2 * LEFT), run_time=0.7)
        cls_note = Text("[CLS] = \"classification\": no word, no meaning of its own (learned)",
                        font_size=22, fill_color=CLS_COLOR).next_to(row, DOWN, buff=0.3).align_to(row, LEFT)
        self.play(FadeIn(cls_note), Indicate(row[0], color=HIGHLIGHT), run_time=0.9)
        self.wait(0.4)

        # encoder: CLS attends to every token
        enc = encoder_box(5)
        enc_lab = Text("BERT encoder  ×12 layers", font_size=20, fill_color=GREY_A)
        enc_lab.rotate(PI / 2).next_to(enc, LEFT, buff=0.12)
        attn = attention_from_cls(5, weights=[0.5, 0.6, 1.0, 0.8, 0.3])
        outs = output_row(5)
        c_lab = Tex("C", font_size=32, fill_color=CLS_COLOR).next_to(outs[0], LEFT, buff=0.12)
        self.play(FadeIn(enc), FadeIn(enc_lab), FadeOut(cls_note), run_time=0.6)
        self.play(LaggedStart(*(ShowCreation(l) for l in attn), lag_ratio=0.12), run_time=1.0)
        attn_note = Text("self-attention: [CLS] looks at every token, layer after layer",
                         font_size=22, fill_color=GREY_A).next_to(row, DOWN, buff=0.3).align_to(row, LEFT)
        self.play(FadeIn(attn_note), run_time=0.4)
        self.play(LaggedStart(*(FadeIn(o, shift=0.2 * UP) for o in outs), lag_ratio=0.1), FadeIn(c_lab),
                  run_time=0.8)
        self.wait(0.3)

        # fine-tuning: only C goes to the classifier
        w_box = RoundedRectangle(width=1.1, height=0.9, corner_radius=0.1).set_stroke(WHITE, 2)
        w_box.set_fill(GREY_E, 1).move_to([tok_x(0), CLF_Y, 0])
        w_lab = Tex("W", font_size=34).move_to(w_box)
        up_arrow = Arrow(outs[0].get_top(), w_box.get_bottom(), buff=0.08, stroke_width=3).set_color(CLS_COLOR)
        p = ValueTracker(0.5)
        bars = prob_bars(["positive", "negative"], p, w_box.get_right() + np.array([0.6, 0, 0]))
        bars_arrow = Arrow(w_box.get_right(), w_box.get_right() + 0.55 * RIGHT, buff=0.05,
                           stroke_width=3).set_color(GREY_B)
        others_dim = VGroup(*outs[1:]).copy()
        self.play(FadeTransform(attn_note, Text("fine-tune: only C goes to the classifier", font_size=22,
                                                fill_color=GREY_A).next_to(row, DOWN, buff=0.3).align_to(row, LEFT)),
                  VGroup(*outs[1:]).animate.set_opacity(0.25), run_time=0.6)
        attn_note = self.mobjects[-1]
        self.play(GrowArrow(up_arrow), FadeIn(w_box), FadeIn(w_lab), run_time=0.6)
        self.add(bars)
        self.play(GrowArrow(bars_arrow), p.animate.set_value(0.94), run_time=1.0)
        self.wait(0.8)

        # =============================== 2. pre-training: Next Sentence Prediction
        head2 = Text("But how does C learn to summarize?  Next Sentence Prediction", font_size=34, weight=BOLD)
        head2.move_to(headline)
        self.play(FadeTransform(headline, head2), run_time=0.6)
        self.remove(bars)
        bars_static = prob_bars(["positive", "negative"], p, w_box.get_right() + np.array([0.6, 0, 0]))
        bars_static.clear_updaters()
        self.add(bars_static)
        self.play(FadeOut(VGroup(attn, attn_note, bars_static, bars_arrow)),
                  VGroup(*outs[1:]).animate.set_opacity(0.5), run_time=0.5)

        words2 = ["[CLS]", "I", "love", "AI", ".", "[SEP]", "It", "is", "fun", ".", "[SEP]"]
        row2 = bert_row(words2)
        for i in range(6, 10):   # sentence B
            row2[i][0].set_fill(SEG_B_COLOR, 0.9)
        n2 = len(words2)
        enc2 = encoder_box(n2)
        outs2 = output_row(n2)
        for o in outs2[1:]:
            o.set_opacity(0.5)
        seg_a = Text("sentence A", font_size=22, fill_color=TEXT_COLOR)
        seg_b = Text("sentence B", font_size=22, fill_color=SEG_B_COLOR)
        brace_a = Brace(VGroup(*row2[1:5]), DOWN, buff=0.08).set_color(TEXT_COLOR)
        brace_b = Brace(VGroup(*row2[6:10]), DOWN, buff=0.08).set_color(SEG_B_COLOR)
        seg_a.next_to(brace_a, DOWN, buff=0.05)
        seg_b.next_to(brace_b, DOWN, buff=0.05)
        self.play(
            *(ReplacementTransform(row[i], row2[j]) for i, j in ((0, 0), (1, 1), (2, 2), (3, 3), (4, 5))),
            *(FadeIn(row2[j], shift=0.2 * UP) for j in (4, 6, 7, 8, 9, 10)),
            Transform(enc, enc2),
            ReplacementTransform(outs, VGroup(*(outs2[j] for j in (0, 1, 2, 3, 5)))),
            *(FadeIn(outs2[j]) for j in (4, 6, 7, 8, 9, 10)),
            run_time=1.0,
        )
        self.play(GrowFromCenter(brace_a), FadeIn(seg_a), GrowFromCenter(brace_b), FadeIn(seg_b), run_time=0.6)

        # the question NSP asks; the head now answers IsNext / NotNext
        task = Text("Is B the sentence that really comes after A?", font_size=26, fill_color=WHITE)
        task.move_to([2.2, CLF_Y + 0.75, 0])
        p.set_value(0.5)
        nsp_labels = ["IsNext", "NotNext"]
        bars2 = prob_bars(nsp_labels, p, w_box.get_right() + np.array([0.6, 0, 0]))
        bars_arrow2 = bars_arrow.copy()
        w2 = Tex(R"W \in \mathbb{R}^{2 \times 768}", font_size=26).next_to(w_box, UP, buff=0.12)
        self.play(FadeIn(task), FadeIn(w2), run_time=0.6)
        attn2 = attention_from_cls(n2, weights=[0.4, 0.5, 0.8, 0.7, 0.3, 0.3, 0.6, 0.5, 0.9, 0.3, 0.3])
        self.play(LaggedStart(*(ShowCreation(l) for l in attn2), lag_ratio=0.06), run_time=0.9)
        self.add(bars2)
        self.play(GrowArrow(bars_arrow2), p.animate.set_value(0.92), run_time=0.9)
        truth = Text("answer: IsNext  ✓", font_size=24, fill_color=GREEN)
        truth.move_to(task.get_left() + 0.8 * DOWN, aligned_edge=LEFT)
        self.play(FadeIn(truth), run_time=0.4)
        self.wait(0.7)

        # half the time B is a random sentence: early in training the model gets it wrong
        rand_words = ["The", "cat", "sat", "."]
        new_b = VGroup(*(word_token(w, SEG_B_COLOR, tok_x(6 + k)) for k, w in enumerate(rand_words)))
        truth2 = Text("answer: NotNext", font_size=24, fill_color=RED_B).move_to(truth, aligned_edge=LEFT)
        self.play(*(FadeTransform(row2[6 + k], new_b[k]) for k in range(4)),
                  FadeOut(truth), FadeOut(attn2), p.animate.set_value(0.5), run_time=0.8)
        for k in range(4):
            row2.submobjects[6 + k] = new_b[k]
        rand_note = Text("(half the time, B is a random sentence)", font_size=20, fill_color=GREY_A)
        rand_note.next_to(task, DOWN, buff=0.15).align_to(task, LEFT)
        self.play(FadeIn(rand_note), run_time=0.4)
        attn2 = attention_from_cls(n2, weights=[0.3] * n2)
        self.play(LaggedStart(*(ShowCreation(l) for l in attn2), lag_ratio=0.06),
                  p.animate.set_value(0.7), run_time=1.0)
        wrong = Text("✗", font_size=32, fill_color=RED).next_to(bars2, RIGHT, buff=0.3).set_y(w_box.get_y())
        self.play(FadeIn(truth2), FadeIn(wrong, scale=0.5), run_time=0.5)

        # the error flows back: bars -> W -> C -> down CLS's attention to BOTH sentences
        path = VMobject().set_points_as_corners([
            bars2.get_left() + 0.1 * RIGHT, w_box.get_center(), outs2[0].get_center(),
            np.array([tok_x(0), ENC_TOP - 0.12, 0]),
        ])
        flow_note = Text("the error flows back only through C", font_size=24, fill_color=RED_B)
        flow_note.move_to(task.get_left() + 1.35 * DOWN, aligned_edge=LEFT)
        self.play(ShowPassingFlash(path.copy().set_stroke(RED, 8), time_width=0.6),
                  FadeIn(flow_note), run_time=1.0)
        self.play(*(l.animate.set_stroke(RED, 4, opacity=0.9) for l in attn2),
                  LaggedStart(*(Indicate(row2[i], color=RED_B, scale_factor=1.08) for i in range(1, 10)),
                              lag_ratio=0.05),
                  run_time=1.2)
        read_both = Text("...so C must read both sentences to get it right", font_size=24, fill_color=HIGHLIGHT)
        read_both.move_to(flow_note, aligned_edge=LEFT)
        self.play(FadeTransform(flow_note, read_both), run_time=0.5)
        # after training: attention spreads over A and B, and the answer flips
        attn_trained = attention_from_cls(n2, weights=[0.3, 0.6, 0.8, 0.9, 0.3, 0.4, 0.7, 0.9, 0.8, 0.3, 0.4])
        self.play(Transform(attn2, attn_trained), p.animate.set_value(0.12),
                  FadeTransform(wrong, Text("✓", font_size=32, fill_color=GREEN).move_to(wrong)),
                  run_time=1.2)
        mlm = Text("(the other positions learn at the same time: fill in [MASK] words, MLM)",
                   font_size=20, fill_color=GREY_B).to_edge(DOWN, buff=0.2)
        self.play(FadeIn(mlm), run_time=0.5)
        self.wait(1.2)

        # =============================== 3. twist
        bars2.clear_updaters()
        head3 = Text("Twist", font_size=40, weight=BOLD, fill_color=HIGHLIGHT).move_to(head2)
        everything = Group(*(m for m in self.mobjects if m is not head2))
        self.play(FadeTransform(head2, head3), FadeOut(everything), run_time=0.7)

        def card(title, body, color):
            t = Text(title, font_size=30, weight=BOLD, fill_color=color)
            b = Text(body, font_size=24, fill_color=GREY_A)
            g = VGroup(t, b).arrange(DOWN, buff=0.25, aligned_edge=LEFT)
            frame = SurroundingRectangle(g, buff=0.35).set_stroke(color, 2).set_fill(GREY_E, 0.6)
            return VGroup(frame, g)

        c1 = card("RoBERTa (2019)", "Dropped NSP altogether.\nResults did not get worse.", BLUE_B)
        c2 = card("Sentence-BERT (2019)", "Raw [CLS], without fine-tuning,\nmakes a weak sentence vector.\nIt takes the mean instead.", ORANGE)
        cards = VGroup(c1, c2).arrange(RIGHT, buff=0.6, aligned_edge=UP).move_to(0.6 * UP)
        self.play(FadeIn(c1, shift=0.2 * UP), run_time=0.6)
        self.wait(0.6)
        self.play(FadeIn(c2, shift=0.2 * UP), run_time=0.6)
        self.wait(0.8)
        moral = Text("A summary token only summarizes what it is trained to.", font_size=32, weight=BOLD)
        moral.next_to(cards, DOWN, buff=0.7)
        self.play(Write(moral), run_time=1.2)
        self.wait(2.0)


# ---------------------------------------------------------------------------
# 4 · ViT: the same CLS trick, on image patches
# ---------------------------------------------------------------------------
def vlm_cat_colors() -> list[list[str]]:
    """The 12×12 image of the VLM video (its pixel-art cat, or videos/vlm/assets/image.png)."""
    import sys
    vlm_dir = str(Path(__file__).resolve().parents[1] / "vlm")
    if vlm_dir not in sys.path:
        sys.path.insert(0, vlm_dir)
    from vlm_overview import get_image_colors
    return get_image_colors()


def pixel_square(color, size) -> Square:
    return Square(size).set_fill(color, 1).set_stroke(GREY_D, 0.5)


def patch_token(colors16, x: float) -> VGroup:
    """A token slot holding a 4×4 patch (box + 16 pixels)."""
    box = RoundedRectangle(width=TOK_W, height=TOK_H, corner_radius=0.08)
    box.set_fill(VISION_COLOR, 0.9).set_stroke(WHITE, 1)
    px = VGroup(*(pixel_square(c, 0.105) for c in colors16)).arrange_in_grid(4, 4, buff=0)
    return VGroup(box, px.move_to(box)).move_to([x, TOK_Y, 0])


class ViTCLS(Scene):
    """Same layout as BertCLS: words are swapped for 9 image patches, the rest is unchanged.
    Ends on the ViT appendix result: averaging the patch outputs works about as well."""

    def construct(self):
        headline = Text("ViT (2020): the same trick, on image patches", font_size=36, weight=BOLD)
        headline.to_edge(UP, buff=0.45)

        # --- 12×12 image, cut into 3×3 patches of 4×4 pixels
        colors = vlm_cat_colors()
        px = 0.19
        cat = VGroup(*(pixel_square(colors[i][j], px) for i in range(12) for j in range(12)))
        cat.arrange_in_grid(12, 12, buff=0).move_to([3.9, 1.15, 0])
        cut = VGroup()
        for k in (1, 2):
            x = cat.get_left()[0] + k * 4 * px
            y = cat.get_top()[1] - k * 4 * px
            cut.add(Line([x, cat.get_top()[1], 0], [x, cat.get_bottom()[1], 0]))
            cut.add(Line([cat.get_left()[0], y, 0], [cat.get_right()[0], y, 0]))
        cut.set_stroke(WHITE, 3)
        self.play(FadeIn(headline), FadeIn(cat, scale=0.9), run_time=0.8)
        self.play(ShowCreation(cut), run_time=0.6)

        # --- each patch flies down into a token slot; [CLS] drops in front, just like BERT
        def patch_pixels(pr, pc):
            return VGroup(*(cat[(pr * 4 + i) * 12 + pc * 4 + j] for i in range(4) for j in range(4)))

        patches = [patch_pixels(pr, pc) for pr in range(3) for pc in range(3)]
        slots = VGroup(*(patch_token([sq.get_fill_color() for sq in p], tok_x(k + 1))
                         for k, p in enumerate(patches)))
        cls_tok = word_token("[CLS]", CLS_COLOR, tok_x(0))
        self.play(LaggedStart(*(AnimationGroup(FadeIn(s[0]), ReplacementTransform(p.copy(), s[1]))
                                for p, s in zip(patches, slots)), lag_ratio=0.12),
                  cat.animate.set_opacity(0.35), FadeOut(cut), run_time=1.8)
        self.play(FadeIn(cls_tok, shift=0.6 * DOWN, scale=1.3), run_time=0.6)
        rhyme = Text("BERT: words → tokens.   ViT: 9 patches → tokens.   [CLS] stays in front.",
                     font_size=22, fill_color=GREY_A).next_to(slots, DOWN, buff=0.3).align_to(cls_tok, LEFT)
        self.play(FadeIn(rhyme), run_time=0.5)
        self.wait(0.6)

        # --- encoder, CLS attention, outputs, C -> head
        n = 10
        enc = encoder_box(n)
        enc_lab = Text("ViT encoder  ×12 layers", font_size=20, fill_color=GREY_A)
        enc_lab.rotate(PI / 2).next_to(enc, LEFT, buff=0.12)
        attn = attention_from_cls(n, weights=[0.3, 0.2, 0.7, 0.3, 0.8, 1.0, 0.6, 0.3, 0.7, 0.2])
        outs = output_row(n)
        c_lab = Tex("C", font_size=32, fill_color=CLS_COLOR).next_to(outs[0], LEFT, buff=0.12)
        self.play(FadeIn(enc), FadeIn(enc_lab), FadeOut(cat), run_time=0.6)
        self.play(LaggedStart(*(ShowCreation(l) for l in attn), lag_ratio=0.08), run_time=1.0)
        self.play(LaggedStart(*(FadeIn(o, shift=0.2 * UP) for o in outs), lag_ratio=0.06), FadeIn(c_lab),
                  run_time=0.8)

        w_box = RoundedRectangle(width=1.1, height=0.9, corner_radius=0.1).set_stroke(WHITE, 2)
        w_box.set_fill(GREY_E, 1).move_to([tok_x(0), CLF_Y, 0])
        w_lab = Tex("W", font_size=34).move_to(w_box)
        head_lab = Text("classification head", font_size=20, fill_color=GREY_A).next_to(w_box, UP, buff=0.12)
        head_lab.align_to(w_box, LEFT)
        up_arrow = Arrow(outs[0].get_top(), w_box.get_bottom(), buff=0.08, stroke_width=3).set_color(CLS_COLOR)
        bars_arrow = Arrow(w_box.get_right(), w_box.get_right() + 0.55 * RIGHT, buff=0.05,
                           stroke_width=3).set_color(GREY_B)
        p = ValueTracker(0.5)
        bars = prob_bars(["cat", "dog"], p, w_box.get_right() + np.array([0.6, 0, 0]))
        self.play(VGroup(*outs[1:]).animate.set_opacity(0.25),
                  FadeTransform(rhyme, Text("only C goes to the head (same as BERT)", font_size=22,
                                            fill_color=GREY_A).move_to(rhyme, aligned_edge=LEFT)),
                  run_time=0.5)
        rhyme = self.mobjects[-1]
        self.play(GrowArrow(up_arrow), FadeIn(w_box), FadeIn(w_lab), FadeIn(head_lab), run_time=0.6)
        self.add(bars)
        self.play(GrowArrow(bars_arrow), p.animate.set_value(0.93), run_time=1.0)
        self.wait(0.8)

        # --- footnote from the ViT paper: do we even need CLS?
        head2 = Text("Do we even need [CLS]?", font_size=36, weight=BOLD).move_to(headline)
        self.play(FadeTransform(headline, head2), VGroup(*outs[1:]).animate.set_opacity(0.9),
                  outs[0].animate.set_opacity(0.4), FadeOut(rhyme), run_time=0.6)
        mean_sq = token(GREY_B, 0.42, 1).set_stroke(HIGHLIGHT, 3).move_to([2.6, CLF_Y, 0])
        mean_lab = Text("mean of the 9 patch outputs", font_size=22, fill_color=GREY_A)
        mean_lab.next_to(mean_sq, DOWN, buff=0.15)
        copies = VGroup(*(o.copy() for o in outs[1:]))
        self.play(*(c.animate.move_to(mean_sq).set_opacity(0.3) for c in copies), run_time=0.9)
        self.play(ReplacementTransform(copies, mean_sq), FadeIn(mean_lab), run_time=0.5)
        gap_lab = Text("global average pooling (GAP)", font_size=24, weight=BOLD).next_to(mean_sq, UP, buff=0.2)
        approx = Text("≈ about as accurate as [CLS]", font_size=26, fill_color=HIGHLIGHT)
        approx.next_to(mean_sq, RIGHT, buff=0.35)
        self.play(FadeIn(gap_lab), Write(approx), run_time=0.9)
        note = Text("ViT paper, appendix: both work, they just need different learning rates",
                    font_size=22, fill_color=GREY_A).next_to(slots, DOWN, buff=0.3).align_to(cls_tok, LEFT)
        self.play(FadeIn(note), run_time=0.5)
        self.wait(0.8)
        moral = Text("[CLS] here is a convention carried over from BERT, not a necessity",
                     font_size=26, weight=BOLD, fill_color=WHITE).to_edge(DOWN, buff=0.25)
        self.play(FadeTransform(note, moral), run_time=0.7)
        self.wait(2.0)


# ---------------------------------------------------------------------------
# 5 · CLIP: image CLS + text EOS, trained to match (contrastive)
# ---------------------------------------------------------------------------
PALE_SKY = "#CFE6F2"
TREE_PIXELS = [
    "BBBBBBBBBBBB",
    "BBBBGGGGBBBB",
    "BBBGGGGGGBBB",
    "BBGGGLGGGGBB",
    "BBGGGGGGLGBB",
    "BBGLGGGGGGBB",
    "BBBGGGGGGBBB",
    "BBBBGGGGBBBB",
    "BBBBBTTBBBBB",
    "BBBBBTTBBBBB",
    "BBBBBTTBBBBB",
    "HHHHHHHHHHHH",
]
SUN_PIXELS = [
    "BBBBBBBBBBBB",
    "BBYBBBBBBYBB",
    "BBBYBBBBYBBB",
    "BBBBSSSSBBBB",
    "BBBSSSSSSBBB",
    "BYBSSSSSSBYB",
    "BBBSSSSSSBBB",
    "BBBBSSSSBBBB",
    "BBBYBBBBYBBB",
    "BBYBBBBBBYBB",
    "BBBBBBBBBBBB",
    "BBBBBBBBBBBB",
]
ART_COLORS = {"B": PALE_SKY, "G": "#5DAE5B", "L": "#8FD18A", "T": "#8B5A2B", "H": "#7CC06F",
              "S": "#FFD23F", "Y": "#FFB703"}
CONCEPTS = ["a pink cat", "a green tree", "a yellow sun"]
CONCEPT_COLORS = ["#F7A8C8", GREEN_C, "#FFD23F"]
# angles (degrees) of the image / text vectors in the toy 2-D embedding space, before and after training
IMG_ANGLES = ([20, 150, 265], [90, 210, 330])
TXT_ANGLES = ([205, 300, 55], [90, 210, 330])


def pixel_image(colors, size: float) -> VGroup:
    n = len(colors)
    img = VGroup(*(pixel_square(colors[i][j], size / n) for i in range(n) for j in range(n)))
    return img.arrange_in_grid(n, n, buff=0)


def art_colors(rows) -> list[list[str]]:
    return [[ART_COLORS[ch] for ch in r] for r in rows]


def small_token(color, label: str | None = None, size=0.34) -> VGroup:
    sq = token(color, size, 0.95)
    if label is None:
        return VGroup(sq)
    lab = Text(label, font_size=16, fill_color=GREY_A).next_to(sq, DOWN, buff=0.08)
    return VGroup(sq, lab)


def mask_matrix(allowed: np.ndarray, labels, cell=0.5) -> VGroup:
    """Attention mask: row i = query token i, lit cells = tokens it may look at."""
    n = len(labels)
    cells = VGroup()
    for i in range(n):
        for j in range(n):
            sq = Square(cell).set_stroke(GREY_C, 1)
            sq.set_fill(VISION_COLOR if allowed[i, j] else GREY_E, 0.9 if allowed[i, j] else 0.6)
            cells.add(sq)
    cells.arrange_in_grid(n, n, buff=0)
    rows_lab = VGroup(*(Text(l, font_size=18, fill_color=GREY_A).next_to(cells[i * n], LEFT, buff=0.12)
                        for i, l in enumerate(labels)))
    cols_lab = VGroup(*(Text(l, font_size=15, fill_color=GREY_B).next_to(cells[j], UP, buff=0.1)
                        for j, l in enumerate(labels)))
    return VGroup(cells, rows_lab, cols_lab)


def mask_row(m: VGroup, i: int) -> VGroup:
    n = len(m[1])
    return VGroup(*m[0][i * n:(i + 1) * n])


class CLIPContrastive(Scene):
    """CLIP: image vector = ViT's CLS output, text vector = the LAST token (EOS), because the text
    encoder has a causal mask. Then 3 images × 3 captions: the similarity matrix is computed live
    from the vectors' angles, so training (aligning the vectors) lights up the diagonal."""

    def construct(self):
        # =============================== 1. two encoders, two different summary tokens
        headline = Text("CLIP (2021): two encoders, one shared space", font_size=36, weight=BOLD)
        headline.to_edge(UP, buff=0.45)
        y_img, y_txt = 1.35, -1.45
        cat = pixel_image(vlm_cat_colors(), 1.3).move_to([-5.7, y_img, 0])
        cap = Text("\"a pink cat\"", font_size=28, fill_color=TEXT_COLOR).move_to([-5.7, y_txt, 0])

        def encoder(label, y):
            box = RoundedRectangle(width=2.4, height=1.05, corner_radius=0.12)
            box.set_fill(GREY_E, 1).set_stroke(GREY_B, 2).move_to([-2.85, y, 0])
            return VGroup(box, Text(label, font_size=22).move_to(box))

        enc_i = encoder("image encoder\n(ViT)", y_img)
        enc_t = encoder("text encoder\n(Transformer)", y_txt)
        outs_i = VGroup(small_token(CLS_COLOR, "CLS"), *(small_token(VISION_COLOR, f"p{k}") for k in range(1, 5)))
        outs_t = VGroup(*(small_token(TEXT_COLOR, w) for w in ["SOS", "a", "pink", "cat", "EOS"]))
        for outs, y in ((outs_i, y_img), (outs_t, y_txt)):
            outs.arrange(RIGHT, buff=0.14, aligned_edge=UP).move_to([0.45, y - 0.1, 0])
        arrows = VGroup(
            Arrow(cat.get_right(), enc_i.get_left(), buff=0.15, stroke_width=3),
            Arrow(enc_i.get_right(), outs_i.get_left(), buff=0.15, stroke_width=3),
            Arrow(cap.get_right(), enc_t.get_left(), buff=0.15, stroke_width=3),
            Arrow(enc_t.get_right(), outs_t.get_left(), buff=0.15, stroke_width=3),
        ).set_color(GREY_B)

        def vec_chip(label, color, y):
            box = RoundedRectangle(width=2.1, height=0.62, corner_radius=0.15).set_fill(color, 0.9)
            box.set_stroke(WHITE, 1.5).move_to([4.9, y, 0])
            return VGroup(box, Text(label, font_size=24, weight=BOLD, fill_color=BLACK).move_to(box))

        vec_i = vec_chip("image vector", CLS_COLOR, y_img)
        vec_t = vec_chip("text vector", TEXT_COLOR, y_txt)
        self.play(FadeIn(headline), FadeIn(cat), FadeIn(cap), run_time=0.7)
        self.play(GrowArrow(arrows[0]), GrowArrow(arrows[2]), FadeIn(enc_i), FadeIn(enc_t), run_time=0.7)
        self.play(GrowArrow(arrows[1]), GrowArrow(arrows[3]),
                  LaggedStart(*(FadeIn(o) for o in outs_i), lag_ratio=0.1),
                  LaggedStart(*(FadeIn(o) for o in outs_t), lag_ratio=0.1), run_time=0.9)
        # image: take the FIRST token (CLS)
        outs_i[0][0].set_stroke(HIGHLIGHT, 3)
        pick_i = CurvedArrow(outs_i[0][0].get_top(), vec_i.get_top(), angle=-PI / 3).set_color(CLS_COLOR)
        lab_i = Text("first token (CLS)", font_size=22, fill_color=CLS_COLOR).next_to(pick_i, UP, buff=0.08)
        self.play(ShowCreation(pick_i), FadeIn(vec_i), FadeIn(lab_i), run_time=0.9)
        # text: take the LAST token (EOS)
        outs_t[-1][0].set_stroke(HIGHLIGHT, 3)
        pick_t = CurvedArrow(outs_t[-1][0].get_bottom(), vec_t.get_bottom(), angle=PI / 2).set_color(TEXT_COLOR)
        lab_t = Text("last token (EOS)", font_size=22, fill_color=TEXT_COLOR).next_to(pick_t, DOWN, buff=0.08)
        self.play(ShowCreation(pick_t), FadeIn(vec_t), FadeIn(lab_t), run_time=0.9)
        why = Text("Image: the FIRST token.  Text: the LAST one.  Why?", font_size=28, fill_color=HIGHLIGHT)
        why.move_to([0, (y_img + y_txt) / 2, 0])
        self.play(FadeIn(why, scale=1.1), run_time=0.6)
        self.wait(1.0)

        # =============================== 2. no mask vs causal mask
        head2 = Text("The text encoder has a causal mask", font_size=36, weight=BOLD).move_to(headline)
        part1 = Group(cat, cap, enc_i, enc_t, outs_i, outs_t, arrows, vec_i, vec_t, pick_i, pick_t, lab_i, lab_t, why)
        self.play(FadeTransform(headline, head2), FadeOut(part1), run_time=0.7)
        n = 5
        full = np.ones((n, n), bool)
        causal = np.tril(np.ones((n, n), bool))
        m_full = mask_matrix(full, ["[CLS]", "p1", "p2", "p3", "p4"]).move_to([-3.4, -0.35, 0])
        m_causal = mask_matrix(causal, ["[SOS]", "a", "pink", "cat", "[EOS]"]).move_to([3.0, -0.35, 0])

        def title(main, sub, m):
            t = VGroup(Text(main, font_size=26, weight=BOLD), Text(sub, font_size=20, fill_color=GREY_A))
            return t.arrange(DOWN, buff=0.1).next_to(m, UP, buff=0.35)

        t_full = title("no mask: everyone sees everyone", "BERT, ViT, CLIP image encoder", m_full)
        t_causal = title("causal mask: only look back", "CLIP text encoder, GPT", m_causal)
        self.play(FadeIn(t_full), FadeIn(m_full), run_time=0.8)
        self.play(FadeIn(t_causal), FadeIn(m_causal), run_time=0.8)
        # left: the first row already sees all 5 tokens -> a summary can sit up front
        box_l = SurroundingRectangle(mask_row(m_full, 0), buff=0.04).set_stroke(HIGHLIGHT, 4)
        tag_l = Text("sees all 5  ✓", font_size=22, fill_color=GREEN).next_to(box_l, RIGHT, buff=0.2)
        self.play(ShowCreation(box_l), FadeIn(tag_l), run_time=0.6)
        self.wait(0.5)
        # right: the first row sees only itself; only the last row sees everything
        box_r = SurroundingRectangle(mask_row(m_causal, 0), buff=0.04).set_stroke(HIGHLIGHT, 4)
        tag_r = Text("sees only itself  ✗", font_size=22, fill_color=RED_B).next_to(box_r, RIGHT, buff=0.2)
        self.play(ShowCreation(box_r), FadeIn(tag_r), run_time=0.6)
        self.wait(0.6)
        box_r2 = SurroundingRectangle(mask_row(m_causal, n - 1), buff=0.04).set_stroke(HIGHLIGHT, 4)
        tag_r2 = Text("sees all 5  ✓", font_size=22, fill_color=GREEN).next_to(box_r2, RIGHT, buff=0.2)
        self.play(Transform(box_r, box_r2), FadeTransform(tag_r, tag_r2), run_time=0.9)
        rule = Text("so the summary goes where the token can see everything: the end",
                    font_size=24, fill_color=HIGHLIGHT).to_edge(DOWN, buff=0.75)
        self.play(FadeIn(rule), run_time=0.5)
        self.wait(0.6)
        foot = Text("(Why a mask? CLIP kept a GPT-style text encoder, so a language model could be plugged in later.)",
                    font_size=18, fill_color=GREY_B).to_edge(DOWN, buff=0.3)
        self.play(FadeIn(foot), run_time=0.5)
        self.wait(1.2)

        # =============================== 3. contrastive training
        head3 = Text("Training: match each image to its caption", font_size=36, weight=BOLD).move_to(head2)
        part2 = VGroup(m_full, m_causal, t_full, t_causal, box_l, tag_l, box_r, tag_r2, rule, foot)
        self.play(FadeTransform(head2, head3), FadeOut(part2), run_time=0.7)

        t = ValueTracker(0.0)

        def angle(table, k):
            a0, a1 = table[0][k], table[1][k]
            return np.deg2rad(a0 + (a1 - a0) * t.get_value())

        def sim(i, j):
            return float(np.cos(angle(IMG_ANGLES, i) - angle(TXT_ANGLES, j)))

        cw, ch = 1.3, 0.85
        m_center = np.array([-1.6, -0.75, 0])

        def cell_pos(i, j):
            return m_center + np.array([(j - 1) * cw, (1 - i) * ch, 0])

        imgs = VGroup(
            pixel_image(vlm_cat_colors(), 0.68),
            pixel_image(art_colors(TREE_PIXELS), 0.68),
            pixel_image(art_colors(SUN_PIXELS), 0.68),
        )
        for i, im in enumerate(imgs):
            im.move_to(cell_pos(i, 0) + np.array([-cw / 2 - 0.55, 0, 0]))
        caps = VGroup(*(Text(c, font_size=20, fill_color=col).move_to(cell_pos(0, j) + np.array([0, ch / 2 + 0.3, 0]))
                        for j, (c, col) in enumerate(zip(CONCEPTS, CONCEPT_COLORS))))
        legend_rows = Text("images (CLS)", font_size=18, fill_color=CLS_COLOR).next_to(imgs, UP, buff=0.55)
        legend_rows.shift(0.1 * LEFT)
        legend_cols = Text("captions (EOS)", font_size=18, fill_color=TEXT_COLOR).next_to(caps, UP, buff=0.15)

        def build_matrix():
            g = VGroup()
            for i in range(3):
                for j in range(3):
                    v = sim(i, j)
                    sq = Rectangle(width=cw, height=ch).move_to(cell_pos(i, j))
                    col = interpolate_color(RED_E, GREEN_D, (v + 1) / 2)
                    sq.set_fill(col, 0.85).set_stroke(WHITE if i == j else GREY_C, 3 if i == j else 1)
                    g.add(sq, Text(f"{v:+.2f}", font_size=22).move_to(sq))
            return g

        matrix = always_redraw(build_matrix)
        sim_lab = Text("similarity = cos(angle)", font_size=18, fill_color=GREY_A)
        sim_lab.next_to(matrix, DOWN, buff=0.2)

        # toy 2-D embedding space: solid arrows = images, dashed = captions
        c0 = np.array([4.6, -0.6, 0])
        r = 1.65
        circle = Circle(radius=r).move_to(c0).set_stroke(GREY_D, 2)
        space_lab = Text("shared space (toy 2-D)", font_size=20, fill_color=GREY_A).next_to(circle, UP, buff=0.2)

        def build_vectors():
            g = VGroup()
            for k in range(3):
                ai, at = angle(IMG_ANGLES, k), angle(TXT_ANGLES, k)
                g.add(Arrow(c0, c0 + r * np.array([np.cos(ai), np.sin(ai), 0]), buff=0,
                            stroke_width=5).set_color(CONCEPT_COLORS[k]))
                tip = c0 + 0.92 * r * np.array([np.cos(at), np.sin(at), 0])
                g.add(DashedLine(c0, tip, dash_length=0.08).set_stroke(CONCEPT_COLORS[k], 3))
                g.add(Dot(tip, radius=0.06, fill_color=CONCEPT_COLORS[k]))
            return g

        vectors = always_redraw(build_vectors)
        key = VGroup(
            VGroup(Line(ORIGIN, 0.4 * RIGHT).set_stroke(WHITE, 4), Text("image", font_size=18)).arrange(RIGHT, buff=0.1),
            VGroup(DashedLine(ORIGIN, 0.4 * RIGHT, dash_length=0.06).set_stroke(WHITE, 3),
                   Text("caption", font_size=18)).arrange(RIGHT, buff=0.1),
        ).arrange(RIGHT, buff=0.35).next_to(circle, DOWN, buff=0.25)

        self.play(LaggedStart(*(FadeIn(im) for im in imgs), lag_ratio=0.15),
                  LaggedStart(*(FadeIn(c) for c in caps), lag_ratio=0.15),
                  FadeIn(legend_rows), FadeIn(legend_cols), run_time=0.9)
        self.add(matrix)
        self.play(FadeIn(sim_lab), FadeIn(circle), FadeIn(space_lab), FadeIn(key), run_time=0.6)
        self.add(vectors)
        self.wait(0.8)
        goal = Text("pull the matching pairs together (diagonal ↑), push the rest apart (↓)",
                    font_size=24, fill_color=HIGHLIGHT).to_edge(DOWN, buff=0.3)
        self.play(FadeIn(goal), run_time=0.5)
        self.play(t.animate.set_value(1.0), run_time=3.5, rate_func=smooth)
        matrix.clear_updaters()
        vectors.clear_updaters()
        self.wait(0.6)

        # the payoff: the cat's CLS vector now points where "a pink cat" points
        cat_cell = SurroundingRectangle(matrix[0], buff=0.03).set_stroke(HIGHLIGHT, 5)
        payoff = Text("the image's CLS vector now lands next to its caption's vector",
                      font_size=24, fill_color=WHITE).move_to(goal)
        self.play(ShowCreation(cat_cell), Indicate(imgs[0], color=HIGHLIGHT),
                  Indicate(caps[0], color=HIGHLIGHT), FadeTransform(goal, payoff), run_time=1.0)
        self.wait(2.0)


# ---------------------------------------------------------------------------
# 6 · LLaVA: a summary can't say WHERE, so keep every patch token
# ---------------------------------------------------------------------------
SKY_PIXELS = ["B" * 12] * 12
GRASS_PIXELS = ["HHHHHHHHHHHH", "HLHHHHLHHHHL", "HHHHLHHHHLHH"] * 4
# a 3×3 "photo" whose patches are whole pictures, so each patch token has an obvious meaning
SCENE = [["sky", "sky", "sun"],
         ["tree", "cat", "sky"],
         ["grass", "grass", "grass"]]


def scene_patch_colors(name: str):
    if name == "cat":
        return vlm_cat_colors()
    return art_colors({"sky": SKY_PIXELS, "sun": SUN_PIXELS, "tree": TREE_PIXELS, "grass": GRASS_PIXELS}[name])


class LLaVADropsCLS(Scene):
    """Ask "what is to the left of the cat?". One CLS vector knows what is in the picture but not
    where; LLaVA drops CLS and hands every patch token, in order, to the LLM. Real size: 576 tokens."""

    def construct(self):
        headline = Text("LLaVA (2023): a question one vector can't answer", font_size=36, weight=BOLD)
        headline.to_edge(UP, buff=0.45)
        cell = 0.9
        photo = Group(*(pixel_image(scene_patch_colors(SCENE[r][c]), cell) for r in range(3) for c in range(3)))
        photo.arrange_in_grid(3, 3, buff=0.04).move_to([-4.9, 0.55, 0])
        question = Text("Q: What is to the LEFT of the cat?", font_size=30, fill_color=HIGHLIGHT)
        question.move_to([1.6, 2.45, 0])
        self.play(FadeIn(headline), FadeIn(photo, scale=0.95), run_time=0.8)
        self.play(Write(question), run_time=0.9)
        self.wait(0.4)

        # LLM on the right, tall enough to take both routes
        llm = RoundedRectangle(width=1.4, height=3.6, corner_radius=0.15).move_to([2.4, -0.65, 0])
        llm.set_fill(GREY_E, 1).set_stroke(GREY_B, 2)
        llm_lab = Text("LLM", font_size=30, weight=BOLD).move_to(llm)
        y1, y2 = 0.55, -1.85

        # =============================== route 1: squeeze everything into one CLS vector
        r1 = Text("one summary vector (CLS)", font_size=22, fill_color=CLS_COLOR).move_to([-1.55, y1 + 0.75, 0])
        cls_sq = token(CLS_COLOR, 0.5, 1).set_stroke(HIGHLIGHT, 3).move_to([-1.55, y1, 0])
        copies = Group(*(p.copy() for p in photo))
        self.play(FadeIn(llm), FadeIn(llm_lab), FadeIn(r1), run_time=0.6)
        self.play(*(c.animate.scale(0.2).move_to(cls_sq).set_opacity(0.2) for c in copies), run_time=1.0)
        self.remove(copies)
        self.add(cls_sq)
        knows = Text("cat, tree, sun, sky, grass", font_size=20, fill_color=GREY_A).next_to(cls_sq, DOWN, buff=0.15)
        a1 = Arrow(cls_sq.get_right(), [llm.get_left()[0], y1, 0], buff=0.12, stroke_width=3).set_color(GREY_B)
        self.play(FadeIn(knows), GrowArrow(a1), run_time=0.7)
        ans1 = Text("\"...somewhere?\"", font_size=26, fill_color=RED_B).move_to([4.75, y1, 0])
        why1 = Text("knows WHAT, not WHERE", font_size=20, fill_color=RED_B).next_to(ans1, DOWN, buff=0.12)
        self.play(FadeIn(ans1, shift=0.2 * RIGHT), FadeIn(why1), run_time=0.7)
        self.wait(1.8)

        # =============================== route 2 (LLaVA): drop CLS, pass all 9 patch tokens in order
        cross = VGroup(Line(UL, DR), Line(UR, DL)).set_stroke(RED, 5).set_height(0.6).move_to(cls_sq)
        r2 = Text("LLaVA: drop CLS, keep all 9 patch tokens", font_size=22, fill_color=VISION_COLOR)
        self.play(ShowCreation(cross), Group(r1, cls_sq, knows, a1, ans1, why1).animate.set_opacity(0.35),
                  run_time=0.6)
        slots = VGroup()
        for k in range(9):
            box = RoundedRectangle(width=0.62, height=0.62, corner_radius=0.06)
            slots.add(box.set_fill(VISION_COLOR, 0.9).set_stroke(WHITE, 1))
        slots.arrange(RIGHT, buff=0.06).move_to([-3.25, y2, 0])
        idx = VGroup(*(Text(str(k + 1), font_size=16, fill_color=GREY_A).next_to(s, DOWN, buff=0.08)
                       for k, s in enumerate(slots)))
        r2.next_to(slots, UP, buff=0.25).align_to(slots, LEFT)
        thumbs = Group(*(p.copy() for p in photo))
        self.play(FadeIn(r2), LaggedStart(*(FadeIn(s) for s in slots), lag_ratio=0.05), run_time=0.6)
        self.play(LaggedStart(*(t.animate.set_height(0.5).move_to(s) for t, s in zip(thumbs, slots)),
                              lag_ratio=0.1), FadeIn(idx), run_time=1.6)
        mlp = RoundedRectangle(width=0.95, height=0.62, corner_radius=0.08).set_fill(GREY_E, 1).set_stroke(GREY_B, 2)
        mlp.move_to([0.65, y2, 0])
        mlp_lab = Text("MLP", font_size=20).move_to(mlp)
        a2 = Arrow(slots.get_right(), mlp.get_left(), buff=0.1, stroke_width=3).set_color(GREY_B)
        a3 = Arrow(mlp.get_right(), [llm.get_left()[0], y2, 0], buff=0.1, stroke_width=3).set_color(GREY_B)
        self.play(GrowArrow(a2), FadeIn(mlp), FadeIn(mlp_lab), GrowArrow(a3), run_time=0.7)
        # the order keeps the layout: token 4 (tree) comes right before token 5 (cat) in the same row
        hl = VGroup(SurroundingRectangle(slots[3], buff=0.05).set_stroke(GREEN, 4),
                    SurroundingRectangle(slots[4], buff=0.05).set_stroke(HIGHLIGHT, 4))
        hl_photo = VGroup(SurroundingRectangle(photo[3], buff=0.02).set_stroke(GREEN, 4),
                          SurroundingRectangle(photo[4], buff=0.02).set_stroke(HIGHLIGHT, 4))
        order_note = Text("token order = patch position: 4 (tree) sits just left of 5 (cat)",
                          font_size=22, fill_color=GREY_A).to_edge(DOWN, buff=0.35)
        self.play(ShowCreation(hl), ShowCreation(hl_photo), FadeIn(order_note), run_time=0.8)
        ans2 = Text("\"A tree.\"", font_size=30, weight=BOLD, fill_color=GREEN).move_to([4.75, y2, 0])
        self.play(FadeIn(ans2, shift=0.2 * RIGHT), run_time=0.6)
        self.wait(1.4)

        # =============================== real size: 336 px, patch 14 -> 576 tokens
        head2 = Text("Real size (LLaVA-1.5): 576 image tokens", font_size=36, weight=BOLD).move_to(headline)
        keep = Group(photo, hl_photo)
        rest = Group(*(m for m in self.mobjects if m not in (headline, photo, hl_photo)))
        self.play(FadeTransform(headline, head2), FadeOut(rest), FadeOut(hl_photo), run_time=0.7)
        big = VGroup(*(Square(0.115).set_fill(VISION_COLOR, 0.35).set_stroke(WHITE, 0.6, opacity=0.6)
                       for _ in range(24 * 24))).arrange_in_grid(24, 24, buff=0).move_to([-3.6, -0.3, 0])
        # the same photo, now cut into a 24×24 grid of 14-px patches
        self.play(photo.animate.arrange_in_grid(3, 3, buff=0).set_height(big.get_height()).move_to(big),
                  run_time=0.7)
        self.play(LaggedStart(*(FadeIn(sq) for sq in big), lag_ratio=0.002), run_time=1.4)
        maths = VGroup(
            Tex(R"336 \times 336 \text{ image}", font_size=38),
            Tex(R"\text{patch } 14 \;\Rightarrow\; 336 / 14 = 24", font_size=38),
            Tex(R"24 \times 24 = 576 \text{ tokens}", font_size=44, fill_color=HIGHLIGHT),
        ).arrange(DOWN, buff=0.35, aligned_edge=LEFT).move_to([2.6, 0.6, 0])
        for mth in maths:
            self.play(Write(mth), run_time=0.7)
        vs = Text("vs. 1 summary vector (CLS)", font_size=26, fill_color=CLS_COLOR).next_to(maths, DOWN, buff=0.45)
        vs.align_to(maths, LEFT)
        self.play(FadeIn(vs), run_time=0.5)
        self.wait(1.0)

        # =============================== takeaway
        head3 = Text("When to summarize, when not to", font_size=36, weight=BOLD).move_to(head2)
        self.play(FadeTransform(head2, head3), FadeOut(Group(photo, big, maths, vs)), run_time=0.7)

        def col(title, sub, eg, color, glyph):
            t = Text(title, font_size=28, weight=BOLD, fill_color=color)
            s = Text(sub, font_size=24, fill_color=WHITE)
            e = Text(eg, font_size=20, fill_color=GREY_A)
            g = VGroup(glyph, t, s, e).arrange(DOWN, buff=0.28)
            frame = Rectangle(width=4.6, height=3.0).move_to(g).set_stroke(color, 2).set_fill(GREY_E, 0.5)
            return VGroup(frame, g)

        g1 = token(CLS_COLOR, 0.45, 1).set_stroke(HIGHLIGHT, 3)
        g2 = VGroup(*(token(VISION_COLOR, 0.2) for _ in range(36))).arrange_in_grid(4, 9, buff=0.03)
        c1 = col("search, classify", "summarize: 1 vector", "CLIP", CLS_COLOR, g1)
        c2 = col("chat, detailed questions", "keep every token", "LLaVA", VISION_COLOR, g2)
        cols = VGroup(c1, c2).arrange(RIGHT, buff=0.7).move_to(0.3 * UP)
        self.play(FadeIn(c1, shift=0.2 * UP), run_time=0.6)
        self.play(FadeIn(c2, shift=0.2 * UP), run_time=0.6)
        moral = Text("A summary tells you WHAT.  Details need WHERE.", font_size=32, weight=BOLD)
        moral.next_to(cols, DOWN, buff=0.6)
        self.play(Write(moral), run_time=1.0)
        self.wait(2.0)


# ---------------------------------------------------------------------------
# 7 · SigLIP: no CLS; a learned query outside the sequence pools the outputs once
# ---------------------------------------------------------------------------
POOL_WEIGHTS = [0.05, 0.04, 0.08, 0.06, 0.30, 0.20, 0.10, 0.09, 0.08]   # softmax(q·k_i), sums to 1


def cat_patch_colors() -> list[list[str]]:
    """The VLM cat as 9 patches of 16 pixel colours (row-major), like ViTCLS."""
    colors = vlm_cat_colors()
    return [[colors[pr * 4 + i][pc * 4 + j] for i in range(4) for j in range(4)]
            for pr in range(3) for pc in range(3)]


class SigLIPAttnPool(Scene):
    """SigLIP's image encoder has no CLS token. A learned query q, outside the sequence, attends to
    every output once at the end (attention pooling / MAP head). Then CLS vs pooling side by side,
    and one line on the name (sigmoid loss)."""

    def construct(self):
        headline = Text("SigLIP (2023): no [CLS] token at all", font_size=36, weight=BOLD)
        headline.to_edge(UP, buff=0.45)

        # --- the ViT layout again, but slot 0 is empty
        patches = VGroup(*(patch_token(c, tok_x(k + 1)) for k, c in enumerate(cat_patch_colors())))
        empty = RoundedRectangle(width=TOK_W, height=TOK_H, corner_radius=0.08).move_to([tok_x(0), TOK_Y, 0])
        empty = DashedVMobject(empty, num_dashes=24).set_stroke(GREY_B, 2)
        no_cls = Text("no [CLS]", font_size=18, fill_color=GREY_B).next_to(empty, DOWN, buff=0.12)
        left, right = tok_x(1) - TOK_STEP / 2, tok_x(9) + TOK_STEP / 2
        enc = Rectangle(width=right - left, height=ENC_TOP - ENC_BOTTOM)
        enc.move_to([(left + right) / 2, (ENC_TOP + ENC_BOTTOM) / 2, 0]).set_fill(GREY_E, 0.85).set_stroke(GREY_B, 2)
        enc_lab = Text("ViT encoder", font_size=22, fill_color=GREY_A).move_to(enc)
        outs = VGroup(*(token(GREY_B, 0.3, 0.8).move_to([tok_x(k + 1), OUT_Y, 0]) for k in range(9)))
        self.play(FadeIn(headline), LaggedStart(*(FadeIn(p, shift=0.2 * UP) for p in patches), lag_ratio=0.06),
                  run_time=1.0)
        self.play(ShowCreation(empty), FadeIn(no_cls), run_time=0.6)
        self.play(FadeIn(enc), FadeIn(enc_lab), run_time=0.5)
        self.play(LaggedStart(*(FadeIn(o, shift=0.2 * UP) for o in outs), lag_ratio=0.06), run_time=0.7)
        self.wait(0.4)

        # --- attention pooling: one learned query looks at every output once
        head2 = Text("Attention pooling: a learned query reads the outputs", font_size=34, weight=BOLD)
        head2.move_to(headline)
        q = Dot(radius=0.16, fill_color=QUERY_COLOR).set_stroke(HIGHLIGHT, 3).move_to([tok_x(5), CLF_Y, 0])
        q_lab = Text("learned query q", font_size=22, fill_color=QUERY_COLOR).next_to(q, LEFT, buff=0.25)
        q_note = Text("(not one of the tokens)", font_size=18, fill_color=GREY_A).next_to(q_lab, DOWN, buff=0.08)
        self.play(FadeTransform(headline, head2), FadeIn(q, scale=0.5), FadeIn(q_lab), FadeIn(q_note), run_time=0.8)
        lines = VGroup(*(Line(q.get_center(), o.get_top(), buff=0.18)
                         .set_stroke(QUERY_COLOR, 1 + 14 * w, opacity=0.35 + 1.5 * w)
                         for o, w in zip(outs, POOL_WEIGHTS)))
        wts = VGroup(*(Text(f"{w:.2f}", font_size=16, fill_color=GREY_A).next_to(o, UP, buff=0.06)
                       .shift(0.28 * RIGHT) for o, w in zip(outs, POOL_WEIGHTS)))
        self.play(LaggedStart(*(ShowCreation(l) for l in lines), lag_ratio=0.06), run_time=1.0)
        self.play(FadeIn(wts), run_time=0.5)
        formula = Tex(R"v = \sum_i \alpha_i\, h_i, \qquad \alpha = \mathrm{softmax}(q \cdot k_i)", font_size=32)
        formula.move_to([3.9, CLF_Y + 0.6, 0])
        self.play(Write(formula), run_time=0.9)
        # weighted sum -> one vector
        pooled = token(QUERY_COLOR, 0.42, 1).set_stroke(HIGHLIGHT, 3).move_to([3.4, CLF_Y - 0.25, 0])
        pooled_lab = Text("one vector", font_size=22).next_to(pooled, RIGHT, buff=0.2)
        copies = VGroup(*(o.copy() for o in outs))
        self.play(*(c.animate.move_to(pooled).set_opacity(0.3) for c in copies), run_time=0.8)
        self.play(ReplacementTransform(copies, pooled), FadeIn(pooled_lab), run_time=0.5)
        map_note = Text("SigLIP calls this a MAP head (multihead attention pooling)", font_size=20,
                        fill_color=GREY_A).to_edge(DOWN, buff=0.25)
        self.play(FadeIn(map_note), run_time=0.5)
        self.wait(1.2)

        # --- CLS vs attention pooling, side by side
        head3 = Text("Same goal, different place", font_size=36, weight=BOLD).move_to(head2)
        self.play(FadeTransform(head2, head3),
                  FadeOut(Group(*(m for m in self.mobjects if m is not head2))), run_time=0.7)

        def panel(with_cls: bool, cx: float) -> VGroup:
            s = 0.4
            toks = VGroup(*([token(CLS_COLOR, s, 1).set_stroke(HIGHLIGHT, 3)] if with_cls else []),
                          *(token(VISION_COLOR, s) for _ in range(4))).arrange(RIGHT, buff=0.18)
            box = SurroundingRectangle(toks, buff=0.35).set_fill(GREY_E, 0.7).set_stroke(GREY_B, 2)
            lab = Text("encoder", font_size=18, fill_color=GREY_A).next_to(box, DOWN, buff=0.1).align_to(box, RIGHT)
            g = VGroup(box, toks, lab)
            if with_cls:
                # CLS and the patches look at each other, in every layer
                links = VGroup(*(ArcBetweenPoints(toks[0].get_top() + 0.05 * UP, t.get_top() + 0.05 * UP,
                                                  angle=-PI / 2.2).set_stroke(CLS_COLOR, 3)
                                 for t in toks[1:]))
                g.add(links)
            else:
                qq = Dot(radius=0.14, fill_color=QUERY_COLOR).set_stroke(HIGHLIGHT, 2).next_to(box, UP, buff=0.9)
                links = VGroup(*(Line(t.get_top(), qq.get_center(), buff=0.16).set_stroke(QUERY_COLOR, 3)
                                 for t in toks))
                g.add(links, qq)
            return g.shift(np.array([cx, -0.1, 0]) - box.get_center())

        p_cls = panel(True, -3.5)
        p_pool = panel(False, 3.5)

        def bullets(title, lines_, color, under):
            t = Text(title, font_size=26, weight=BOLD, fill_color=color)
            bs = VGroup(*(Text("• " + l, font_size=21, fill_color=GREY_A) for l in lines_))
            bs.arrange(DOWN, buff=0.12, aligned_edge=LEFT)
            g = VGroup(t, bs).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
            return g.next_to(under, DOWN, buff=0.45)

        b_cls = bullets("[CLS]  (BERT, ViT, CLIP)", ["inside the sequence", "mixes in at every layer",
                                                    "patches also look at CLS"], CLS_COLOR, p_cls)
        b_pool = bullets("attention pooling  (SigLIP)", ["outside the sequence", "reads once, at the end",
                                                       "patches never see q"], QUERY_COLOR, p_pool)
        b_cls.set_x(p_cls.get_x())
        b_pool.set_x(p_pool.get_x())
        self.play(FadeIn(p_cls), run_time=0.6)
        self.play(FadeIn(b_cls), run_time=0.6)
        self.wait(0.5)
        self.play(FadeIn(p_pool), run_time=0.6)
        self.play(FadeIn(b_pool), run_time=0.6)
        self.wait(1.6)

        # --- the name, in one line
        head4 = Text("And the name?", font_size=36, weight=BOLD).move_to(head3)
        self.play(FadeTransform(head3, head4), FadeOut(VGroup(p_cls, p_pool, b_cls, b_pool)), run_time=0.6)
        name = VGroup(
            Text("SigLIP = Sigmoid loss for Language-Image Pre-training", font_size=30, weight=BOLD),
            Text("CLIP: softmax over the whole batch (which caption is the right one?)", font_size=24,
                 fill_color=GREY_A),
            Text("SigLIP: each image-caption pair on its own (a match: yes or no?)", font_size=24,
                 fill_color=QUERY_COLOR),
        ).arrange(DOWN, buff=0.35).move_to(0.3 * UP)
        self.play(Write(name[0]), run_time=0.9)
        self.play(FadeIn(name[1], shift=0.1 * UP), run_time=0.5)
        self.play(FadeIn(name[2], shift=0.1 * UP), run_time=0.5)
        self.wait(2.0)


# ---------------------------------------------------------------------------
# 8 · Recap: the family tree of "N tokens -> 1 vector"
# ---------------------------------------------------------------------------
RECAP = [
    # name, colour, who, where, glyph builder
    ("[CLS] token", CLS_COLOR, "BERT, ViT, CLIP image", "in front, every layer", lambda: lineage_glyph(0)),
    ("last token", TEXT_COLOR, "CLIP text, GPT-style", "end of a causal mask", None),
    ("mean", WHITE, "Sentence-BERT, ViT (GAP)", "all outputs, equal weight", None),
    ("attention pooling", QUERY_COLOR, "SigLIP", "outside, once at the end", lambda: lineage_glyph(4)),
    ("no summary", VISION_COLOR, "LLaVA", "pass all N tokens on", lambda: lineage_glyph(3)),
]


def recap_glyph(i: int) -> VGroup:
    s = 0.27
    if i == 1:   # last token
        row = token_row([TEXT_COLOR] * 4 + [CLS_COLOR], s)
        row[-1].set_stroke(HIGHLIGHT, 3)
        return row
    if i == 2:   # mean: every token feeds one square, equally
        row = token_row([VISION_COLOR] * 5, s)
        out = token(GREY_B, s, 1).set_stroke(HIGHLIGHT, 3).next_to(row, DOWN, buff=0.3)
        lines = VGroup(*(Line(t.get_bottom(), out.get_top(), buff=0.03).set_stroke(GREY_B, 1.5) for t in row))
        return VGroup(row, lines, out)
    return RECAP[i][4]()


class LineageRecap(Scene):
    """One question, five answers; the last one is "don't summarize". wubby comes back: "Got it!"."""

    def construct(self):
        headline = Text("One question, five answers", font_size=36, weight=BOLD).to_edge(UP, buff=0.4)
        root_t = Text("N tokens → 1 vector?", font_size=30, weight=BOLD)
        root_box = SurroundingRectangle(root_t, buff=0.22).set_stroke(HIGHLIGHT, 3).set_fill(GREY_E, 1)
        root = VGroup(root_box, root_t).move_to([0, 2.35, 0])
        self.play(FadeIn(headline), FadeIn(root, scale=0.9), run_time=0.8)

        xs = np.linspace(-5.6, 5.6, 5)
        y_child = 0.55
        bus_y = 1.45
        children, wires = [], VGroup()
        for i, (name, color, who, where, _) in enumerate(RECAP):
            x = xs[i]
            nm = Text(name, font_size=26, weight=BOLD, fill_color=color)
            gl = recap_glyph(i)
            w1 = Text(who, font_size=17, fill_color=GREY_A)
            w2 = Text(where, font_size=17, fill_color=GREY_B)
            # same row heights in every column: name, glyph, who, where
            nm.move_to([x, y_child + 0.5, 0])
            gl.move_to([x, y_child - 0.2, 0])
            w1.move_to([x, y_child - 0.9, 0])
            w2.move_to([x, y_child - 1.22, 0])
            col = VGroup(nm, gl, w1, w2)
            children.append(col)
            wires.add(VMobject().set_points_as_corners([
                [0, root.get_bottom()[1], 0], [0, bus_y, 0], [x, bus_y, 0], [x, nm.get_top()[1] + 0.12, 0],
            ]).set_stroke(GREY_C, 2))
        self.play(LaggedStart(*(ShowCreation(w) for w in wires), lag_ratio=0.1), run_time=0.8)
        self.play(LaggedStart(*(FadeIn(c, shift=0.2 * DOWN) for c in children), lag_ratio=0.35), run_time=3.0)
        self.wait(0.6)

        # group the answers: four ways to summarize, and one way out
        summ = VGroup(*children[:4])
        brace_s = Brace(summ, DOWN, buff=0.25).set_color(GREY_B)
        lab_s = Text("summarize into 1 vector: search, classify", font_size=22, fill_color=GREY_A)
        lab_s.next_to(brace_s, DOWN, buff=0.1)
        brace_k = Brace(children[4], DOWN, buff=0.25).set_color(VISION_COLOR)
        lab_k = Text("keep all N: chat, details", font_size=22, fill_color=VISION_COLOR)
        lab_k.next_to(brace_k, DOWN, buff=0.1)
        self.play(GrowFromCenter(brace_s), FadeIn(lab_s), run_time=0.7)
        self.play(GrowFromCenter(brace_k), FadeIn(lab_k), run_time=0.7)
        self.wait(1.0)

        # closing line + wubby comes back, now happy
        moral = Text("The summary token didn't disappear. It became a choice.", font_size=30, weight=BOLD)
        moral.move_to([-1.3, -3.15, 0])
        self.play(Write(moral), run_time=1.3)
        wubby = ImageMobject(str(ASSETS / "wubby.png")).set_height(2.5).to_corner(DR, buff=0.05)
        words = Text("Got it!", font_size=40, weight=BOLD, fill_color=BLACK)
        body = RoundedRectangle(width=words.get_width() + 0.55, height=words.get_height() + 0.45,
                                corner_radius=0.28).set_fill(WHITE, 1).set_stroke(GREY_B, 2)
        words.move_to(body)
        tail = Polygon([-0.16, 0, 0], [0.16, 0, 0], [0.32, -0.36, 0]).set_fill(WHITE, 1).set_stroke(width=0)
        tail.next_to(body.get_bottom(), DOWN, buff=-0.02).shift(0.25 * RIGHT)
        bubble = VGroup(tail, body, words).next_to(wubby, LEFT, buff=-0.35).shift(0.45 * UP)
        self.play(FadeOut(VGroup(brace_k, lab_k)), FadeIn(wubby, shift=0.6 * UP), run_time=0.7)
        self.play(GrowFromPoint(bubble, tail.get_bottom()), run_time=0.3)
        self.play(wubby.animate.shift(0.1 * UP), rate_func=there_and_back, run_time=0.8)
        self.wait(2.2)
