"""
How do images get into an LLM?  Flamingo -> BLIP-2 -> LLaVA -> LLaVA-NeXT -> Qwen2-VL

Scene plan and narration drafts: videos/vision_bridge/PLAN.md
On screen: a title per scene plus the labels the animation needs; the narration explains.

Render:
    manimgl videos/vision_bridge/vision_bridge.py BridgeTitle -w --hd
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manimlib import *

# shared pieces of the CLS-lineage video (same palette, tokens and pixel art)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cls_lineage"))
from cls_lineage import (  # noqa: E402
    HIGHLIGHT, VISION_COLOR, TEXT_COLOR, QUERY_COLOR,
    token, token_row, pixel_square, vlm_cat_colors,
    art_colors, TREE_PIXELS, SUN_PIXELS, SKY_PIXELS,
)

FROZEN_COLOR = GREY_D
TITLE = "How do images get into an LLM?"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def layer_bar(width=1.3, height=0.14, color=FROZEN_COLOR, opacity=0.9) -> RoundedRectangle:
    bar = RoundedRectangle(width=width, height=height, corner_radius=height * 0.4)
    return bar.set_fill(color, opacity).set_stroke(WHITE, 1, opacity=0.4)


def cat_image(size: float) -> VGroup:
    colors = vlm_cat_colors()
    n = len(colors)
    img = VGroup(*(pixel_square(colors[i][j], size / n) for i in range(n) for j in range(n)))
    return img.arrange_in_grid(n, n, buff=0)


def cat_tiles(size: float, gap: float) -> VGroup:
    """The 12×12 cat cut into 2×2 tiles of 6×6 pixels, pulled apart by `gap`."""
    colors = vlm_cat_colors()
    px = size / 12
    tiles = VGroup()
    for ti in range(2):
        for tj in range(2):
            t = VGroup(*(pixel_square(colors[6 * ti + i][6 * tj + j], px) for i in range(6) for j in range(6)))
            tiles.add(t.arrange_in_grid(6, 6, buff=0))
    return tiles.arrange_in_grid(2, 2, buff=gap)


def patch_grid(rows: int, cols: int, cell=0.2, buff=0.04) -> VGroup:
    return VGroup(*(token(VISION_COLOR, cell) for _ in range(rows * cols))).arrange_in_grid(rows, cols, buff=buff)


# ---------------------------------------------------------------------------
# 1 · Title + lineage timeline
# ---------------------------------------------------------------------------
LINEAGE = [
    # name, year, how the image gets in
    ("Flamingo", "2022", "between layers"),
    ("BLIP-2", "2023", "32 queries"),
    ("LLaVA", "2023", "all patches"),
    ("LLaVA-NeXT", "2024", "tiles"),
    ("Qwen2-VL", "2024", "native size"),
]


def lineage_glyph(i: int) -> Mobject:
    """Tiny picture of how each model hands the image to the LLM
    (blue = image tokens, orange = text tokens, green = learned queries, grey = frozen LLM layers)."""
    s = 0.24
    if i == 0:   # Flamingo: cross-attention layers wedged between frozen LLM layers
        bars = VGroup()
        for k in range(7):
            if k % 2:
                bars.add(layer_bar(1.1, 0.08, VISION_COLOR, 1).set_stroke(HIGHLIGHT, 1.5))
            else:
                bars.add(layer_bar(1.3, 0.12))
        return bars.arrange(UP, buff=0.05)
    if i == 1:   # BLIP-2: a few query tokens in front of the text
        row = token_row([QUERY_COLOR] * 3 + [TEXT_COLOR] * 3, s)
        for tk in row[:3]:
            tk.set_stroke(HIGHLIGHT, 2.5)
        return row
    if i == 2:   # LLaVA: every patch token in front of the text
        row = token_row([VISION_COLOR] * 6 + [TEXT_COLOR] * 2, 0.19, buff=0.04)
        for tk in row[:6]:
            tk.set_stroke(HIGHLIGHT, 2)
        return row
    if i == 3:   # LLaVA-NeXT: 2×2 tiles of the big image + one small whole view
        tiles = cat_tiles(0.84, 0.06)
        whole = cat_image(0.4).next_to(tiles, RIGHT, buff=0.14, aligned_edge=DOWN)
        return Group(tiles, whole)
    # Qwen2-VL: a wide and a tall image, each its own grid size
    wide = patch_grid(2, 4, 0.17, 0.03)
    tall = patch_grid(4, 2, 0.17, 0.03)
    return VGroup(wide, tall).arrange(RIGHT, buff=0.22)


def lineage_timeline() -> tuple[Arrow, list[Mobject]]:
    """Axis + one node (dot, name, year, glyph, caption) per model. Shared with the recap."""
    xs = np.linspace(-5.6, 5.6, len(LINEAGE))
    line_y = 0.55
    axis = Arrow([xs[0] - 0.9, line_y, 0], [xs[-1] + 0.9, line_y, 0], buff=0,
                 stroke_width=3, fill_color=GREY_C).set_color(GREY_C)
    nodes = []
    for i, (name, year, how) in enumerate(LINEAGE):
        x = xs[i]
        dot = Dot([x, line_y, 0], radius=0.09, fill_color=VISION_COLOR)
        # align names and captions by their top edge so descenders (g, y) don't shift them
        nm = Text(name, font_size=31, weight=BOLD).set_x(x)
        nm.shift((line_y + 0.62 - nm.get_top()[1]) * UP)
        yr = Text(year, font_size=22, fill_color=GREY_B).next_to(dot, DOWN, buff=0.2)
        gl = lineage_glyph(i).move_to([x, line_y - 1.3, 0])
        cap = Text(how, font_size=23, fill_color=GREY_A).set_x(x)
        cap.shift((line_y - 2.15 - cap.get_top()[1]) * UP)
        nodes.append(Group(dot, nm, yr, gl, cap))
    return axis, nodes


class BridgeTitle(Scene):
    """Opening: the title, then the five-model timeline."""

    def construct(self):
        title = Text(TITLE, font_size=50, weight=BOLD,
                     t2c={"images": VISION_COLOR, "LLM": TEXT_COLOR}).to_edge(UP, buff=0.6)
        self.play(Write(title), run_time=1.2)
        self.wait(0.4)

        axis, nodes = lineage_timeline()
        self.play(GrowArrow(axis), run_time=0.6)
        self.play(LaggedStart(*(FadeIn(nd, shift=0.25 * UP) for nd in nodes), lag_ratio=0.45), run_time=3.2)
        self.wait(2.5)


# ---------------------------------------------------------------------------
# 2 · The gap: image tokens (dim 5) and text tokens (dim 6) live in different spaces
# ---------------------------------------------------------------------------
VEC_CELL = 0.22
VEC_BUFF = 0.04
BASE_Y = -2.4          # bottom of every vector column
VISION_DIM, TEXT_DIM = 5, 6
QUESTION = ["What", "is", "in", "the", "image", "?"]


def vec_col(n: int, color, rng, cell=VEC_CELL, buff=VEC_BUFF) -> VGroup:
    """One token as a vertical vector of n cells (shade = value), bottom on BASE_Y."""
    col = VGroup(*(Square(cell).set_fill(color, rng.uniform(0.35, 0.95)).set_stroke(WHITE, 1, opacity=0.5)
                   for _ in range(n))).arrange(UP, buff=buff)
    return col.shift((BASE_Y - col.get_bottom()[1]) * UP)


def empty_col(n: int, cell=VEC_CELL, buff=VEC_BUFF) -> VGroup:
    col = VGroup(*(Square(cell).set_fill(opacity=0).set_stroke(GREY_B, 2)
                   for _ in range(n))).arrange(UP, buff=buff)
    return col.shift((BASE_Y - col.get_bottom()[1]) * UP)


def llm_box(center, width=4.4, height=2.8, n_layers=4):
    box = RoundedRectangle(width=width, height=height, corner_radius=0.15).move_to(center)
    box.set_fill(GREY_E, 0.6).set_stroke(TEXT_COLOR, 2)
    layers = VGroup(*(layer_bar(width - 0.8, 0.3) for _ in range(n_layers))).arrange(UP, buff=0.28)
    layers.move_to(box)
    return box, layers


class TheGap(Scene):
    """Animation only: vision encoder output on the left, LLM input on the right, nothing in between.
    A 5-cell image vector does not fit a 6-cell text slot; then the two questions: where, and how many."""

    def construct(self):
        rng = np.random.default_rng(3)

        # --- 0-3 s: image -> vision encoder -> 9 patch tokens (5 cells each)
        cat = cat_image(1.4).move_to([-4.4, 2.5, 0])
        enc = RoundedRectangle(width=2.8, height=0.7, corner_radius=0.12).move_to([-4.4, 0.75, 0])
        enc.set_fill(GREY_E, 0.8).set_stroke(VISION_COLOR, 2)
        enc_lab = Text("vision encoder", font_size=24).move_to(enc)
        a1 = Arrow(cat.get_bottom(), enc.get_top(), buff=0.08, stroke_width=3).set_color(GREY_B)
        vis = VGroup(*(vec_col(VISION_DIM, VISION_COLOR, rng) for _ in range(9)))
        for k, col in enumerate(vis):
            col.set_x(-4.4 + (k - 4) * 0.32)
        a2 = Arrow(enc.get_bottom(), [-4.4, vis.get_top()[1], 0], buff=0.1, stroke_width=3).set_color(GREY_B)

        self.play(FadeIn(cat, scale=0.9), run_time=0.6)
        self.play(GrowArrow(a1), FadeIn(enc), FadeIn(enc_lab), run_time=0.8)
        self.play(GrowArrow(a2), LaggedStart(*(FadeIn(c, shift=0.3 * DOWN) for c in vis), lag_ratio=0.12),
                  run_time=1.2)
        self.wait(0.4)

        # --- 3-6 s: question words -> text tokens (6 cells each) -> LLM
        xs = [2.9 + 0.62 * k for k in range(len(QUESTION))]
        txt = VGroup(*(vec_col(TEXT_DIM, TEXT_COLOR, rng).set_x(x) for x in xs))
        words = VGroup(*(Text(w, font_size=20, fill_color=GREY_A).move_to([x, BASE_Y - 0.3, 0])
                         for w, x in zip(QUESTION, xs)))
        box, layers = llm_box([4.45, 1.3, 0])
        llm_lab = Text("LLM", font_size=30, weight=BOLD, fill_color=TEXT_COLOR).next_to(box, UP, buff=0.15)
        a3 = Arrow([4.45, txt.get_top()[1], 0], box.get_bottom(), buff=0.1, stroke_width=3).set_color(GREY_B)

        self.play(FadeIn(words, shift=0.2 * UP), run_time=0.6)
        self.play(LaggedStart(*(GrowFromEdge(c, DOWN) for c in txt), lag_ratio=0.15), run_time=1.0)
        self.play(GrowArrow(a3), FadeIn(box), FadeIn(layers), FadeIn(llm_lab), run_time=1.0)
        self.wait(0.4)

        # --- 6-9 s: an image vector tries the empty input slot in front of the text: 5 cells vs 6
        slot = empty_col(TEXT_DIM).set_x(2.2)
        self.play(FadeIn(slot), run_time=0.4)
        mover = vis[4].copy()
        home = mover.get_center()
        self.play(mover.animate(path_arc=-0.5).move_to(slot.get_bottom() + mover.get_height() / 2 * UP),
                  run_time=1.0)
        miss = slot[-1]
        self.play(miss.animate.set_stroke(RED, 4), WiggleOutThenIn(mover, scale_value=1.08), run_time=0.6)
        self.play(mover.animate(path_arc=0.5).move_to(home), miss.animate.set_stroke(GREY_B, 2), run_time=0.8)
        self.remove(mover)
        self.wait(0.2)

        # --- 9-12 s: "?" in the gap; where would the image go: between the layers, or in front of the input?
        q = Text("?", font_size=96, weight=BOLD, fill_color=HIGHLIGHT).move_to([-0.4, 0.4, 0])
        gap_y = (layers[1].get_top()[1] + layers[2].get_bottom()[1]) / 2
        between = DashedLine([layers.get_left()[0], gap_y, 0], [layers.get_right()[0], gap_y, 0],
                             dash_length=0.12).set_stroke(HIGHLIGHT, 3)
        to_layers = Arrow(q.get_right() + 0.1 * UP, [box.get_left()[0], gap_y, 0], buff=0.15,
                          stroke_width=4).set_color(HIGHLIGHT)
        to_input = Arrow(q.get_bottom() + 0.2 * RIGHT, slot.get_top() + 0.1 * LEFT, buff=0.15,
                         stroke_width=4).set_color(HIGHLIGHT)
        self.play(Write(q), run_time=0.5)
        self.play(GrowArrow(to_layers), ShowCreation(between), run_time=0.8)
        self.play(GrowArrow(to_input), slot.animate.set_stroke(HIGHLIGHT, 2), run_time=0.8)
        self.wait(0.9)

        # --- 12-15 s: and how many image tokens?
        brace = Brace(vis, DOWN, buff=0.12).set_color(VISION_COLOR)
        count = Text("9", font_size=34, weight=BOLD, fill_color=VISION_COLOR).next_to(brace, DOWN, buff=0.1)
        self.play(GrowFromCenter(brace), FadeIn(count), run_time=0.6)
        self.play(Indicate(count, color=HIGHLIGHT, scale_factor=1.4), run_time=0.8)
        self.wait(1.6)


# ---------------------------------------------------------------------------
# 3 · Flamingo: resample to a few latents, then cross-attend from inside the frozen LLM
# ---------------------------------------------------------------------------
TOWER_X = 2.6
TOWER_W = 3.4
LAYER_H = 0.32
LAYER_STEP = 0.54
ROW_Y = -2.45          # input rows (patch tokens, text tokens)


def lock_icon(h=0.24, color=GREY_B) -> VGroup:
    body = RoundedRectangle(width=h * 0.9, height=h * 0.7, corner_radius=0.03)
    body.set_fill(color, 1).set_stroke(width=0)
    shackle = Arc(0, PI, radius=h * 0.28).set_stroke(color, 2.5).next_to(body, UP, buff=0)
    return VGroup(shackle, body)


def scene_title(text: str) -> Text:
    return Text(text, font_size=40, weight=BOLD).to_edge(UP, buff=0.45)


def word_row(words, color, x_center, size=0.3, step=0.5, y=ROW_Y, font_size=18):
    """Tokens as squares with the word under each one."""
    xs = [x_center + (k - (len(words) - 1) / 2) * step for k in range(len(words))]
    toks = VGroup(*(token(color, size).move_to([x, y, 0]) for x in xs))
    labs = VGroup(*(Text(w, font_size=font_size, fill_color=GREY_A).move_to([x, y - 0.36, 0])
                    for w, x in zip(words, xs)))
    return toks, labs


class FlamingoXAttn(Scene):
    """Animation only. Perceiver Resampler squeezes the patch tokens into a few latents;
    gated cross-attention layers are wedged between the frozen LLM layers; the gate starts at 0."""

    def construct(self):
        title = scene_title("Flamingo (2022)")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        # --- 1-4 s: frozen LLM tower (4 layers) over the text tokens
        final_y = [-1.49 + LAYER_STEP * i for i in range(8)]          # xattn at even i, LLM layer at odd i
        lm = VGroup(*(layer_bar(TOWER_W, LAYER_H) for _ in range(4)))
        for k, bar in enumerate(lm):
            bar.move_to([TOWER_X, 0.4 + (k - 1.5) * LAYER_STEP, 0])
        locks = VGroup(*(always_redraw(lambda b=b: lock_icon().next_to(b, RIGHT, buff=0.18)) for b in lm))
        llm_lab = Text("LLM", font_size=28, weight=BOLD, fill_color=TEXT_COLOR)
        llm_lab.move_to([TOWER_X, final_y[-1] + 0.5, 0])
        txt, txt_lab = word_row(QUESTION, TEXT_COLOR, TOWER_X)

        self.play(FadeIn(txt_lab, shift=0.2 * UP), LaggedStart(*(GrowFromCenter(t) for t in txt), lag_ratio=0.1),
                  run_time=1.0)
        self.play(LaggedStart(*(FadeIn(b, shift=0.2 * UP) for b in lm), lag_ratio=0.2), FadeIn(llm_lab),
                  run_time=1.0)
        self.add(locks)
        self.play(LaggedStart(*(FadeIn(lk, scale=1.5) for lk in locks), lag_ratio=0.15), run_time=0.6)
        self.wait(0.4)

        # --- 4-9 s: Perceiver Resampler: 4 learned latents each look at all 9 patch tokens
        rng = np.random.default_rng(5)
        patches = VGroup(*(token(VISION_COLOR, 0.3, rng.uniform(0.5, 0.95)) for _ in range(9)))
        patches.arrange(RIGHT, buff=0.06).move_to([-4.3, ROW_Y, 0])
        latents = VGroup(*(Square(0.36).set_fill(QUERY_COLOR, 0).set_stroke(QUERY_COLOR, 2) for _ in range(4)))
        latents.arrange(RIGHT, buff=0.14).move_to([-4.3, 0.2, 0])
        res_box = SurroundingRectangle(latents, buff=0.22).set_stroke(QUERY_COLOR, 1.5, opacity=0.7)
        res_lab = Text("Perceiver Resampler", font_size=24, fill_color=QUERY_COLOR).next_to(res_box, UP, buff=0.15)
        count = Text("64", font_size=30, weight=BOLD, fill_color=QUERY_COLOR).next_to(res_box, DOWN, buff=0.15)

        self.play(LaggedStart(*(FadeIn(p, shift=0.2 * UP) for p in patches), lag_ratio=0.08), run_time=0.8)
        self.play(FadeIn(latents), ShowCreation(res_box), FadeIn(res_lab), run_time=0.7)
        looks = []
        for lt in latents:
            lines = VGroup(*(Line(lt.get_bottom(), p.get_top(), buff=0.04).set_stroke(QUERY_COLOR, 1.5)
                             for p in patches))
            looks.append(AnimationGroup(ShowPassingFlash(lines, time_width=0.6, run_time=1.0),
                                        lt.animate.set_fill(QUERY_COLOR, 0.9)))
        self.play(LaggedStart(*looks, lag_ratio=0.35), run_time=2.4)
        self.play(FadeIn(count, shift=0.1 * UP), run_time=0.5)
        self.wait(0.6)

        # --- 9-13 s: the tower opens up; a cross-attention layer slides in under every LLM layer
        xattn = VGroup()
        for i in range(0, 8, 2):
            bar = layer_bar(TOWER_W - 0.3, LAYER_H, VISION_COLOR, 0.35).set_stroke(VISION_COLOR, 2)
            lab = Text("xattn", font_size=18, fill_color=WHITE).move_to(bar)
            xattn.add(VGroup(bar, lab).move_to([TOWER_X, final_y[i], 0]))
        self.play(*(b.animate.set_y(final_y[2 * k + 1]) for k, b in enumerate(lm)), run_time=1.2)
        self.play(LaggedStart(*(FadeIn(x, shift=0.6 * RIGHT) for x in xattn), lag_ratio=0.25), run_time=1.6)

        # gate per xattn layer, starts closed (tanh(0) = 0)
        gate = ValueTracker(0.0)
        tracks = VGroup(*(Rectangle(width=0.6, height=0.12).set_stroke(GREY_B, 1.5)
                          .next_to(x, RIGHT, buff=0.18) for x in xattn))
        fills = VGroup(*(always_redraw(lambda t=t: Rectangle(width=max(0.6 * gate.get_value(), 1e-3), height=0.12)
                                       .set_fill(HIGHLIGHT, 0.9).set_stroke(width=0)
                                       .align_to(t, LEFT).set_y(t.get_y()))
                         for t in tracks))
        gate_lab = Text("gate", font_size=18, fill_color=GREY_A).next_to(tracks[-1], UP, buff=0.08)
        self.add(fills)
        # where each xattn layer reads from: the latents
        conns = VGroup(*(DashedLine(res_box.get_right(), x.get_left(), buff=0.08, dash_length=0.1)
                         .set_stroke(GREY_C, 1.5, opacity=0.6) for x in xattn))
        self.play(FadeIn(tracks), FadeIn(gate_lab), ShowCreation(conns), run_time=0.8)
        self.wait(0.6)

        # --- 13-17 s: text goes up the tower; at each xattn layer it looks at the latents, gate closed
        def climb(open_gate: bool):
            dot = Dot(radius=0.11, fill_color=TEXT_COLOR).set_stroke(WHITE, 1.5)
            dot.move_to([TOWER_X - 1.15, txt.get_top()[1] + 0.15, 0])
            self.add(dot)
            k = 0
            for i, y in enumerate(final_y):
                self.play(dot.animate.set_y(y), run_time=0.22, rate_func=linear)
                if i % 2 == 0:
                    x = xattn[i // 2]
                    line = Line(res_box.get_right(), x.get_left(), buff=0.08)
                    if open_gate:
                        k += 1
                        # the text picks up image information: a growing blue ring
                        self.play(ShowPassingFlash(line.set_stroke(QUERY_COLOR, 4), time_width=0.7),
                                  dot.animate.set_stroke(VISION_COLOR, 1.5 + 1.6 * k), run_time=0.35)
                    else:
                        self.play(ShowPassingFlash(line.set_stroke(GREY_C, 2), time_width=0.7), run_time=0.3)
            self.play(dot.animate.shift(0.35 * UP).set_opacity(0), run_time=0.3)
            self.remove(dot)

        climb(open_gate=False)
        self.wait(0.3)

        # --- 17-21 s: training opens the gates; now the image flows in
        self.play(gate.animate.set_value(1.0), conns.animate.set_stroke(QUERY_COLOR, 2, opacity=0.9), run_time=1.2)
        climb(open_gate=True)

        # --- 21-25 s: the input row itself holds only text
        frame = SurroundingRectangle(VGroup(txt, txt_lab), buff=0.15).set_stroke(HIGHLIGHT, 3)
        self.play(ShowCreation(frame), run_time=0.6)
        self.play(Indicate(txt, color=HIGHLIGHT, scale_factor=1.1), run_time=0.8)
        self.wait(2.5)


# ---------------------------------------------------------------------------
# 4 · BLIP-2: a few learned queries squeeze the image, then sit in front of the text
# ---------------------------------------------------------------------------
class BLIP2QFormer(Scene):
    """Animation only. Frozen image encoder and frozen LLM; only the Q-Former (+ a linear layer) learns.
    3 queries (32 in the paper) read the 9 patch tokens and go in front of the text tokens."""

    def construct(self):
        title = scene_title("BLIP-2 (2023)")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        # --- 1-3.5 s: frozen image encoder (left), frozen LLM (right)
        col_x = -4.6
        cat = cat_image(1.1).move_to([col_x, 2.05, 0])
        enc = RoundedRectangle(width=2.8, height=0.6, corner_radius=0.12).move_to([col_x, 0.6, 0])
        enc.set_fill(GREY_E, 0.8).set_stroke(GREY_B, 2)
        enc_lab = Text("image encoder", font_size=22).move_to(enc)
        enc_lock = lock_icon().next_to(enc, RIGHT, buff=0.15)
        a1 = Arrow(cat.get_bottom(), enc.get_top(), buff=0.06, stroke_width=3).set_color(GREY_B)
        rng = np.random.default_rng(7)
        patches = VGroup(*(token(VISION_COLOR, 0.3, rng.uniform(0.5, 0.95)) for _ in range(9)))
        patches.arrange(RIGHT, buff=0.06).move_to([col_x, -0.75, 0])
        a2 = Arrow(enc.get_bottom(), patches.get_top(), buff=0.06, stroke_width=3).set_color(GREY_B)

        xs = [1.6 + 0.5 * k for k in range(9)]            # 3 image slots, then the 6 question words
        txt = VGroup(*(token(TEXT_COLOR, 0.3).move_to([x, ROW_Y, 0]) for x in xs[3:]))
        txt_lab = VGroup(*(Text(w, font_size=18, fill_color=GREY_A).move_to([x, ROW_Y - 0.36, 0])
                           for w, x in zip(QUESTION, xs[3:])))
        box, layers = llm_box([3.6, 0.45, 0], width=4.8, height=3.4)
        box.set_stroke(GREY_B, 2)
        llm_lab = Text("LLM", font_size=28, weight=BOLD, fill_color=TEXT_COLOR).next_to(box, UP, buff=0.12)
        llm_lock = lock_icon().next_to(llm_lab, RIGHT, buff=0.15)
        a_in = Arrow([3.6, ROW_Y + 0.2, 0], box.get_bottom(), buff=0.1, stroke_width=3).set_color(GREY_B)

        self.play(FadeIn(cat), GrowArrow(a1), FadeIn(enc), FadeIn(enc_lab), run_time=0.7)
        self.play(GrowArrow(a2), LaggedStart(*(FadeIn(p, shift=0.2 * DOWN) for p in patches), lag_ratio=0.08),
                  FadeIn(enc_lock, scale=1.5), run_time=0.7)
        self.play(FadeIn(box), FadeIn(layers), FadeIn(llm_lab), FadeIn(llm_lock, scale=1.5),
                  FadeIn(txt), FadeIn(txt_lab), GrowArrow(a_in), run_time=0.9)
        self.wait(0.2)

        # --- 3.5-9 s: Q-Former: 3 learned queries each read all 9 patch tokens
        queries = VGroup(*(Square(0.36).set_fill(QUERY_COLOR, 0).set_stroke(QUERY_COLOR, 2) for _ in range(3)))
        queries.arrange(RIGHT, buff=0.16).move_to([col_x, ROW_Y, 0])
        qf_box = SurroundingRectangle(queries, buff=0.2).set_stroke(QUERY_COLOR, 2)
        qf_lab = Text("Q-Former", font_size=24, fill_color=QUERY_COLOR).next_to(qf_box, DOWN, buff=0.12)
        count = Text("32", font_size=30, weight=BOLD, fill_color=QUERY_COLOR).next_to(qf_box, LEFT, buff=0.25)

        self.play(ShowCreation(qf_box), FadeIn(qf_lab), FadeIn(queries), run_time=0.8)
        looks = []
        for q in queries:
            lines = VGroup(*(Line(q.get_top(), p.get_bottom(), buff=0.04).set_stroke(QUERY_COLOR, 1.5)
                             for p in patches))
            looks.append(AnimationGroup(ShowPassingFlash(lines, time_width=0.6, run_time=1.0),
                                        q.animate.set_fill(QUERY_COLOR, 0.9)))
        self.play(LaggedStart(*looks, lag_ratio=0.4), run_time=2.4)
        self.play(FadeIn(count, shift=0.1 * RIGHT), run_time=0.5)
        self.wait(1.8)

        # --- 9-13 s: through a linear layer, into the LLM input in front of the text
        lin = RoundedRectangle(width=1.0, height=0.5, corner_radius=0.1).move_to([-1.5, ROW_Y, 0])
        lin.set_fill(GREY_E, 0.8).set_stroke(QUERY_COLOR, 2)
        lin_lab = Text("linear", font_size=20).move_to(lin)
        a_q = Arrow(qf_box.get_right(), lin.get_left(), buff=0.1, stroke_width=3).set_color(GREY_B)
        a_l = Arrow(lin.get_right(), [xs[0] - 0.2, ROW_Y, 0], buff=0.1, stroke_width=3).set_color(GREY_B)
        self.play(FadeIn(lin), FadeIn(lin_lab), GrowArrow(a_q), GrowArrow(a_l), run_time=0.5)
        img_toks = VGroup(*(token(QUERY_COLOR, 0.3).set_stroke(HIGHLIGHT, 2) for _ in range(3)))
        for t, x in zip(img_toks, xs[:3]):
            t.move_to([x, ROW_Y, 0])
        flying = queries.copy()
        self.play(flying.animate.arrange(RIGHT, buff=0.02).scale(0.6).move_to(lin), run_time=0.8)
        self.play(ReplacementTransform(flying, img_toks), run_time=1.2)
        self.wait(1.5)

        # --- 13-17 s: inside the LLM the text reads those 3 tokens like words in front of it
        arcs = VGroup(*(ArcBetweenPoints(t.get_top(), it.get_top(), angle=PI / 3).set_stroke(QUERY_COLOR, 1.5, 0.7)
                        for t in txt for it in img_toks))
        self.play(LaggedStart(*(ShowCreation(a) for a in arcs), lag_ratio=0.04), run_time=1.5)
        self.play(Indicate(img_toks, color=HIGHLIGHT, scale_factor=1.15), run_time=0.8)
        self.wait(0.8)
        self.play(FadeOut(arcs), run_time=0.5)

        # --- 17-22 s: what got squeezed out: 9 patch tokens became 3
        ghosts = VGroup(*(Square(0.3).set_fill(opacity=0).set_stroke(VISION_COLOR, 2)
                          .move_to([xs[0] - 0.5 * (k + 1), ROW_Y, 0]) for k in range(6)))
        self.play(FadeOut(lin), FadeOut(lin_lab), FadeOut(a_l), FadeOut(a_q), run_time=0.3)
        self.play(LaggedStart(*(FadeIn(g) for g in reversed(ghosts)), lag_ratio=0.1), run_time=0.8)
        self.play(ghosts.animate.set_stroke(opacity=0.45), run_time=0.8)
        brace_p = Brace(patches, UP, buff=0.08).set_color(VISION_COLOR)
        lab_p = Text("256", font_size=26, weight=BOLD, fill_color=VISION_COLOR).next_to(brace_p, UP, buff=0.06)
        self.play(FadeOut(a2), GrowFromCenter(brace_p), FadeIn(lab_p), run_time=0.8)
        self.play(Indicate(count, color=HIGHLIGHT, scale_factor=1.3), run_time=0.8)
        self.wait(1.9)


# ---------------------------------------------------------------------------
# 5 · LLaVA: every patch token through an MLP, all of them in front of the text
# ---------------------------------------------------------------------------
class LLaVAProject(Scene):
    """Animation only. Same layout as BLIP2QFormer, but no compression: all 9 patch tokens
    go through an MLP into the LLM input. Then the input rows of the three models side by side."""

    def construct(self):
        title = scene_title("LLaVA (2023)")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        # --- 1-3 s: image encoder (left), LLM (right): same places as in BLIP-2
        col_x = -4.6
        cat = cat_image(1.1).move_to([col_x, 2.05, 0])
        enc = RoundedRectangle(width=2.8, height=0.6, corner_radius=0.12).move_to([col_x, 0.6, 0])
        enc.set_fill(GREY_E, 0.8).set_stroke(GREY_B, 2)
        enc_lab = Text("image encoder", font_size=22).move_to(enc)
        a1 = Arrow(cat.get_bottom(), enc.get_top(), buff=0.06, stroke_width=3).set_color(GREY_B)
        rng = np.random.default_rng(7)
        patches = VGroup(*(token(VISION_COLOR, 0.3, rng.uniform(0.5, 0.95)) for _ in range(9)))
        patches.arrange(RIGHT, buff=0.06).move_to([col_x, -0.75, 0])
        a2 = Arrow(enc.get_bottom(), patches.get_top(), buff=0.06, stroke_width=3).set_color(GREY_B)

        xs = [1.6 + 0.5 * k for k in range(-8, 7)]        # 9 image slots, then the 6 question words
        txt = VGroup(*(token(TEXT_COLOR, 0.3).move_to([x, ROW_Y, 0]) for x in xs[9:]))
        txt_lab = VGroup(*(Text(w, font_size=18, fill_color=GREY_A).move_to([x, ROW_Y - 0.36, 0])
                           for w, x in zip(QUESTION, xs[9:])))
        box, layers = llm_box([3.6, 0.45, 0], width=4.8, height=3.4)
        box.set_stroke(GREY_B, 2)
        llm_lab = Text("LLM", font_size=28, weight=BOLD, fill_color=TEXT_COLOR).next_to(box, UP, buff=0.12)
        a_in = Arrow([3.6, ROW_Y + 0.2, 0], box.get_bottom(), buff=0.1, stroke_width=3).set_color(GREY_B)

        self.play(FadeIn(cat), GrowArrow(a1), FadeIn(enc), FadeIn(enc_lab), run_time=0.6)
        self.play(GrowArrow(a2), LaggedStart(*(FadeIn(p, shift=0.2 * DOWN) for p in patches), lag_ratio=0.08),
                  FadeIn(box), FadeIn(layers), FadeIn(llm_lab), FadeIn(txt), FadeIn(txt_lab), GrowArrow(a_in),
                  run_time=0.9)
        self.wait(0.3)

        # --- 3-7 s: each patch token goes through the MLP; all 9 land in front of the text
        mlp = RoundedRectangle(width=3.4, height=0.55, corner_radius=0.12).move_to([col_x, ROW_Y, 0])
        mlp.set_fill(GREY_E, 0.8).set_stroke(VISION_COLOR, 2)
        mlp_lab = Text("MLP", font_size=22, weight=BOLD).next_to(mlp, DOWN, buff=0.12)
        a3 = Arrow(patches.get_bottom(), mlp.get_top(), buff=0.08, stroke_width=3).set_color(GREY_B)
        self.play(FadeIn(mlp), FadeIn(mlp_lab), GrowArrow(a3), run_time=0.6)

        img_toks = VGroup(*(token(VISION_COLOR, 0.3).set_stroke(HIGHLIGHT, 2).move_to([x, ROW_Y, 0])
                            for x in xs[:9]))
        flying = patches.copy()
        self.play(LaggedStart(*(f.animate.set_y(ROW_Y) for f in flying), lag_ratio=0.08), run_time=1.0)
        self.play(LaggedStart(*(ReplacementTransform(f, t) for f, t in zip(flying, img_toks)), lag_ratio=0.08),
                  run_time=1.4)
        brace = Brace(img_toks, DOWN, buff=0.1).set_color(VISION_COLOR)
        count = Text("576", font_size=28, weight=BOLD, fill_color=VISION_COLOR).next_to(brace, DOWN, buff=0.06)
        self.play(GrowFromCenter(brace), FadeIn(count), run_time=0.6)
        self.wait(1.2)

        # --- 7-15 s: the LLM input of the three models, one under the other
        self.play(*(FadeOut(m) for m in (cat, a1, enc, enc_lab, a2, patches, mlp, mlp_lab, a3,
                                         box, layers, llm_lab, a_in, txt_lab, brace, count)), run_time=0.6)

        right = 4.4                                            # every row ends here
        names = ["Flamingo", "BLIP-2", "LLaVA"]
        row_y = [1.3, 0.0, -1.3]

        def slots(n_img, y):
            return [right - 0.5 * (n_img + 6 - 1 - k) for k in range(n_img + 6)], y

        # LLaVA: the row that is already on screen slides into place
        llava_x, _ = slots(9, row_y[2])
        self.play(*(t.animate.move_to([x, row_y[2], 0]) for t, x in zip(list(img_toks) + list(txt), llava_x)),
                  run_time=1.0)

        fl_x, _ = slots(0, row_y[0])
        fl_row = VGroup(*(token(TEXT_COLOR, 0.3).move_to([x, row_y[0], 0]) for x in fl_x))
        bl_x, _ = slots(3, row_y[1])
        bl_row = VGroup(*(token(QUERY_COLOR if k < 3 else TEXT_COLOR, 0.3).move_to([x, row_y[1], 0])
                          for k, x in enumerate(bl_x)))
        for t in bl_row[:3]:
            t.set_stroke(HIGHLIGHT, 2)
        labels = VGroup(*(Text(n, font_size=28, weight=BOLD) for n in names))
        for lab, y in zip(labels, row_y):
            lab.move_to([0, y, 0]).align_to([-6.3, 0, 0], LEFT)
        counts = VGroup(
            Text("0", font_size=28, weight=BOLD, fill_color=GREY_B),
            Text("32", font_size=28, weight=BOLD, fill_color=QUERY_COLOR),
            Text("576", font_size=28, weight=BOLD, fill_color=VISION_COLOR),
        )
        for c, y in zip(counts, row_y):
            c.move_to([right + 1.0, y, 0])

        self.play(FadeIn(labels[2]), LaggedStart(FadeIn(fl_row), FadeIn(bl_row), lag_ratio=0.4),
                  FadeIn(labels[:2]), run_time=1.2)
        self.play(LaggedStart(*(FadeIn(c, shift=0.1 * LEFT) for c in counts), lag_ratio=0.3), run_time=0.9)
        self.play(Indicate(img_toks, color=HIGHLIGHT, scale_factor=1.12), run_time=0.9)
        self.wait(2.6)


# ---------------------------------------------------------------------------
# 6 · LLaVA-NeXT (AnyRes): cut a big image into tiles + one shrunk whole view
# ---------------------------------------------------------------------------
def big_scene_colors() -> list[list[list[str]]]:
    """Four 12×12 panels of a 24×24 picture, row-major: sun, sky / cat, tree."""
    return [art_colors(SUN_PIXELS), art_colors(SKY_PIXELS), vlm_cat_colors(), art_colors(TREE_PIXELS)]


def panel(colors, size: float) -> VGroup:
    n = len(colors)
    return VGroup(*(pixel_square(colors[i][j], size / n) for i in range(n) for j in range(n))).arrange_in_grid(n, n, buff=0)


def shrunk_whole(panels, size: float) -> VGroup:
    """The 24×24 picture squeezed to 12×12 (every other pixel): what a fixed-size encoder would see."""
    full = [[None] * 24 for _ in range(24)]
    for k, cols in enumerate(panels):
        r0, c0 = 12 * (k // 2), 12 * (k % 2)
        for i in range(12):
            for j in range(12):
                full[r0 + i][c0 + j] = cols[i][j]
    return panel([[full[2 * i][2 * j] for j in range(12)] for i in range(12)], size)


class AnyResTiles(Scene):
    """Animation only. A big picture -> 2×2 tiles + a shrunk whole view -> 5 passes through the same encoder
    -> 5 × 9 tokens in front of the text. Token counter 576 -> 2,880."""

    def construct(self):
        title = scene_title("LLaVA-NeXT (2024)")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        # --- 1-4 s: a big picture (4× the pixels of the usual 12×12)
        cols = big_scene_colors()
        tiles = VGroup(*(panel(c, 1.8) for c in cols)).arrange_in_grid(2, 2, buff=0).move_to([0, 0.6, 0])
        self.play(FadeIn(tiles, scale=0.95), run_time=0.9)
        self.wait(2.1)

        # --- 4-8 s: cut into 2×2 tiles, plus the whole picture shrunk to the encoder's size
        self.play(tiles.animate.arrange_in_grid(2, 2, buff=0.2).move_to([0, 0.6, 0]), run_time=0.8)
        xs = [-5.2, -2.6, 0.0, 2.6, 5.2]
        img_y, img_size = 1.75, 1.3
        whole = shrunk_whole(cols, img_size).move_to([xs[0], img_y, 0])
        whole_box = SurroundingRectangle(whole, buff=0.04).set_stroke(GREY_B, 2)
        self.play(*(t.animate.set_width(img_size).move_to([xs[k + 1], img_y, 0]) for k, t in enumerate(tiles)),
                  run_time=1.2)
        self.play(TransformFromCopy(tiles, whole), ShowCreation(whole_box), run_time=1.2)
        self.wait(0.8)

        # --- 8-13 s: all five go through the same image encoder, 9 tokens each
        enc = RoundedRectangle(width=13.0, height=0.55, corner_radius=0.12).move_to([0, 0.15, 0])
        enc.set_fill(GREY_E, 0.8).set_stroke(GREY_B, 2)
        enc_lab = Text("image encoder", font_size=22).move_to(enc)
        images = [whole] + list(tiles)
        downs = VGroup(*(Arrow(im.get_bottom(), [x, enc.get_top()[1], 0], buff=0.06, stroke_width=3)
                         .set_color(GREY_B) for im, x in zip(images, xs)))
        rng = np.random.default_rng(11)
        groups = VGroup()
        for x in xs:
            g = VGroup(*(token(VISION_COLOR, 0.2, rng.uniform(0.5, 0.95)) for _ in range(9)))
            groups.add(g.arrange(RIGHT, buff=0.04).move_to([x, -0.75, 0]))
        outs = VGroup(*(Arrow([x, enc.get_bottom()[1], 0], g.get_top(), buff=0.06, stroke_width=3)
                        .set_color(GREY_B) for x, g in zip(xs, groups)))
        self.play(FadeIn(enc), FadeIn(enc_lab), LaggedStart(*(GrowArrow(a) for a in downs), lag_ratio=0.1),
                  run_time=1.0)
        self.play(LaggedStart(*(AnimationGroup(GrowArrow(a), FadeIn(g, shift=0.2 * DOWN))
                                for a, g in zip(outs, groups)), lag_ratio=0.25), run_time=2.0)
        self.wait(1.5)

        # --- 13-18 s: every token goes in front of the text; the row runs across the screen
        step, size = 0.26, 0.2
        n_img = 45
        row_xs = [-6.6 + step * k for k in range(n_img + 6)]
        row_y = -2.55
        txt = VGroup(*(token(TEXT_COLOR, size).move_to([x, row_y, 0]) for x in row_xs[n_img:]))
        targets = [[x, row_y, 0] for x in row_xs[:n_img]]

        n = ValueTracker(0)
        counter = DecimalNumber(0, num_decimal_places=0, font_size=40, fill_color=VISION_COLOR)
        counter.add_updater(lambda m: m.set_value(int(round(n.get_value()))))
        counter.to_corner(DR, buff=0.5).shift(0.15 * UP)
        counter.add_updater(lambda m: m.to_corner(DR, buff=0.5).shift(0.15 * UP))
        self.play(FadeIn(txt), FadeIn(counter), run_time=0.5)

        flat = [t for g in groups for t in g]
        self.play(LaggedStart(*(t.animate.move_to(p).set_stroke(HIGHLIGHT, 1.5) for t, p in zip(flat, targets)),
                              lag_ratio=0.03),
                  n.animate.set_value(2880), FadeOut(outs), run_time=3.0, rate_func=linear)
        counter.clear_updaters()
        self.play(Indicate(counter, color=HIGHLIGHT, scale_factor=1.25), run_time=0.8)
        self.wait(3.2)


# ---------------------------------------------------------------------------
# 7 · Qwen2-VL: native size and shape, 2-D positions, merge 2×2 neighbours
# ---------------------------------------------------------------------------
PATCH_PX = 3          # pixels per patch side (toy)
PX = 0.13             # pixel size on screen


def pixel_grid(colors) -> VGroup:
    n, m = len(colors), len(colors[0])
    img = VGroup(*(pixel_square(colors[i][j], PX) for i in range(n) for j in range(m)))
    img.arrange_in_grid(n, m, buff=0)
    img.shape = (n, m)
    return img


def patch_lines(img: VGroup, step: int = PATCH_PX) -> VGroup:
    n, m = img.shape
    ul = img.get_corner(UL)
    lines = VGroup()
    for j in range(0, m + 1, step):
        lines.add(Line(ul + RIGHT * j * PX, ul + RIGHT * j * PX + DOWN * n * PX))
    for i in range(0, n + 1, step):
        lines.add(Line(ul + DOWN * i * PX, ul + DOWN * i * PX + RIGHT * m * PX))
    return lines.set_stroke(WHITE, 2, opacity=0.9)


def patch_center(img: VGroup, r: float, c: float) -> np.ndarray:
    """Centre of patch (r, c); fractional r, c allowed."""
    return img.get_corner(UL) + (c + 0.5) * PATCH_PX * PX * RIGHT + (r + 0.5) * PATCH_PX * PX * DOWN


class NativeResolution(Scene):
    """Animation only. A wide and a tall picture keep their own shape (no squashing into a square);
    every patch knows its (row, col); neighbouring 2×2 patches merge into one token; the two token
    rows end up with different lengths."""

    def construct(self):
        title = scene_title("Qwen2-VL (2024)")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        # --- 1-5 s: squashed into a square? no: each picture springs back to its own shape
        sun, tree = art_colors(SUN_PIXELS), art_colors(TREE_PIXELS)
        wide_cols = [sun[i] + tree[i] for i in range(12)]                       # 12 × 24
        tall_cols = art_colors(["B" * 12] * 6) + vlm_cat_colors()               # 18 × 12
        wide = pixel_grid(wide_cols).move_to([-3.4, 1.0, 0])
        tall = pixel_grid(tall_cols).move_to([3.4, 1.0, 0])
        squashed = [im.copy().stretch_to_fit_width(2.2).stretch_to_fit_height(2.2).move_to(im) for im in (wide, tall)]
        self.play(*(FadeIn(s) for s in squashed), run_time=0.6)
        self.wait(0.5)
        self.play(ReplacementTransform(squashed[0], wide), ReplacementTransform(squashed[1], tall), run_time=1.0)
        grids = [patch_lines(wide), patch_lines(tall)]
        self.play(*(ShowCreation(g, lag_ratio=0.05) for g in grids), run_time=0.9)
        self.wait(0.6)

        # --- 5-9 s: every patch has a 2-D position (row, col)
        coords = VGroup()
        for im in (wide, tall):
            n, m = im.shape[0] // PATCH_PX, im.shape[1] // PATCH_PX
            for r in range(n):
                coords.add(Text(str(r), font_size=16, fill_color=GREY_B)
                           .move_to(patch_center(im, r, 0) + (PATCH_PX * PX * 0.5 + 0.18) * LEFT))
            for c in range(m):
                coords.add(Text(str(c), font_size=16, fill_color=GREY_B)
                           .move_to(patch_center(im, 0, c) + (PATCH_PX * PX * 0.5 + 0.16) * UP))
        picks = [(wide, 1, 5), (tall, 4, 2)]
        marks, mark_labs = VGroup(), VGroup()
        for im, r, c in picks:
            sq = Square(PATCH_PX * PX).move_to(patch_center(im, r, c)).set_stroke(HIGHLIGHT, 4)
            marks.add(sq)
            mark_labs.add(Text(f"({r}, {c})", font_size=24, fill_color=HIGHLIGHT).next_to(im, DOWN, buff=0.2))
        self.play(LaggedStart(*(FadeIn(t) for t in coords), lag_ratio=0.03), run_time=1.0)
        self.play(*(ShowCreation(s) for s in marks), *(FadeIn(l, shift=0.1 * UP) for l in mark_labs), run_time=0.8)
        self.wait(2.0)

        # --- 9-14 s: neighbouring 2×2 patches merge into one token (4× fewer)
        merge_lab = Text("2×2 → 1", font_size=30, weight=BOLD).move_to([0, 1.0, 0])
        coarse = [patch_lines(im, 2 * PATCH_PX).set_stroke(HIGHLIGHT, 3) for im in (wide, tall)]
        self.play(FadeIn(merge_lab, scale=0.8), FadeOut(coords), FadeOut(marks), FadeOut(mark_labs), run_time=0.6)
        self.play(*(ReplacementTransform(g, c) for g, c in zip(grids, coarse)), run_time=1.2)
        self.wait(0.8)

        # --- 12-20 s: each merged block becomes one token; the two rows have different lengths
        rng = np.random.default_rng(13)
        row_y = -2.3
        anims, braces, counts = [], VGroup(), VGroup()
        for im, cx in zip((wide, tall), (-3.4, 3.4)):
            n, m = im.shape
            blk = 2 * PATCH_PX
            blocks = [VGroup(*(im[(bi * blk + i) * m + bj * blk + j] for i in range(blk) for j in range(blk)))
                      for bi in range(n // blk) for bj in range(m // blk)]
            k = len(blocks)
            xs = [cx + (i - (k - 1) / 2) * 0.42 for i in range(k)]
            toks = VGroup(*(token(VISION_COLOR, 0.32, rng.uniform(0.55, 0.95)).move_to([x, row_y, 0]) for x in xs))
            anims += [TransformFromCopy(b, t) for b, t in zip(blocks, toks)]
            br = Brace(toks, DOWN, buff=0.1).set_color(VISION_COLOR)
            braces.add(br)
            counts.add(Text(str(k), font_size=28, weight=BOLD, fill_color=VISION_COLOR).next_to(br, DOWN, buff=0.06))
        self.play(LaggedStart(*anims, lag_ratio=0.1), run_time=2.4)
        self.play(*(GrowFromCenter(b) for b in braces), *(FadeIn(c) for c in counts), run_time=0.7)
        self.play(Indicate(counts, color=HIGHLIGHT, scale_factor=1.3), run_time=0.8)
        self.wait(3.2)


# ---------------------------------------------------------------------------
# 8 · Recap: where does the image go, and how many tokens?
# ---------------------------------------------------------------------------
AXIS_X, AXIS_Y0, AXIS_Y1 = -5.6, -2.6, 2.75


def tokens_y(n: float) -> float:
    """Log scale: 32 -> -1.8, 2,880 -> 2.1."""
    return -2.2 + (np.log10(n) - 1.3) * 2.0


class BridgeRecap(Scene):
    """Animation only. The opening timeline comes back; each model's glyph flies onto a map:
    x = inside the LLM layers vs. in the input, y = image tokens (log scale). The input side lights up."""

    def construct(self):
        # --- 0-2 s: the timeline from the opening
        axis, nodes = lineage_timeline()
        self.play(GrowArrow(axis), LaggedStart(*(FadeIn(nd, shift=0.2 * UP) for nd in nodes), lag_ratio=0.15),
                  run_time=1.2)
        self.wait(0.8)

        # --- 2-5 s: the timeline gives way to a map
        y_axis = Arrow([AXIS_X, AXIS_Y0, 0], [AXIS_X, AXIS_Y1, 0], buff=0, stroke_width=3).set_color(GREY_B)
        x_axis = Line([AXIS_X, AXIS_Y0, 0], [6.7, AXIS_Y0, 0]).set_stroke(GREY_B, 3)
        y_lab = Text("image tokens", font_size=22, fill_color=GREY_A).next_to(y_axis, UP, buff=0.1)
        zones = VGroup(
            Rectangle(width=4.6, height=AXIS_Y1 - AXIS_Y0 - 0.15).move_to([-3.0, (AXIS_Y0 + AXIS_Y1) / 2, 0]),
            Rectangle(width=6.5, height=AXIS_Y1 - AXIS_Y0 - 0.15).move_to([3.3, (AXIS_Y0 + AXIS_Y1) / 2, 0]),
        ).set_stroke(GREY_D, 2).set_fill(GREY_E, 0.25)
        zone_labs = VGroup(
            Text("inside layers", font_size=24, fill_color=GREY_A).move_to([-3.0, AXIS_Y0 - 0.35, 0]),
            Text("input", font_size=24, fill_color=GREY_A).move_to([3.3, AXIS_Y0 - 0.35, 0]),
        )
        ticks = VGroup()
        for n in (32, 64, 576, 2880):
            y = tokens_y(n)
            ticks.add(VGroup(
                DashedLine([AXIS_X, y, 0], [6.6, y, 0], dash_length=0.08).set_stroke(GREY_D, 1),
                Text(f"{n:,}", font_size=20, fill_color=GREY_B).next_to([AXIS_X, y, 0], LEFT, buff=0.12),
            ))

        self.play(FadeOut(axis), *(FadeOut(VGroup(nd[0], nd[2], nd[4])) for nd in nodes), run_time=0.6)
        self.play(GrowArrow(y_axis), ShowCreation(x_axis), FadeIn(zones), FadeIn(zone_labs), FadeIn(y_lab),
                  run_time=1.2)
        self.play(LaggedStart(*(FadeIn(t) for t in ticks), lag_ratio=0.2), run_time=0.8)

        # --- 5-9 s: each model lands on its spot
        spots = [(-3.0, tokens_y(64)), (0.9, tokens_y(32)), (2.4, tokens_y(576)), (4.0, tokens_y(2880)), (5.35, 1.3)]
        moves = []
        for nd, (x, y) in zip(nodes, spots):
            nm, gl = nd[1], nd[3]
            gl.generate_target()
            gl.target.scale(0.6).move_to([x, y, 0])
            nm.generate_target()
            nm.target.scale(0.62).next_to(gl.target, DOWN, buff=0.1)
            moves.append(AnimationGroup(MoveToTarget(gl), MoveToTarget(nm)))
        self.play(LaggedStart(*moves, lag_ratio=0.3), run_time=2.6)
        # Qwen2-VL has no fixed count: it slides with the picture's size
        lo, hi = tokens_y(256), AXIS_Y1 - 0.15
        mid = [6.15, (lo + hi) / 2, 0]
        span = VGroup(Arrow(mid, [6.15, hi, 0], buff=0, stroke_width=4),
                      Arrow(mid, [6.15, lo, 0], buff=0, stroke_width=4)).set_color(VISION_COLOR)
        self.play(GrowFromCenter(span), run_time=0.7)
        self.wait(0.5)

        # --- 9-12 s: they all ended up on the input side
        self.play(zones[1].animate.set_stroke(HIGHLIGHT, 3).set_fill(HIGHLIGHT, 0.08),
                  zone_labs[1].animate.set_fill(HIGHLIGHT), run_time=0.8)
        self.wait(2.6)
