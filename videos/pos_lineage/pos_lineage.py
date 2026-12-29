"""
How does a token know its position?  Transformer -> BERT / ViT -> T5 -> RoPE -> Qwen2-VL -> Qwen3-VL

Scene plan and narration drafts: videos/pos_lineage/PLAN.md
On screen: a title per scene plus the labels the animation needs; the narration explains.

Render:
    manimgl videos/pos_lineage/pos_lineage.py PosTitle -w --hd
    videos/pos_lineage/concat.sh   # joins all scenes
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manimlib import *

# shared pieces of the earlier videos (same palette and tokens)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cls_lineage"))
from cls_lineage import (  # noqa: E402
    HIGHLIGHT, VISION_COLOR, TEXT_COLOR, QUERY_COLOR, token, pixel_square, vlm_cat_colors,
)

POS_COLOR = HIGHLIGHT          # every piece of position information is yellow
KEY_COLOR = PURPLE_B
TITLE = "How does a token know its position?"


# ---------------------------------------------------------------------------
# 1 · Title + lineage timeline
# ---------------------------------------------------------------------------
LINEAGE = [
    # name, year, how the position gets in
    ("Transformer", "2017", "sin / cos"),
    ("BERT / ViT", "2018 · 2020", "learned table"),
    ("T5", "2019", "relative bias"),
    ("RoPE", "2021", "rotation"),
    ("Qwen2-VL", "2024", "rotation in 2-D"),
    ("Qwen3-VL", "2025", "t · h · w mixed"),
]

# the three M-RoPE axes, once they need telling apart (InterleavedMRoPE)
AXIS_COLORS = {"t": RED_B, "h": YELLOW, "w": TEAL_B}


def lineage_glyph(i: int) -> Mobject:
    """Tiny picture of each way to give a token its position (yellow = position information)."""
    if i == 0:   # Transformer: sine waves, fast to slow
        waves = VGroup()
        for k, freq in enumerate((3.0, 1.6, 0.8)):
            w = FunctionGraph(lambda x, f=freq: 0.13 * np.sin(f * x * PI), x_range=[-1, 1, 0.02])
            w.set_width(1.5, stretch=True).set_stroke(POS_COLOR, 2.5, opacity=1 - 0.25 * k)
            waves.add(w)
        return waves.arrange(DOWN, buff=0.12)
    if i == 1:   # BERT / ViT: a learned table, one row per position
        rng = np.random.default_rng(3)
        rows = VGroup()
        for _ in range(5):
            row = VGroup(*(Square(0.15).set_fill(POS_COLOR, rng.uniform(0.2, 0.95)).set_stroke(WHITE, 0.8, opacity=0.5)
                           for _ in range(4))).arrange(RIGHT, buff=0.03)
            rows.add(row)
        rows.arrange(DOWN, buff=0.03)
        idx = VGroup(*(Text(str(r), font_size=14, fill_color=GREY_B).next_to(row, LEFT, buff=0.08)
                       for r, row in enumerate(rows)))
        return VGroup(idx, rows)
    if i == 2:   # T5: attention-score bias, same value along each diagonal
        n, c = 5, 0.17
        cells = VGroup()
        for r in range(n):
            for col in range(n):
                d = abs(col - r)
                cells.add(Square(c).set_fill(POS_COLOR, 0.95 - 0.2 * d).set_stroke(BLACK, 1))
        return cells.arrange_in_grid(n, n, buff=0)
    if i == 3:   # RoPE: a vector turning on a circle
        r = 0.5
        circ = Circle(radius=r).set_stroke(GREY_C, 2)
        a0, a1 = 0 * DEGREES, 75 * DEGREES

        def hand(a, color, thick):
            return Arrow(ORIGIN, r * np.array([np.cos(a), np.sin(a), 0]), buff=0, thickness=thick,
                         tip_width_ratio=3.5, fill_color=color)

        ghost = hand(a0, GREY_B, 2.5)
        vec = hand(a1, QUERY_COLOR, 3.5)
        arc = Arc(radius=0.22, start_angle=a0, angle=a1 - a0).set_stroke(POS_COLOR, 3)
        return VGroup(circ, arc, ghost, vec)
    if i == 5:   # Qwen3-VL: t, h, w take turns across the clocks (fast to slow)
        strip = VGroup(*(Square(0.14).set_fill(AXIS_COLORS["thw"[k % 3]], 0.95 - 0.06 * k)
                         .set_stroke(WHITE, 0.8, opacity=0.5) for k in range(9))).arrange(RIGHT, buff=0.03)
        clocks = VGroup(*(Circle(radius=0.12).set_stroke(AXIS_COLORS["thw"[k % 3]], 2.5) for k in range(3)))
        clocks.arrange(RIGHT, buff=0.18).next_to(strip, UP, buff=0.15)
        return VGroup(clocks, strip)
    # Qwen2-VL: image tokens on a grid, positions along rows and columns
    grid = VGroup(*(token(VISION_COLOR, 0.2) for _ in range(9))).arrange_in_grid(3, 3, buff=0.05)
    right = Arrow(grid.get_corner(UL) + 0.15 * UP, grid.get_corner(UR) + 0.15 * UP, buff=0,
                  stroke_width=3, max_tip_length_to_length_ratio=0.2).set_color(POS_COLOR)
    down = Arrow(grid.get_corner(UL) + 0.15 * LEFT, grid.get_corner(DL) + 0.15 * LEFT, buff=0,
                 stroke_width=3, max_tip_length_to_length_ratio=0.2).set_color(POS_COLOR)
    return VGroup(grid, right, down)


def lineage_timeline() -> tuple[Arrow, list[Mobject]]:
    """Axis + one node (dot, name, year, glyph, caption) per model. Shared with the recap."""
    xs = np.linspace(-5.9, 5.9, len(LINEAGE))
    line_y = 0.55
    axis = Arrow([xs[0] - 0.8, line_y, 0], [xs[-1] + 0.8, line_y, 0], buff=0,
                 stroke_width=3, fill_color=GREY_C).set_color(GREY_C)
    nodes = []
    for i, (name, year, how) in enumerate(LINEAGE):
        x = xs[i]
        dot = Dot([x, line_y, 0], radius=0.09, fill_color=POS_COLOR)
        # align names and captions by their top edge so descenders (g, y) don't shift them
        nm = Text(name, font_size=28, weight=BOLD).set_x(x)
        nm.shift((line_y + 0.62 - nm.get_top()[1]) * UP)
        yr = Text(year, font_size=22, fill_color=GREY_B).next_to(dot, DOWN, buff=0.2)
        gl = lineage_glyph(i).move_to([x, line_y - 1.3, 0])
        cap = Text(how, font_size=21, fill_color=GREY_A).set_x(x)
        cap.shift((line_y - 2.15 - cap.get_top()[1]) * UP)
        nodes.append(Group(dot, nm, yr, gl, cap))
    return axis, nodes


class PosTitle(Scene):
    """Opening: the title, then the five-step timeline."""

    def construct(self):
        title = Text(TITLE, font_size=50, weight=BOLD, t2c={"position": POS_COLOR}).to_edge(UP, buff=0.6)
        self.play(Write(title), run_time=1.2)
        self.wait(0.4)

        axis, nodes = lineage_timeline()
        self.play(GrowArrow(axis), run_time=0.6)
        self.play(LaggedStart(*(FadeIn(nd, shift=0.25 * UP) for nd in nodes), lag_ratio=0.45), run_time=3.2)
        self.wait(2.5)


# ---------------------------------------------------------------------------
# 2 · Attention is order-blind: shuffle the words, the outputs only shuffle
# ---------------------------------------------------------------------------
D = 4                       # toy model width (same as the CLS video)
WORDS = ["I", "love", "AI"]


def toy_attention(words: list[str]) -> np.ndarray:
    """One self-attention layer with no position information, computed for real."""
    rng = np.random.default_rng(7)
    emb = {w: rng.normal(size=D) for w in WORDS}
    wq, wk, wv = (rng.normal(size=(D, D)) for _ in range(3))
    x = np.stack([emb[w] for w in words])
    q, k, v = x @ wq, x @ wk, x @ wv
    s = q @ k.T / np.sqrt(D)
    a = np.exp(s - s.max(axis=1, keepdims=True))
    a /= a.sum(axis=1, keepdims=True)
    return a @ v


def word_chip(w: str, color=TEXT_COLOR) -> VGroup:
    lab = Text(w, font_size=28, weight=BOLD)
    box = RoundedRectangle(width=max(lab.get_width() + 0.4, 0.9), height=0.62, corner_radius=0.12)
    box.set_fill(color, 0.25).set_stroke(color, 2)
    return VGroup(box, lab.move_to(box))


def out_column(vals: np.ndarray, lo: float, hi: float, cell=0.3) -> VGroup:
    col = VGroup(*(Square(cell).set_fill(TEXT_COLOR, 0.15 + 0.8 * (v - lo) / (hi - lo))
                   .set_stroke(WHITE, 1, opacity=0.5) for v in vals))
    return col.arrange(DOWN, buff=0.04)


class OrderBlind(Scene):
    """Animation only. "I love AI" and "AI love I" through the same attention layer:
    the outputs are the same three vectors, only shuffled. So position has to come from somewhere."""

    def construct(self):
        orders = [WORDS, ["AI", "love", "I"]]
        outs = [toy_attention(o) for o in orders]
        lo = min(o.min() for o in outs)
        hi = max(o.max() for o in outs)
        ys = [1.55, -1.45]

        rows = []
        for words, out, y in zip(orders, outs, ys):
            chips = VGroup(*(word_chip(w) for w in words)).arrange(RIGHT, buff=0.18).move_to([-3.4, y, 0])
            att = RoundedRectangle(width=2.2, height=1.1, corner_radius=0.15).move_to([0.2, y, 0])
            att.set_fill(GREY_E, 0.8).set_stroke(GREY_B, 2)
            att_lab = Text("attention", font_size=26).move_to(att)
            a_in = Arrow(chips.get_right(), att.get_left(), buff=0.15, thickness=3).set_color(GREY_B)
            cols = VGroup(*(out_column(v, lo, hi) for v in out)).arrange(RIGHT, buff=0.42).move_to([4.1, y, 0])
            col_labs = VGroup(*(Text(w, font_size=20, fill_color=GREY_A).next_to(c, DOWN, buff=0.12)
                                for w, c in zip(words, cols)))
            a_out = Arrow(att.get_right(), cols.get_left(), buff=0.2, thickness=3).set_color(GREY_B)
            rows.append(dict(words=words, chips=chips, att=VGroup(att, att_lab), a_in=a_in, a_out=a_out,
                             cols=cols, col_labs=col_labs))

        # --- 0-7 s: the two orders go through the same layer
        for r in rows:
            self.play(LaggedStart(*(FadeIn(c, shift=0.15 * UP) for c in r["chips"]), lag_ratio=0.2), run_time=0.7)
            self.play(GrowArrow(r["a_in"]), FadeIn(r["att"]), run_time=0.6)
            self.play(GrowArrow(r["a_out"]),
                      LaggedStart(*(GrowFromEdge(c, UP) for c in r["cols"]), lag_ratio=0.2),
                      FadeIn(r["col_labs"]), run_time=1.0)
            self.wait(0.6)

        # --- 7-10 s: link the same word's output in both rows, then unshuffle the bottom row
        top, bot = rows
        links = VGroup()
        for k, w in enumerate(top["words"]):
            j = bot["words"].index(w)
            links.add(Line(top["col_labs"][k].get_bottom(), bot["cols"][j].get_top(), buff=0.1)
                      .set_stroke(HIGHLIGHT, 2.5))
        self.play(LaggedStart(*(ShowCreation(l) for l in links), lag_ratio=0.25), run_time=1.0)
        self.wait(0.3)

        perm = [bot["words"].index(w) for w in top["words"]]
        anims = []
        for k, j in enumerate(perm):
            dx = top["cols"][k].get_x() - bot["cols"][j].get_x()
            for m in (bot["cols"][j], bot["col_labs"][j]):
                anims.append(m.animate(path_arc=-0.8 if dx > 0 else 0.8).shift(dx * RIGHT))
        self.play(FadeOut(links), *anims, run_time=1.2)
        eq = Text("=", font_size=60, weight=BOLD, fill_color=HIGHLIGHT).move_to(
            [top["cols"].get_x(), (top["col_labs"].get_bottom()[1] + bot["cols"].get_top()[1]) / 2, 0])
        self.play(FadeIn(eq, scale=1.5), run_time=0.5)
        self.wait(0.9)

        # --- 10-15 s: keep one row; a position tag per word, and two places it could go
        bot_all = VGroup(bot["chips"], bot["att"], bot["a_in"], bot["a_out"], bot["cols"], bot["col_labs"])
        top_all = VGroup(top["chips"], top["att"], top["a_in"], top["a_out"], top["cols"], top["col_labs"])
        self.play(FadeOut(bot_all), FadeOut(eq), top_all.animate.shift(0.55 * DOWN), run_time=0.8)

        tags = VGroup()
        for k in range(3):
            sq = Square(0.5).set_fill(POS_COLOR, 0.12).set_stroke(POS_COLOR, 2.5)
            tags.add(VGroup(sq, Text(str(k), font_size=26, weight=BOLD, fill_color=POS_COLOR).move_to(sq)))
        tags.arrange(RIGHT, buff=0.3).move_to([-1.6, -1.6, 0])
        self.play(LaggedStart(*(FadeIn(t, shift=0.2 * UP) for t in tags), lag_ratio=0.2), run_time=0.8)

        chips, att = top["chips"], top["att"][0]
        to_input = Arrow(tags.get_left() + 0.1 * UP, chips.get_bottom(), buff=0.15, thickness=4,
                         path_arc=-0.5).set_color(POS_COLOR)
        to_attn = Arrow(tags.get_right() + 0.1 * UP, att.get_bottom(), buff=0.15, thickness=4,
                        path_arc=0.5).set_color(POS_COLOR)
        self.play(GrowArrow(to_input), *(c[0].animate.set_stroke(POS_COLOR, 3) for c in chips), run_time=0.8)
        self.play(GrowArrow(to_attn), att.animate.set_stroke(POS_COLOR, 3), run_time=0.8)
        self.wait(1.6)


# ---------------------------------------------------------------------------
# 3 · Transformer (2017): sin / cos position vectors, added to the input
# ---------------------------------------------------------------------------
OMEGAS = [1.0, 0.3]          # toy frequencies: one fast pair, one slow pair (real: 1 / 10000^(2i/d))


def pe(p: float) -> np.ndarray:
    """Sinusoidal position vector, d = 4: [sin ω0p, cos ω0p, sin ω1p, cos ω1p]."""
    return np.array([f(w * p) for w in OMEGAS for f in (np.sin, np.cos)])


def scene_title(text: str) -> Text:
    return Text(text, font_size=40, weight=BOLD).to_edge(UP, buff=0.45)


def value_col(vals, color, lo, hi, cell=0.36, stroke=None) -> VGroup:
    col = VGroup(*(Square(cell).set_fill(color, 0.12 + 0.83 * (v - lo) / (hi - lo))
                   .set_stroke(stroke or WHITE, 2 if stroke else 1, opacity=1 if stroke else 0.5) for v in vals))
    return col.arrange(DOWN, buff=0.04)


class Sinusoidal(Scene):
    """Animation only. Four sine waves, fast to slow; a position reads one value off each = PE(pos).
    Each (sin, cos) pair is a clock hand turning with the position. PE is added to the word embedding once, at the input."""

    def construct(self):
        title = scene_title("Transformer (2017)")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        # --- 1-6 s: four waves over positions 0..8
        x0, step, amp = -5.0, 0.8, 0.35
        rows_y = [1.5, 0.5, -0.5, -1.5]

        def x_of(p):
            return x0 + step * p

        bases = VGroup(*(Line([x_of(0), y, 0], [x_of(8), y, 0]).set_stroke(GREY_D, 1.5) for y in rows_y))
        ticks = VGroup(*(Text(str(p), font_size=22, fill_color=GREY_B).move_to([x_of(p), -2.25, 0]) for p in range(9)))
        pos_lab = Text("position", font_size=22, fill_color=GREY_A).next_to(ticks, DOWN, buff=0.15)
        curves = VGroup()
        for k, y in enumerate(rows_y):
            curves.add(ParametricCurve(lambda p, k=k, y=y: np.array([x_of(p), y + amp * pe(p)[k], 0]),
                                       t_range=[0, 8, 0.02])
                       .set_stroke(POS_COLOR, 3, opacity=1.0 if k < 2 else 0.6))
        self.play(FadeIn(bases), FadeIn(ticks), FadeIn(pos_lab), run_time=0.8)
        self.play(LaggedStart(*(ShowCreation(c) for c in curves), lag_ratio=0.3), run_time=2.4)
        self.wait(0.6)

        # --- 6-10 s: stand at position 2 and read one value off every wave = PE(2)
        t = ValueTracker(2.0)
        vline = always_redraw(lambda: DashedLine([x_of(t.get_value()), 1.95, 0], [x_of(t.get_value()), -1.95, 0],
                                                 dash_length=0.08).set_stroke(WHITE, 2, opacity=0.7))
        dots = always_redraw(lambda: VGroup(*(
            Dot([x_of(t.get_value()), y + amp * pe(t.get_value())[k], 0], radius=0.08, fill_color=WHITE)
            for k, y in enumerate(rows_y))))
        cell = 0.5
        vec = always_redraw(lambda: VGroup(*(
            Square(cell).set_fill(POS_COLOR, 0.1 + 0.85 * (pe(t.get_value())[k] + 1) / 2)
            .set_stroke(WHITE, 1, opacity=0.6).move_to([4.8, y, 0]) for k, y in enumerate(rows_y))))
        vec_lab = Text("PE", font_size=30, weight=BOLD, fill_color=POS_COLOR).move_to([4.8, 2.2, 0])
        pos_num = always_redraw(lambda: Text(str(int(round(t.get_value()))), font_size=26, weight=BOLD)
                                .move_to([x_of(t.get_value()), 2.2, 0]))
        self.play(ShowCreation(vline), FadeIn(dots), FadeIn(pos_num), run_time=0.6)
        self.play(FadeIn(vec), FadeIn(vec_lab), run_time=0.8)
        self.wait(1.0)

        # --- 10-14 s: each (sin, cos) pair is a clock hand; walk the position and the hands turn
        clocks = VGroup()
        for k, cy in enumerate([1.0, -1.0]):
            c = [3.0, cy, 0]
            rim = Circle(radius=0.55).move_to(c).set_stroke(GREY_C, 2)
            hand = always_redraw(lambda k=k, c=c: Arrow(
                c, np.array(c) + 0.55 * np.array([np.cos(OMEGAS[k] * t.get_value()),
                                                np.sin(OMEGAS[k] * t.get_value()), 0]),
                buff=0, thickness=3.5, tip_width_ratio=3.5, fill_color=POS_COLOR))
            clocks.add(VGroup(rim, hand))
        # one brace per (sin, cos) pair of PE cells, pointing at its clock
        brackets = VGroup(*(Brace(Line([4.45, rows_y[2 * k] + 0.25, 0], [4.45, rows_y[2 * k + 1] - 0.25, 0]),
                                  LEFT, buff=0.05).set_color(GREY_B) for k in range(2)))
        self.play(FadeIn(clocks), FadeIn(brackets), run_time=0.8)
        self.play(t.animate.set_value(8.0), run_time=3.0, rate_func=linear)
        self.play(t.animate.set_value(1.0), run_time=1.6)
        self.wait(0.6)

        # --- 14-19 s: "I love AI": word embedding + PE(pos) = what goes into the model
        graph = VGroup(bases, ticks, pos_lab, curves, vline, dots, vec, vec_lab, pos_num, clocks, brackets)
        self.play(FadeOut(graph), run_time=0.6)
        for m in (vline, dots, vec, pos_num):
            m.clear_updaters()

        rng = np.random.default_rng(7)               # same embeddings as OrderBlind
        emb = {w: rng.normal(size=D) for w in WORDS}
        sums = [emb[w] + pe(p) for p, w in enumerate(WORDS)]
        lo = min(min(e.min() for e in emb.values()), min(s.min() for s in sums))
        hi = max(max(e.max() for e in emb.values()), max(s.max() for s in sums))
        xs = [-3.0, 0.0, 3.0]
        chips = VGroup(*(word_chip(w).move_to([x, -2.5, 0]) for w, x in zip(WORDS, xs)))
        col_y = -0.75
        embs = VGroup(*(value_col(emb[w], TEXT_COLOR, lo, hi).move_to([x - 0.55, col_y, 0]) for w, x in zip(WORDS, xs)))
        pes = VGroup(*(value_col(pe(p), POS_COLOR, -1, 1).move_to([x + 0.55, col_y, 0]) for p, x in enumerate(xs)))
        plus = VGroup(*(Text("+", font_size=34, weight=BOLD).move_to([x, col_y, 0]) for x in xs))
        pe_labs = VGroup(*(Text(str(p), font_size=22, weight=BOLD, fill_color=POS_COLOR).next_to(c, UP, buff=0.1)
                           for p, c in enumerate(pes)))
        self.play(LaggedStart(*(FadeIn(c, shift=0.15 * UP) for c in chips), lag_ratio=0.2),
                  LaggedStart(*(GrowFromEdge(e, DOWN) for e in embs), lag_ratio=0.2), run_time=0.8)
        self.play(FadeIn(plus), LaggedStart(*(FadeIn(c, shift=0.2 * LEFT) for c in pes), lag_ratio=0.2),
                  FadeIn(pe_labs), run_time=0.8)
        self.wait(0.4)
        results = VGroup(*(value_col(s, TEXT_COLOR, lo, hi, stroke=POS_COLOR).move_to([x, col_y, 0])
                           for s, x in zip(sums, xs)))
        self.play(*(ReplacementTransform(VGroup(e, p, pl, pl2), r)
                    for e, p, pl, pl2, r in zip(embs, pes, plus, pe_labs, results)), run_time=1.2)
        self.wait(0.4)

        # --- 19-22 s: the model only ever sees the sums: position enters once, at the input
        layers = RoundedRectangle(width=8.0, height=1.0, corner_radius=0.15).move_to([0, 1.7, 0])
        layers.set_fill(GREY_E, 0.8).set_stroke(GREY_B, 2)
        layers_lab = Text("layers", font_size=26).move_to(layers)
        ups = VGroup(*(Arrow(r.get_top(), [r.get_x(), layers.get_bottom()[1], 0], buff=0.12, thickness=3)
                       .set_color(GREY_B) for r in results))
        self.play(FadeIn(layers), FadeIn(layers_lab), LaggedStart(*(GrowArrow(a) for a in ups), lag_ratio=0.15),
                  run_time=0.8)
        frame = SurroundingRectangle(VGroup(results, chips), buff=0.2).set_stroke(POS_COLOR, 3)
        frame_lab = Text("+ PE", font_size=28, weight=BOLD, fill_color=POS_COLOR).next_to(frame, LEFT, buff=0.2)
        self.play(ShowCreation(frame), FadeIn(frame_lab), run_time=0.8)
        self.wait(2.6)


# ---------------------------------------------------------------------------
# 4 · BERT (2018) · ViT (2020): a learned table, one row per position
# ---------------------------------------------------------------------------
def cat_patches(size: float, gap: float) -> VGroup:
    """The 12×12 VLM cat as 3×3 patches of 4×4 pixels (row-major), pulled apart by `gap`."""
    colors = vlm_cat_colors()
    px = size / 12
    patches = VGroup()
    for pi in range(3):
        for pj in range(3):
            p = VGroup(*(pixel_square(colors[4 * pi + i][4 * pj + j], px) for i in range(4) for j in range(4)))
            patches.add(p.arrange_in_grid(4, 4, buff=0))
    return patches.arrange_in_grid(3, 3, buff=gap)


def toy_vit_similarity() -> np.ndarray:
    """Cosine similarity between 'learned' position embeddings of a 3×3 patch grid.
    Toy stand-in for ViT Fig. 7: after training, each embedding carries a row part and a column part."""
    rng = np.random.default_rng(11)
    basis = np.eye(6)                       # rows use dims 0-2, columns dims 3-5
    e = np.stack([basis[r] + basis[3 + c] + 0.12 * rng.normal(size=6) for r in range(3) for c in range(3)])
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    return e @ e.T


class LearnedPos(Scene):
    """Animation only. BERT keeps a table with one learned row per position; row 512 does not exist.
    ViT does the same for patches, and the learned rows end up knowing the grid."""

    def construct(self):
        title = scene_title("BERT (2018) · ViT (2020)")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        # --- 1-5 s: the table, and rows 0, 1, 2 added to "I love AI"
        rng = np.random.default_rng(5)
        cell, row_step, top_y, tx = 0.32, 0.45, 2.3, -4.0
        labels = ["0", "1", "2", "3", "4", None, "510", "511"]
        rows, idx = VGroup(), VGroup()
        for k, lab in enumerate(labels):
            y = top_y - k * row_step
            if lab is None:
                rows.add(Text("⋮", font_size=30, fill_color=GREY_B).move_to([tx, y, 0]))
                idx.add(VectorizedPoint([tx - 1.0, y, 0]))
                continue
            row = VGroup(*(Square(cell).set_fill(POS_COLOR, rng.uniform(0.15, 0.95)).set_stroke(WHITE, 1, opacity=0.5)
                           for _ in range(D))).arrange(RIGHT, buff=0.04).move_to([tx, y, 0])
            rows.add(row)
            idx.add(Text(lab, font_size=22, fill_color=GREY_B).next_to(row, LEFT, buff=0.2))
        self.play(LaggedStart(*(FadeIn(VGroup(i, r), shift=0.1 * DOWN) for i, r in zip(idx, rows)), lag_ratio=0.12),
                  run_time=1.5)
        self.wait(0.3)

        xs = [0.2, 2.2, 4.2]
        chips = VGroup(*(word_chip(w).move_to([x, 1.6, 0]) for w, x in zip(WORDS, xs)))
        plus = VGroup(*(Text("+", font_size=30, weight=BOLD).move_to([x, 0.95, 0]) for x in xs))
        copies = VGroup(*(rows[k].copy().move_to([x, 0.4, 0]) for k, x in enumerate(xs)))
        self.play(LaggedStart(*(FadeIn(c, shift=0.15 * UP) for c in chips), lag_ratio=0.2), run_time=0.6)
        self.play(FadeIn(plus),
                  LaggedStart(*(TransformFromCopy(rows[k], copies[k]) for k in range(3)), lag_ratio=0.25),
                  *(idx[k].animate.set_fill(POS_COLOR) for k in range(3)), run_time=1.2)
        self.wait(0.3)

        # training: every entry of the table is a parameter, so the values keep changing
        cells = [sq for k, r in enumerate(rows) if labels[k] is not None for sq in r]
        copy_cells = [sq for r in copies for sq in r]
        for _ in range(2):
            new = {id(sq): rng.uniform(0.15, 0.95) for sq in cells}
            anims = [sq.animate.set_fill(opacity=new[id(sq)]) for sq in cells]
            anims += [c.animate.set_fill(opacity=new[id(rows[k][j])])
                      for k in range(3) for j, c in enumerate(copies[k])]
            self.play(*anims, run_time=0.6)
        self.wait(0.4)

        # --- 8-11 s: a token at position 512 has no row
        miss_y = top_y - len(labels) * row_step
        slot = VGroup(*(Square(cell).set_fill(opacity=0).set_stroke(GREY_B, 2) for _ in range(D)))
        slot.arrange(RIGHT, buff=0.04).move_to([tx, miss_y, 0])
        slot_idx = Text("512", font_size=22, fill_color=RED).next_to(slot, LEFT, buff=0.2)
        far = word_chip("…").move_to([2.2, miss_y, 0])
        far_tag = Text("512", font_size=24, weight=BOLD, fill_color=POS_COLOR).next_to(far, DOWN, buff=0.12)
        q = Text("?", font_size=40, weight=BOLD, fill_color=RED).next_to(slot, RIGHT, buff=0.2)
        ask = Arrow(far.get_left(), q.get_right(), buff=0.2, thickness=3).set_color(GREY_B)
        self.play(FadeIn(far, shift=0.2 * LEFT), FadeIn(far_tag), run_time=0.6)
        self.play(GrowArrow(ask), FadeIn(slot), FadeIn(slot_idx), run_time=0.6)
        self.play(FadeIn(q, scale=1.6), slot.animate.set_stroke(RED, 2), run_time=0.6)
        self.wait(1.2)

        # --- 11-18 s: ViT: 3×3 patches get positions 0..8 the same way
        self.play(*(FadeOut(m) for m in (rows, idx, chips, plus, copies, slot, slot_idx, far, far_tag, ask, q)),
                  run_time=0.6)
        patches = cat_patches(2.4, 0.08).move_to([-4.2, 0.6, 0])
        self.play(FadeIn(patches, scale=0.95), run_time=0.6)

        flat_xs = [-5.6 + 0.78 * k for k in range(9)]
        row_y = -1.9
        flat = VGroup(*(p.copy().set_width(0.6).move_to([x, row_y, 0]) for p, x in zip(patches, flat_xs)))
        self.play(*(TransformFromCopy(p, f) for p, f in zip(patches, flat)),
                  patches.animate.set_opacity(0.45), run_time=1.2)
        tags = VGroup(*(Text(str(k), font_size=22, weight=BOLD, fill_color=POS_COLOR)
                        .next_to(p, DOWN, buff=0.12) for k, p in enumerate(flat)))
        self.play(LaggedStart(*(FadeIn(t, shift=0.1 * UP) for t in tags), lag_ratio=0.08), run_time=0.6)
        self.wait(0.3)

        sim = toy_vit_similarity()
        others = sim[~np.eye(9, dtype=bool)]
        lo, hi = others.min(), others.max()
        hc = 0.8
        heat_center = np.array([3.6, 0.7, 0])

        def heat(pick: int) -> VGroup:
            sq = VGroup()
            for j in range(9):
                v = 1.0 if j == pick else 0.08 + 0.87 * (sim[pick, j] - lo) / (hi - lo)
                sq.add(Square(hc).set_fill(POS_COLOR, v).set_stroke(BLACK, 2))
            sq.arrange_in_grid(3, 3, buff=0).move_to(heat_center)
            sq[pick].set_stroke(WHITE, 4)
            return sq

        grid = heat(4)
        heat_lab = Text("similarity", font_size=24, fill_color=GREY_A).next_to(grid, UP, buff=0.2)
        def boxes(k):
            return VGroup(SurroundingRectangle(VGroup(flat[k], tags[k]), buff=0.06).set_stroke(WHITE, 3),
                          SurroundingRectangle(patches[k], buff=0.02).set_stroke(WHITE, 3))

        pick_box = boxes(4)
        self.play(ShowCreation(pick_box), FadeIn(grid), FadeIn(heat_lab), run_time=0.8)
        self.wait(1.4)
        self.play(Transform(pick_box, boxes(0)), Transform(grid, heat(0)), run_time=0.8)
        self.wait(2.0)


# ---------------------------------------------------------------------------
# 5 · T5 (2019): a learned bias per distance, added to the attention scores
# ---------------------------------------------------------------------------
N_T5 = 5
# toy learned bias per relative distance d = j - i (keys ahead and behind get different values)
T5_BIAS = {0: 1.0, 1: 0.72, -1: 0.62, 2: 0.46, -2: 0.4, 3: 0.3, -3: 0.24, 4: 0.04, -4: 0.0}


def bucketed(b: dict) -> dict:
    """Far distances share one value: |d| >= 3 falls into one bucket per side."""
    out = dict(b)
    for sign in (1, -1):
        v = (b[3 * sign] + b[4 * sign]) / 2
        out[3 * sign] = out[4 * sign] = v
    return out


def matrix(vals: np.ndarray, color, lo: float, hi: float, cell=0.5) -> VGroup:
    n = vals.shape[0]
    sq = VGroup(*(Square(cell).set_fill(color, 0.08 + 0.87 * (vals[i, j] - lo) / (hi - lo)).set_stroke(BLACK, 2)
                  for i in range(n) for j in range(n)))
    return sq.arrange_in_grid(n, n, buff=0)


class RelativeBias(Scene):
    """Animation only. No position on the input. The attention scores get a bias that depends only on
    the distance j - i: diagonal stripes. Shift the whole sentence and nothing changes. Far distances share a bucket."""

    def construct(self):
        title = scene_title("T5 (2019)")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        n, c, y0 = N_T5, 0.6, 0.0
        rng = np.random.default_rng(21)
        scores = rng.uniform(-0.6, 0.6, size=(n, n))
        d = np.array([[j - i for j in range(n)] for i in range(n)])

        def bias_mat(b):
            return np.vectorize(lambda x: b[x])(d)

        bias = bias_mat(T5_BIAS)

        # --- 1-4 s: plain q·k scores; nothing was added to the input
        s_mat = matrix(scores, WHITE, -0.6, 0.6, c).move_to([-4.7, y0, 0])
        s_lab = Text("q · k", font_size=28).next_to(s_mat, UP, buff=0.55)
        no_pe = Text("+ PE", font_size=30, weight=BOLD, fill_color=POS_COLOR).next_to(s_mat, DOWN, buff=0.5)
        strike = Line(no_pe.get_corner(DL) + 0.1 * LEFT, no_pe.get_corner(UR) + 0.1 * RIGHT).set_stroke(RED, 5)
        self.play(FadeIn(s_mat), FadeIn(s_lab), run_time=0.8)
        self.play(FadeIn(no_pe), run_time=0.4)
        self.play(ShowCreation(strike), no_pe.animate.set_opacity(0.4), run_time=0.5)
        self.wait(0.3)

        # --- 4-9 s: the bias matrix: every cell is labelled with its distance j - i
        b_frame = VGroup(*(Square(c).set_fill(opacity=0).set_stroke(GREY_C, 1.5) for _ in range(n * n)))
        b_frame.arrange_in_grid(n, n, buff=0).move_to([0, y0, 0])
        keys = VGroup(*(Text(str(j), font_size=24, fill_color=POS_COLOR).move_to(b_frame[j].get_center() + 0.6 * UP)
                        for j in range(n)))
        qrys = VGroup(*(Text(str(i), font_size=24, fill_color=POS_COLOR)
                        .move_to(b_frame[i * n].get_center() + 0.62 * LEFT) for i in range(n)))
        b_lab = Text("bias", font_size=28, fill_color=POS_COLOR).next_to(b_frame, UP, buff=0.55)
        self.play(FadeIn(b_frame), FadeIn(keys), FadeIn(qrys), FadeIn(b_lab), run_time=0.8)
        dists = VGroup()
        for i in range(n):
            for j in range(n):
                t = Text(str(j - i), font_size=24, weight=BOLD).move_to(b_frame[i * n + j])
                dists.add(t.set_backstroke(BLACK, 4))
        self.play(LaggedStart(*(FadeIn(t, scale=0.7) for t in dists), lag_ratio=0.03), run_time=1.4)
        b_mat = matrix(bias, POS_COLOR, 0, 1, c).move_to(b_frame)
        self.add(b_mat, dists)
        b_mat.set_opacity(0)
        self.play(*(sq.animate.set_fill(POS_COLOR, 0.08 + 0.87 * bias[k // n, k % n]).set_stroke(BLACK, 2, 1)
                    for k, sq in enumerate(b_mat)), FadeOut(b_frame), run_time=1.0)
        self.wait(1.0)

        # --- 9-13 s: scores + bias = the scores softmax sees
        plus = Text("+", font_size=48, weight=BOLD).move_to([-2.75, y0, 0])
        eq = Text("=", font_size=48, weight=BOLD).move_to([2.35, y0, 0])
        total = scores + bias
        t_lo, t_hi = total.min(), total.max()
        r_mat = matrix(total, WHITE, t_lo, t_hi, c).move_to([4.7, y0, 0])
        self.play(FadeIn(plus), FadeIn(eq), run_time=0.4)
        self.play(TransformFromCopy(s_mat, r_mat), TransformFromCopy(b_mat, r_mat.copy().set_opacity(0)),
                  run_time=1.2)
        sm_arrow = Arrow(r_mat.get_bottom(), r_mat.get_bottom() + 0.9 * DOWN, buff=0.1, thickness=3).set_color(GREY_B)
        sm_lab = Text("softmax", font_size=26).next_to(sm_arrow, DOWN, buff=0.1)
        self.play(GrowArrow(sm_arrow), FadeIn(sm_lab), run_time=0.6)
        self.wait(1.2)

        # --- 13-17 s: slide the whole sentence 100 positions later: the distances, and so the bias, stay
        keys2 = VGroup(*(Text(str(100 + j), font_size=24, fill_color=POS_COLOR).move_to(k) for j, k in enumerate(keys)))
        qrys2 = VGroup(*(Text(str(100 + i), font_size=24, fill_color=POS_COLOR).move_to(q).align_to(q, RIGHT)
                         for i, q in enumerate(qrys)))
        self.play(Transform(keys, keys2), Transform(qrys, qrys2), run_time=1.0)
        self.play(Indicate(dists, color=WHITE, scale_factor=1.15), Indicate(b_mat, color=POS_COLOR, scale_factor=1.04),
                  run_time=1.0)
        self.wait(1.2)

        # --- 17-20 s: far distances share one bucket
        bias2 = bias_mat(bucketed(T5_BIAS))
        total2 = scores + bias2
        far = [k for k in range(n * n) if abs(d[k // n, k % n]) >= 3]
        self.play(*(b_mat[k].animate.set_stroke(WHITE, 3) for k in far), run_time=0.5)
        self.play(*(b_mat[k].animate.set_fill(POS_COLOR, 0.08 + 0.87 * bias2[k // n, k % n]) for k in far),
                  *(r_mat[k].animate.set_fill(WHITE, 0.08 + 0.87 * (total2[k // n, k % n] - t_lo) / (t_hi - t_lo))
                    for k in far), run_time=1.0)
        self.wait(2.7)


# ---------------------------------------------------------------------------
# 6 · RoPE (2021): rotate q and k by their positions; the dot product only sees m - n
# ---------------------------------------------------------------------------
THETAS = [25 * DEGREES, 8 * DEGREES]      # toy: one fast pair, one slow pair
Q_BASE, K_BASE = 40 * DEGREES, 10 * DEGREES   # q starts 30° ahead of k
Q_LEN, K_LEN = 1.0, 0.8                   # |q|, |k| in data units


def rope_dot(m: float, n: float, thetas=THETAS[:1]) -> float:
    """q·k after rotating q by mθ and k by nθ, summed over the (2-D) pairs."""
    return sum(Q_LEN * K_LEN * np.cos((Q_BASE + m * th) - (K_BASE + n * th)) for th in thetas)


def rot_icon(color=POS_COLOR, r=0.13) -> VMobject:
    arc = Arc(radius=r, start_angle=100 * DEGREES, angle=-290 * DEGREES).set_stroke(color, 3)
    arc.add_tip(length=0.1, width=0.1)
    arc.get_tip().set_fill(color).set_stroke(width=0)
    return arc


class RotaryRoPE(Scene):
    """Animation only. q at position m is turned by mθ, k at position n by nθ: the angle between them, and so q·k,
    depends only on m - n. Every pair of dimensions is a clock with its own speed. Applied to q and k in every layer."""

    def construct(self):
        title = scene_title("RoPE (2021)")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        m, n = ValueTracker(0.0), ValueTracker(0.0)

        def clock(center, radius, th, tags=True):
            center = np.array(center)
            rim = Circle(radius=radius).move_to(center).set_stroke(GREY_C, 2)

            def tip(base, length, pos):
                a = base + pos.get_value() * th
                return center + radius * length * np.array([np.cos(a), np.sin(a), 0])

            qv = always_redraw(lambda: Arrow(center, tip(Q_BASE, Q_LEN, m), buff=0, thickness=5,
                                             tip_width_ratio=3.5, fill_color=QUERY_COLOR))
            kv = always_redraw(lambda: Arrow(center, tip(K_BASE, K_LEN, n), buff=0, thickness=5,
                                             tip_width_ratio=3.5, fill_color=KEY_COLOR))
            arc = always_redraw(lambda: Arc(
                radius=0.36 * radius, start_angle=K_BASE + n.get_value() * th,
                angle=(Q_BASE + m.get_value() * th) - (K_BASE + n.get_value() * th), arc_center=center)
                .set_stroke(WHITE, 4))
            parts = VGroup(rim, arc, kv, qv)
            if tags:
                q_tag = always_redraw(lambda: Text(f"q  {int(round(m.get_value()))}", font_size=30, weight=BOLD,
                                                   t2c={"q": QUERY_COLOR}, fill_color=POS_COLOR)
                                      .move_to(center + (tip(Q_BASE, Q_LEN, m) - center) * 1.28))
                k_tag = always_redraw(lambda: Text(f"k  {int(round(n.get_value()))}", font_size=30, weight=BOLD,
                                                   t2c={"k": KEY_COLOR}, fill_color=POS_COLOR)
                                      .move_to(center + (tip(K_BASE, K_LEN, n) - center) * 1.4))
                parts.add(q_tag, k_tag)
            return parts

        # --- 1-5 s: one circle, q and k, their angle, and q·k
        main = clock([-2.6, -0.3, 0], 2.0, THETAS[0])
        diff_lab = Text("m − n", font_size=32, weight=BOLD, fill_color=POS_COLOR)
        diff_val = Integer(0, font_size=40, fill_color=POS_COLOR)
        diff_val.add_updater(lambda d: d.set_value(int(round(m.get_value() - n.get_value()))))
        dot_lab = Text("q · k", font_size=32, weight=BOLD, t2c={"q": QUERY_COLOR, "k": KEY_COLOR})
        dot_val = DecimalNumber(rope_dot(0, 0), num_decimal_places=2, font_size=40)
        dot_val.add_updater(lambda d: d.set_value(rope_dot(m.get_value(), n.get_value())))
        panel = VGroup(VGroup(diff_lab, diff_val), VGroup(dot_lab, dot_val))
        for row, y in zip(panel, (0.6, -0.6)):
            row[0].move_to([3.2, y, 0], aligned_edge=RIGHT)
            row[1].next_to([3.6, y, 0], RIGHT, buff=0)
            row[1].add_updater(lambda d, y=y: d.next_to([3.6, y, 0], RIGHT, buff=0))
        self.play(FadeIn(main), run_time=1.0)
        self.play(FadeIn(panel), run_time=0.6)
        self.wait(0.6)

        # --- 5-10 s: q sits at position 3, k at position 1: turned by 3θ and 1θ
        self.play(m.animate.set_value(3), run_time=1.5)
        self.play(n.animate.set_value(1), run_time=0.9)
        self.play(Indicate(panel, color=HIGHLIGHT, scale_factor=1.08), run_time=0.8)
        self.wait(1.4)

        # --- 10-16 s: both four places later: everything turns, the angle and q·k stay
        self.play(m.animate.set_value(7), n.animate.set_value(5), run_time=2.2)
        self.play(Indicate(dot_val, color=HIGHLIGHT, scale_factor=1.3), run_time=0.8)
        self.wait(1.0)
        # only k moves: the distance changes, and so does q·k
        self.play(n.animate.set_value(6), run_time=0.9)
        self.wait(0.8)
        self.play(n.animate.set_value(5), run_time=0.7)
        self.wait(0.4)

        # --- 16-21 s: d = 4 is two pairs = two clocks, a fast one and a slow one (the sinusoidal clocks)
        self.play(FadeOut(main), FadeOut(panel), run_time=0.6)
        for mob in (diff_val, dot_val):
            mob.clear_updaters()
        clocks = VGroup(clock([-3.6, -0.1, 0], 1.6, THETAS[0], tags=False),
                        clock([0.6, -0.1, 0], 1.6, THETAS[1], tags=False))
        speeds = VGroup(*(Text(s, font_size=26, fill_color=GREY_A).next_to(c[0], DOWN, buff=0.25)
                          for s, c in zip(("fast", "slow"), clocks)))
        pos_lab = always_redraw(lambda: Text(f"q {int(round(m.get_value()))}   k {int(round(n.get_value()))}",
                                             font_size=30, weight=BOLD, fill_color=POS_COLOR,
                                             t2c={"q": QUERY_COLOR, "k": KEY_COLOR}).move_to([-1.5, 2.3, 0]))
        sum_lab = Text("q · k", font_size=32, weight=BOLD, t2c={"q": QUERY_COLOR, "k": KEY_COLOR}).move_to([4.6, 0.5, 0])
        sum_val = DecimalNumber(rope_dot(7, 5, THETAS), num_decimal_places=2, font_size=44).move_to([4.6, -0.3, 0])
        sum_val.add_updater(lambda d: d.set_value(rope_dot(m.get_value(), n.get_value(), THETAS)))
        self.play(FadeIn(clocks), FadeIn(speeds), FadeIn(pos_lab), FadeIn(sum_lab), FadeIn(sum_val), run_time=0.8)
        self.wait(0.4)
        self.play(m.animate.set_value(12), n.animate.set_value(10), run_time=2.4)
        self.play(Indicate(sum_val, color=HIGHLIGHT, scale_factor=1.3), run_time=0.8)
        self.wait(0.4)

        # --- 21-25 s: where it happens: q and k in every attention layer get turned; v does not
        sum_val.clear_updaters()
        self.play(*(FadeOut(mob) for mob in (clocks, speeds, pos_lab, sum_lab, sum_val)), run_time=0.6)
        bars = VGroup(*(RoundedRectangle(width=7.0, height=0.8, corner_radius=0.14)
                        .set_fill(GREY_E, 0.9).set_stroke(GREY_B, 2) for _ in range(4))).arrange(UP, buff=0.25)
        bars.move_to([0, 0.45, 0])
        rows = VGroup()
        for b in bars:
            row = VGroup()
            for k, (sym, col) in enumerate((("q", QUERY_COLOR), ("k", KEY_COLOR), ("v", GREY_B))):
                t = Text(sym, font_size=36, weight=BOLD, fill_color=col).move_to(b.get_center() + (k - 1) * 2.0 * RIGHT)
                row.add(t)
            rows.add(row)
        icons = VGroup(*(VGroup(rot_icon(r=0.18).next_to(r[0], RIGHT, buff=0.2), rot_icon(r=0.18).next_to(r[1], RIGHT, buff=0.2))
                         for r in rows))
        chips = VGroup(*(word_chip(w) for w in WORDS)).arrange(RIGHT, buff=0.3).move_to([0, -2.6, 0])
        up = Arrow(chips.get_top(), bars.get_bottom(), buff=0.12, thickness=3).set_color(GREY_B)
        self.play(FadeIn(chips), GrowArrow(up), LaggedStart(*(FadeIn(VGroup(b, r)) for b, r in zip(bars, rows)),
                                                            lag_ratio=0.15), run_time=1.0)
        self.play(LaggedStart(*(FadeIn(i, scale=0.5) for i in icons), lag_ratio=0.2), run_time=1.2)
        self.wait(2.8)


# ---------------------------------------------------------------------------
# 7 · Qwen2-VL (2024): M-RoPE splits the rotation into time, row and column
# ---------------------------------------------------------------------------
M_THETA = 40 * DEGREES        # one step on any of the three clocks (toy; same speed for all three)
TEXT_AFTER = ["What", "is", "it", "?"]


def small_chip(w: str) -> VGroup:
    lab = Text(w, font_size=22, weight=BOLD)
    box = RoundedRectangle(width=max(lab.get_width() + 0.3, 0.5), height=0.5, corner_radius=0.1)
    box.set_fill(TEXT_COLOR, 0.25).set_stroke(TEXT_COLOR, 2)
    return VGroup(box, lab.move_to(box))


class MRoPE(Scene):
    """Animation only. Flattened into one row, the patch above the centre is 3 positions away and the one to its left 1.
    M-RoPE gives every token three positions (t, h, w), each turning its own clock: up and left are both one step.
    Text tokens get the same number three times, so for text it is plain RoPE."""

    def construct(self):
        title = scene_title("Qwen2-VL (2024)")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        # --- 1-3 s: the cat as a 3×3 grid; up and left of the centre are both one step away
        grid = cat_patches(2.7, 0.08).move_to([-3.6, 0.75, 0])
        self.play(FadeIn(grid, scale=0.95), run_time=0.6)

        def frame(m, color=WHITE):
            return SurroundingRectangle(m, buff=0.03).set_stroke(color, 4)

        f4, f1, f3 = frame(grid[4]), frame(grid[1], POS_COLOR), frame(grid[3], POS_COLOR)
        # centre-to-centre arrows on top of the picture, outlined so they read on the pixels
        g_up = Arrow(grid[4].get_center(), grid[1].get_center(), buff=0.12, thickness=5).set_fill(POS_COLOR)
        g_left = Arrow(grid[4].get_center(), grid[3].get_center(), buff=0.12, thickness=5).set_fill(POS_COLOR)
        for a in (g_up, g_left):
            a.set_stroke(BLACK, 2)
        g_labs = VGroup(Text("1", font_size=34, weight=BOLD, fill_color=POS_COLOR).next_to(g_up, RIGHT, buff=0.1),
                        Text("1", font_size=34, weight=BOLD, fill_color=POS_COLOR).next_to(g_left, DOWN, buff=0.1))
        for lab in g_labs:
            lab.set_backstroke(BLACK, 6)
        self.play(ShowCreation(f4), ShowCreation(f1), ShowCreation(f3), GrowArrow(g_up), GrowArrow(g_left),
                  FadeIn(g_labs), run_time=0.8)
        self.wait(0.4)

        # --- 3-7 s: flattened into the LLM's input row with 1-D positions: up is now 3 away, left 1
        row_y, ps = -2.35, 0.5
        p_xs = [-6.3 + 0.6 * k for k in range(9)]
        flat = VGroup(*(p.copy().set_width(ps).move_to([x, row_y, 0]) for p, x in zip(grid, p_xs)))
        chips = VGroup(*(small_chip(w) for w in TEXT_AFTER))
        t_xs = [-0.6, 0.45, 1.4, 2.25]
        for c, x in zip(chips, t_xs):
            c.move_to([x, row_y, 0])
        self.play(*(TransformFromCopy(p, f) for p, f in zip(grid, flat)),
                  LaggedStart(*(FadeIn(c, shift=0.2 * LEFT) for c in chips), lag_ratio=0.15), run_time=1.2)
        nums = VGroup(*(Text(str(k), font_size=20, weight=BOLD, fill_color=POS_COLOR)
                        .next_to(m, DOWN, buff=0.12) for k, m in enumerate(list(flat) + list(chips))))
        self.play(LaggedStart(*(FadeIn(t) for t in nums), lag_ratio=0.05), run_time=0.5)

        def hop(a, b, h, label):
            arc = ArcBetweenPoints(flat[a].get_top() + 0.05 * UP, flat[b].get_top() + 0.05 * UP, angle=-h)
            arc.set_stroke(POS_COLOR, 3)
            lab = Text(label, font_size=34, weight=BOLD, fill_color=POS_COLOR).next_to(arc, UP, buff=0.05)
            return VGroup(arc, lab)

        h_left = hop(4, 3, -PI / 1.4, "1")
        h_up = hop(4, 1, -PI / 2.2, "3")
        f_flat = VGroup(frame(flat[4]), frame(flat[1], POS_COLOR), frame(flat[3], POS_COLOR))
        self.play(ShowCreation(h_left), FadeIn(f_flat), run_time=0.6)
        self.play(ShowCreation(h_up), run_time=0.6)
        self.play(Indicate(h_up[1], color=RED, scale_factor=1.5), run_time=0.8)
        self.wait(0.6)

        # --- 7-10 s: three clocks instead of one: t, h, w
        self.play(*(FadeOut(m) for m in (h_left, h_up, f_flat, nums, f1, f3, g_up, g_left, g_labs)), run_time=0.5)
        tv, hv, wv = ValueTracker(0.0), ValueTracker(0.0), ValueTracker(0.0)
        clocks = VGroup()
        for name, tr, x in (("t", tv, 1.4), ("h", hv, 3.2), ("w", wv, 5.0)):
            c = np.array([x, 1.15, 0])
            rim = Circle(radius=0.65).move_to(c).set_stroke(GREY_C, 2)
            hand = always_redraw(lambda tr=tr, c=c: Arrow(
                c, c + 0.65 * np.array([np.cos(PI / 2 - tr.get_value() * M_THETA),
                                        np.sin(PI / 2 - tr.get_value() * M_THETA), 0]),
                buff=0, thickness=4, tip_width_ratio=3.5, fill_color=POS_COLOR))
            lab = Text(name, font_size=30, weight=BOLD).next_to(rim, DOWN, buff=0.15)
            clocks.add(VGroup(rim, hand, lab))
        triple = always_redraw(lambda: Text(
            f"({int(round(tv.get_value()))}, {int(round(hv.get_value()))}, {int(round(wv.get_value()))})",
            font_size=34, weight=BOLD, fill_color=POS_COLOR).move_to([3.2, 2.35, 0]))
        self.play(LaggedStart(*(FadeIn(c, scale=0.8) for c in clocks), lag_ratio=0.2), FadeIn(triple), run_time=0.8)

        # --- 10-15 s: image tokens: t = 0, h = row, w = column
        coords = VGroup()
        for k, p in enumerate(grid):
            r, c = divmod(k, 3)
            coords.add(Text(f"0, {r}, {c}", font_size=24, weight=BOLD, fill_color=POS_COLOR)
                       .move_to(p).set_backstroke(BLACK, 5))
        # dim the picture so the coordinates read on top of it
        self.play(grid.animate.set_opacity(0.3), LaggedStart(*(FadeIn(t) for t in coords), lag_ratio=0.06),
                  run_time=1.0)

        sel = f4

        def pick(target, t, h, w, run=0.8):
            self.play(Transform(sel, frame(target)), tv.animate.set_value(t), hv.animate.set_value(h),
                      wv.animate.set_value(w), run_time=run)

        pick(grid[4], 0, 1, 1)
        self.wait(0.5)
        pick(grid[1], 0, 0, 1)          # one step up: only the h clock moves
        self.wait(0.5)
        pick(grid[4], 0, 1, 1, 0.6)
        pick(grid[3], 0, 1, 0)          # one step left: only the w clock moves
        self.wait(0.7)

        # --- 15-19 s: text after the image: three equal numbers, so the three clocks turn together = plain RoPE
        t_coords = VGroup(*(Text(f"{3 + k},{3 + k},{3 + k}", font_size=18, weight=BOLD, fill_color=POS_COLOR)
                            .next_to(c, DOWN, buff=0.12) for k, c in enumerate(chips)))
        self.play(FadeIn(t_coords), run_time=0.6)
        for k in range(3):
            v = 3 + k
            self.play(Transform(sel, frame(chips[k])), tv.animate.set_value(v), hv.animate.set_value(v),
                      wv.animate.set_value(v), run_time=1.0 if k == 0 else 0.8)
            self.wait(0.3)
        self.wait(2.4)


# ---------------------------------------------------------------------------
# 7b · Qwen3-VL (2025): interleaved M-RoPE, so every axis gets fast and slow clocks
# ---------------------------------------------------------------------------
N_CLOCKS = 12
CLOCK_OMEGAS = [1.6 * 0.7 ** k for k in range(N_CLOCKS)]      # toy: fast on the left, slow on the right


class InterleavedMRoPE(Scene):
    """Animation only. RoPE's clocks run fast to slow. Qwen2-VL handed them out in blocks (t t t t h h h h w w w w),
    so w only got slow clocks: one step in w barely moves anything. Qwen3-VL deals them out in turn (t h w t h w ...),
    so every axis has fast and slow clocks."""

    def construct(self):
        title = scene_title("Qwen3-VL (2025)")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        vals = {a: ValueTracker(0.0) for a in "thw"}
        x0, step, r = -4.5, 0.92, 0.32
        xs = [x0 + step * k for k in range(N_CLOCKS)]

        def clock_row(y, axes):
            row = VGroup()
            for k, (x, a) in enumerate(zip(xs, axes)):
                c = np.array([x, y, 0])
                rim = Circle(radius=r).move_to(c).set_stroke(GREY_C, 2)
                hand = always_redraw(lambda k=k, a=a, c=c: Arrow(
                    c, c + r * np.array([np.cos(PI / 2 - vals[a].get_value() * CLOCK_OMEGAS[k]),
                                         np.sin(PI / 2 - vals[a].get_value() * CLOCK_OMEGAS[k]), 0]),
                    buff=0, thickness=3, tip_width_ratio=3.5, fill_color=WHITE))
                lab = Text(a, font_size=22, weight=BOLD, fill_color=AXIS_COLORS[a]).next_to(rim, DOWN, buff=0.1)
                row.add(VGroup(rim, hand, lab))
            return row

        def paint(row):
            return [AnimationGroup(c[0].animate.set_stroke(AXIS_COLORS[c[2].text], 3), FadeIn(c[2]))
                    for c in row]

        # --- 1-4 s: RoPE's clocks, fast to slow; walk a text token and they all turn
        speed = Arrow([xs[0], 2.25, 0], [xs[-1], 2.25, 0], buff=0, thickness=3).set_color(GREY_C)
        fast = Text("fast", font_size=24, fill_color=GREY_A).next_to(speed, LEFT, buff=0.2)
        slow = Text("slow", font_size=24, fill_color=GREY_A).next_to(speed, RIGHT, buff=0.2)
        chunked_axes = ["t"] * 4 + ["h"] * 4 + ["w"] * 4
        top = clock_row(1.0, chunked_axes)
        for c in top:
            c[2].set_opacity(0)
        self.play(GrowArrow(speed), FadeIn(fast), FadeIn(slow),
                  LaggedStart(*(FadeIn(VGroup(c[0], c[1])) for c in top), lag_ratio=0.05), run_time=1.0)
        self.play(*(v.animate.set_value(2) for v in vals.values()), run_time=1.5)

        # --- 4-8 s: Qwen2-VL deals them out in blocks: one step in t swings, one step in w barely moves
        top_lab = Text("Qwen2-VL", font_size=24, weight=BOLD).next_to(top, LEFT, buff=0.3)
        for c in top:
            c[2].set_opacity(1)
        self.play(FadeIn(top_lab), LaggedStart(*paint(top), lag_ratio=0.04), run_time=0.8)
        self.wait(0.4)
        self.play(vals["t"].animate.set_value(3), run_time=0.8)
        self.wait(0.3)
        self.play(vals["w"].animate.set_value(3), run_time=0.8)
        w_box = SurroundingRectangle(top[8:], buff=0.12).set_stroke(RED, 3)
        self.play(ShowCreation(w_box), run_time=0.6)
        self.wait(0.8)

        # --- 8-13 s: Qwen3-VL deals them out in turn: every axis gets fast and slow clocks
        inter_axes = ["thw"[k % 3] for k in range(N_CLOCKS)]
        bot = clock_row(-1.5, inter_axes)
        bot_lab = Text("Qwen3-VL", font_size=24, weight=BOLD, fill_color=POS_COLOR).next_to(bot, LEFT, buff=0.3)
        self.play(FadeOut(w_box), FadeIn(bot_lab), LaggedStart(*(FadeIn(c) for c in bot), lag_ratio=0.05),
                  run_time=1.0)
        self.play(LaggedStart(*paint(bot), lag_ratio=0.04), run_time=0.6)
        self.wait(0.4)
        # the same single step in w on both rows
        self.play(vals["w"].animate.set_value(4), run_time=1.0)
        w_top = SurroundingRectangle(top[8:], buff=0.12).set_stroke(RED, 3)
        w_bot = VGroup(*(SurroundingRectangle(bot[k], buff=0.06).set_stroke(POS_COLOR, 3)
                         for k in range(N_CLOCKS) if inter_axes[k] == "w"))
        self.play(ShowCreation(w_top), LaggedStart(*(ShowCreation(b) for b in w_bot), lag_ratio=0.1), run_time=0.8)
        self.wait(0.6)
        self.play(vals["w"].animate.set_value(3), run_time=0.8)
        self.play(vals["w"].animate.set_value(4), run_time=0.8)
        self.wait(2.8)


# ---------------------------------------------------------------------------
# 8 · Recap: what is given (absolute / relative) × where it goes (input / attention)
# ---------------------------------------------------------------------------
class PosRecap(Scene):
    """Animation only. The opening timeline returns, then each method lands on a 2×2 map.
    RoPE turns by absolute positions but its dot product only sees distance: an arrow from absolute up to relative."""

    def construct(self):
        axis, nodes = lineage_timeline()
        self.play(GrowArrow(axis), LaggedStart(*(FadeIn(nd, shift=0.2 * UP) for nd in nodes), lag_ratio=0.15),
                  run_time=1.2)
        self.wait(0.8)

        # --- 2-4 s: the map
        qw, qh = 5.4, 2.6
        cols_x, rows_y = [-2.55, 2.95], [1.5, -1.2]
        quads = VGroup(*(Rectangle(width=qw, height=qh).move_to([x, y, 0]) for y in rows_y for x in cols_x))
        quads.set_stroke(GREY_D, 2).set_fill(GREY_E, 0.25)
        x_labs = VGroup(*(Text(t, font_size=26, fill_color=GREY_A).set_x(x)
                          for t, x in zip(("added to input", "inside attention"), cols_x)))
        for lab in x_labs:   # align by the top edge so descenders don't shift them
            lab.shift((rows_y[1] - qh / 2 - 0.2 - lab.get_top()[1]) * UP)
        y_labs = VGroup(*(Text(t, font_size=26, fill_color=GREY_A).move_to([-6.45, y, 0])
                          for t, y in zip(("relative", "absolute"), rows_y)))
        self.play(FadeOut(axis), *(FadeOut(VGroup(nd[0], nd[2], nd[4])) for nd in nodes), run_time=0.6)
        self.play(FadeIn(quads), FadeIn(x_labs), FadeIn(y_labs), run_time=1.0)

        # --- 4-8 s: every method lands on its spot
        spots = [(-3.9, -1.05), (-1.2, -1.05), (1.2, 1.65), (3.1, -1.05), (3.1, 1.65), (4.75, 1.65)]
        moves = []
        for nd, (x, y) in zip(nodes, spots):
            nm, gl = nd[1], nd[3]
            gl.generate_target()
            gl.target.scale(0.85).move_to([x, y + 0.2, 0])
            nm.generate_target()
            nm.target.scale(0.75).next_to(gl.target, DOWN, buff=0.15)
            moves.append(AnimationGroup(MoveToTarget(gl), MoveToTarget(nm)))
        self.play(LaggedStart(*moves, lag_ratio=0.3), run_time=2.6)

        # RoPE: rotated by absolute positions, yet q·k only sees the distance
        rope = nodes[3][3]
        lift = Arrow(rope.get_top() + 0.05 * UP, [rope.get_x(), rows_y[0] - qh / 2 + 0.2, 0], buff=0.05, thickness=5)
        lift.set_color(POS_COLOR)
        self.play(GrowArrow(lift), run_time=0.7)
        self.wait(0.5)

        # --- 8-12 s: the field moved to the top right: relative, inside attention
        self.play(quads[1].animate.set_stroke(POS_COLOR, 3).set_fill(POS_COLOR, 0.08),
                  x_labs[1].animate.set_fill(POS_COLOR), y_labs[0].animate.set_fill(POS_COLOR), run_time=0.8)
        self.wait(3.0)
