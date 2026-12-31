"""
How do we use fewer image tokens?  BLIP-2 -> Qwen2-VL / InternVL -> ToMe -> FastV -> VisionZip

Scene plan and narration drafts: videos/token_reduction/PLAN.md
On screen: a title per scene plus the labels the animation needs; the narration explains.

Render:
    manimgl videos/token_reduction/token_reduction.py ReduceTitle -w --hd   # or TokenCost, ...
    videos/token_reduction/concat.sh   # joins all scenes
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manimlib import *

# shared pieces of the earlier videos (same palette and tokens)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cls_lineage"))
from cls_lineage import (  # noqa: E402
    HIGHLIGHT, VISION_COLOR, TEXT_COLOR, QUERY_COLOR, CLS_COLOR, token, cls_chip, vlm_cat_colors,
    art_colors, SUN_PIXELS, SKY_PIXELS, TREE_PIXELS,
)

CUT_COLOR = HIGHLIGHT          # every "this is where tokens go away" mark is yellow
DROP_COLOR = GREY_D            # dropped tokens fade to grey
TITLE = "How do we use fewer image tokens?"


def scene_title(text: str) -> Text:
    return Text(text, font_size=40, weight=BOLD).to_edge(UP, buff=0.45)


# ---------------------------------------------------------------------------
# 1 · Title + lineage timeline
# ---------------------------------------------------------------------------
LINEAGE = [
    # name, year, how the tokens get fewer
    ("BLIP-2", "2023", "fixed queries"),
    ("Qwen2-VL · InternVL", "2024", "2×2 → 1"),
    ("ToMe", "2022", "merge similar"),
    ("FastV", "2024", "drop inside LLM"),
    ("VisionZip", "2025", "keep what CLS sees"),
]


def lineage_glyph(i: int) -> Mobject:
    """Tiny picture of each way to cut image tokens (yellow = where tokens go away)."""
    if i == 0:   # BLIP-2: many patch tokens read by a few learned queries
        patches = VGroup(*(token(VISION_COLOR, 0.17) for _ in range(7))).arrange(RIGHT, buff=0.04)
        queries = VGroup(*(token(QUERY_COLOR, 0.22) for _ in range(2))).arrange(RIGHT, buff=0.35)
        queries.next_to(patches, DOWN, buff=0.45)
        lines = VGroup(*(Line(p.get_bottom(), q.get_top()).set_stroke(GREY_B, 1, opacity=0.6)
                         for p in patches for q in queries))
        return VGroup(lines, patches, queries)
    if i == 1:   # Qwen2-VL / InternVL: four neighbours become one token
        quad = VGroup(*(token(VISION_COLOR, 0.2) for _ in range(4))).arrange_in_grid(2, 2, buff=0.04)
        quad_box = SurroundingRectangle(quad, buff=0.04).set_stroke(CUT_COLOR, 2.5)
        arrow = Arrow(LEFT * 0.3, RIGHT * 0.3, buff=0, thickness=3, tip_width_ratio=3.5, fill_color=GREY_B)
        one = token(VISION_COLOR, 0.26)
        return VGroup(VGroup(quad, quad_box), arrow, one).arrange(RIGHT, buff=0.15)
    if i == 2:   # ToMe: two look-alike tokens average into one (it counts for 2)
        a = token(interpolate_color(VISION_COLOR, WHITE, 0.15), 0.22)
        b = token(interpolate_color(VISION_COLOR, WHITE, 0.30), 0.22)
        pair = VGroup(a, b).arrange(RIGHT, buff=0.06)
        pair_box = SurroundingRectangle(pair, buff=0.04).set_stroke(CUT_COLOR, 2.5)
        arrow = Arrow(LEFT * 0.3, RIGHT * 0.3, buff=0, thickness=3, tip_width_ratio=3.5, fill_color=GREY_B)
        merged = token(interpolate_color(VISION_COLOR, WHITE, 0.22), 0.26)
        cnt = Text("2", font_size=16, weight=BOLD).move_to(merged)
        return VGroup(VGroup(pair, pair_box), arrow, VGroup(merged, cnt)).arrange(RIGHT, buff=0.15)
    if i == 3:   # FastV: LLM layers; after the 2nd layer the image-token row is half as long
        rows = VGroup()
        for k in range(4):
            n = 6 if k < 2 else 3
            row = VGroup(*(token(VISION_COLOR, 0.14) for _ in range(n)),
                         *(token(TEXT_COLOR, 0.14) for _ in range(2))).arrange(RIGHT, buff=0.03)
            rows.add(row)
        rows.arrange(UP, buff=0.07, aligned_edge=LEFT)
        cut = DashedLine(rows[1].get_corner(UL) + 0.035 * UP + 0.1 * LEFT,
                         rows[1].get_corner(UR) + 0.035 * UP + 0.1 * RIGHT, dash_length=0.05)
        cut.set_stroke(CUT_COLOR, 2.5)
        return VGroup(rows, cut)
    # VisionZip: the CLS token's attention picks the few tokens worth keeping
    chip = cls_chip(0.26)
    toks = VGroup(*(token(VISION_COLOR, 0.18) for _ in range(6))).arrange(RIGHT, buff=0.04)
    toks.next_to(chip, DOWN, buff=0.4)
    keep = (1, 4)
    for k, t in enumerate(toks):
        if k not in keep:
            t.set_fill(VISION_COLOR, 0.3).set_stroke(opacity=0.25)
    lines = VGroup(*(Line(chip.get_bottom(), toks[k].get_top(), buff=0.02)
                     .set_stroke(CUT_COLOR if k in keep else GREY_C, 2.5 if k in keep else 0.8,
                                 opacity=1 if k in keep else 0.5) for k in range(6)))
    return VGroup(lines, chip, toks)


def lineage_timeline() -> tuple[Line, list[Mobject]]:
    """Axis + one node (dot, name, year, glyph, caption) per model. Shared with the recap.
    The nodes follow the story order, not the years (ToMe 2022 comes third), so the axis is a
    plain line without an arrowhead: it should not read as a time axis."""
    xs = np.linspace(-5.4, 5.4, len(LINEAGE))
    line_y = 0.55
    axis = Line([xs[0] - 1.1, line_y, 0], [xs[-1] + 1.1, line_y, 0]).set_stroke(GREY_C, 3)
    nodes = []
    for i, (name, year, how) in enumerate(LINEAGE):
        x = xs[i]
        dot = Dot([x, line_y, 0], radius=0.09, fill_color=CUT_COLOR)
        # align names and captions by their top edge so descenders (g, p) don't shift them
        nm = Text(name, font_size=28, weight=BOLD).set_x(x)
        nm.set_max_width(2.55)
        nm.shift((line_y + 0.62 - nm.get_top()[1]) * UP)
        yr = Text(year, font_size=22, fill_color=GREY_B).next_to(dot, DOWN, buff=0.2)
        gl = lineage_glyph(i).move_to([x, line_y - 1.3, 0])
        cap = Text(how, font_size=21, fill_color=GREY_A).set_x(x)
        cap.shift((line_y - 2.15 - cap.get_top()[1]) * UP)
        nodes.append(Group(dot, nm, yr, gl, cap))
    return axis, nodes


class ReduceTitle(Scene):
    """Opening: the title, then the five-step timeline (story order, not year order)."""

    def construct(self):
        title = Text(TITLE, font_size=50, weight=BOLD, t2c={"fewer": CUT_COLOR}).to_edge(UP, buff=0.6)
        self.play(Write(title), run_time=1.2)
        self.wait(0.4)

        axis, nodes = lineage_timeline()
        self.play(ShowCreation(axis), run_time=0.6)
        self.play(LaggedStart(*(FadeIn(nd, shift=0.25 * UP) for nd in nodes), lag_ratio=0.45), run_time=3.2)
        self.wait(2.5)


# ---------------------------------------------------------------------------
# 2 · An image is expensive: 576 tokens vs ~10, tiles make it 2,880, attention grows as n²
# ---------------------------------------------------------------------------
N_IMG, N_TXT = 576, 10           # LLaVA-1.5: 24 × 24 patch tokens; a short question
CELL = 0.07                      # one token on screen (blocks are drawn at the true count)


def cat_image(size: float) -> VGroup:
    colors = vlm_cat_colors()
    n = len(colors)
    img = VGroup(*(Square(size / n).set_fill(colors[i][j], 1).set_stroke(GREY_D, 0.5)
                   for i in range(n) for j in range(n)))
    return img.arrange_in_grid(n, n, buff=0)


def cat_tiles(size: float, gap: float) -> VGroup:
    """The 12×12 cat cut into 2×2 tiles of 6×6 pixels, pulled apart by `gap`."""
    colors = vlm_cat_colors()
    px = size / 12
    tiles = VGroup()
    for ti in range(2):
        for tj in range(2):
            t = VGroup(*(Square(px).set_fill(colors[6 * ti + i][6 * tj + j], 1).set_stroke(GREY_D, 0.5)
                         for i in range(6) for j in range(6)))
            tiles.add(t.arrange_in_grid(6, 6, buff=0))
    return tiles.arrange_in_grid(2, 2, buff=gap)


def token_block(n_side: int, color, cell=CELL, seed=0) -> VGroup:
    """n_side × n_side tokens drawn as one block of small squares (true count, slight shade noise)."""
    rng = np.random.default_rng(seed)
    sq = VGroup(*(Square(cell).set_fill(color, rng.uniform(0.55, 0.95)).set_stroke(BLACK, 0.6)
                  for _ in range(n_side * n_side)))
    return sq.arrange_in_grid(n_side, n_side, buff=0)


def token_strip(n: int, color, cell=CELL) -> VGroup:
    return VGroup(*(Square(cell).set_fill(color, 0.9).set_stroke(BLACK, 0.6) for _ in range(n))).arrange(RIGHT, buff=0)


def attn_square(side: float, lines: int = 6) -> VGroup:
    """An attention matrix: a square with a faint grid."""
    sq = Square(side).set_fill(VISION_COLOR, 0.75).set_stroke(WHITE, 2)
    grid = VGroup()
    for k in range(1, lines):
        t = side * (k / lines - 0.5)
        grid.add(Line([-side / 2, t, 0], [side / 2, t, 0]), Line([t, -side / 2, 0], [t, side / 2, 0]))
    grid.set_stroke(WHITE, 0.8, opacity=0.3)
    return VGroup(sq, grid)


def stage_box(name: str, width: float) -> VGroup:
    box = RoundedRectangle(width=width, height=0.9, corner_radius=0.14).set_fill(GREY_E, 0.85).set_stroke(GREY_B, 2)
    return VGroup(box, Text(name, font_size=26).move_to(box))


def question_chip(text: str = "What color is the cat?") -> VGroup:
    """The text input: a short question in an orange-rimmed box."""
    t = Text(text, font_size=26, fill_color=WHITE)
    box = RoundedRectangle(width=t.get_width() + 0.45, height=t.get_height() + 0.4, corner_radius=0.12)
    box.set_fill(TEXT_COLOR, 0.18).set_stroke(TEXT_COLOR, 2)
    return VGroup(box, t.move_to(box))


def source_tag(text: str) -> Text:
    """Small corner note naming the model a number comes from."""
    return Text(text, font_size=24, fill_color=GREY_A).to_corner(DL, buff=0.5)


def cut_mark() -> VGroup:
    """A yellow 'cut here' marker: a downward triangle on a short dashed line."""
    tri = Triangle().rotate(PI).set_width(0.28).set_fill(CUT_COLOR, 1).set_stroke(width=0)
    dash = DashedLine(UP * 0.3, DOWN * 0.3, dash_length=0.07).set_stroke(CUT_COLOR, 3)
    return VGroup(tri, dash.next_to(tri, DOWN, buff=0.05))


class TokenCost(Scene):
    """Animation only. Token blocks at their true counts: 576 image tokens next to ~10 question tokens;
    AnyRes tiles make it 5 blocks (2,880); the attention matrix grows ~25× (5 × 5 copies of the small one);
    three places to cut: encoder, bridge, LLM."""

    def construct(self):
        title = scene_title("Too many image tokens")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        # --- 1-5 s: two inputs: the cat becomes a 24 × 24 block; the question becomes a strip of ~10
        img_row, txt_row = 1.0, -0.95
        cat = cat_image(1.5).move_to([-2.4, img_row, 0])
        question = question_chip().move_to([-2.4, txt_row, 0])
        block = token_block(24, VISION_COLOR, seed=1).move_to([2.1, img_row, 0])
        strip = token_strip(N_TXT, TEXT_COLOR).move_to([2.1, txt_row, 0]).align_to(block, LEFT)
        arrow = Arrow(cat.get_right(), block.get_left(), buff=0.2, thickness=3, tip_width_ratio=3.5,
                      fill_color=GREY_B)
        q_arrow = Arrow(question.get_right(), strip.get_left(), buff=0.2, thickness=3, tip_width_ratio=3.5,
                        fill_color=GREY_B)
        n_img_lab = Text("576", font_size=30, fill_color=VISION_COLOR).next_to(block, RIGHT, buff=0.35)
        n_txt_lab = Text("~10", font_size=30, fill_color=TEXT_COLOR).next_to(strip, RIGHT, buff=0.35)
        n_txt_lab.align_to(n_img_lab, LEFT)
        tag = source_tag("LLaVA-1.5 (2023)")
        self.play(FadeIn(cat), FadeIn(question), FadeIn(tag), run_time=0.5)
        self.play(GrowArrow(arrow), FadeIn(block, lag_ratio=0.002), run_time=1.3)
        self.play(FadeIn(n_img_lab), run_time=0.4)
        self.play(GrowArrow(q_arrow), FadeIn(strip, shift=0.1 * LEFT), FadeIn(n_txt_lab), run_time=0.6)
        self.wait(1.2)

        # --- 5-9.5 s: AnyRes: 4 tiles + the whole picture -> five blocks -> 2,880
        xs = [-4.9, -2.65, -0.4, 1.85, 4.1]
        img_y, blk_y = 1.75, -0.05
        tiles = cat_tiles(1.5, 0.0).move_to(cat)
        self.add(tiles)
        self.remove(cat)
        whole = cat_image(1.0).move_to([xs[0], img_y, 0])
        blocks = VGroup(block.copy().move_to([xs[0], blk_y, 0]),
                        *(token_block(24, VISION_COLOR, seed=2 + k).move_to([x, blk_y, 0]) for k, x in enumerate(xs[1:])))
        strip_t = strip.copy().next_to(blocks[-1], RIGHT, buff=0.35).align_to(blocks[-1], DOWN)
        n_all = Text("2,880", font_size=34, fill_color=VISION_COLOR, weight=BOLD).move_to([-0.4, -1.45, 0])
        n_txt_t = n_txt_lab.copy().next_to(strip_t, DOWN, buff=0.2)
        self.play(FadeOut(arrow), FadeOut(n_img_lab), FadeOut(question), FadeOut(q_arrow),
                  *(t.animate.set_width(1.0).move_to([x, img_y, 0]) for t, x in zip(tiles, xs[1:])),
                  FadeIn(whole, shift=0.2 * DOWN),
                  block.animate.move_to([xs[0], blk_y, 0]),
                  strip.animate.move_to(strip_t), Transform(n_txt_lab, n_txt_t),
                  Transform(tag, source_tag("LLaVA-NeXT (2024)")),
                  run_time=1.3)
        self.play(LaggedStart(*(FadeIn(b, shift=0.25 * DOWN, lag_ratio=0.001) for b in blocks[1:]), lag_ratio=0.25),
                  run_time=1.6)
        self.play(FadeIn(n_all, scale=1.2), run_time=0.5)
        self.wait(1.1)

        # --- 9.5-14 s: attention compares every token with every token: 5× the tokens -> ~25× the cost
        self.play(*(FadeOut(m) for m in (tiles, whole, block, blocks[1:], strip, n_txt_lab, n_all, tag)), run_time=0.6)
        s = 0.62
        small = attn_square(s, 3).move_to([-3.1, 0.5, 0])
        small_lab = Text("586", font_size=28, fill_color=GREY_A).next_to(small, DOWN, buff=0.25)
        big_c = np.array([1.9, 0.35, 0])
        big = attn_square(5 * s, 15).move_to(big_c)
        big_lab = Text("2,890", font_size=28, fill_color=GREY_A).next_to(big, DOWN, buff=0.25)
        nn = Text("n × n", font_size=28, fill_color=GREY_B).next_to(small, UP, buff=0.25)
        self.play(FadeIn(small, scale=0.8), FadeIn(small_lab), FadeIn(nn), run_time=0.7)
        copies = VGroup(*(small.copy() for _ in range(25)))
        targets = [big_c + s * np.array([c - 2, 2 - r, 0]) for r in range(5) for c in range(5)]
        self.play(LaggedStart(*(c.animate.move_to(p) for c, p in zip(copies, targets)), lag_ratio=0.06),
                  run_time=2.0)
        times = Text("≈ 25×", font_size=40, weight=BOLD, fill_color=CUT_COLOR).next_to(big, RIGHT, buff=0.4)
        self.play(FadeIn(big), FadeOut(copies), FadeIn(big_lab), FadeIn(times, shift=0.1 * LEFT), run_time=0.7)
        self.wait(0.6)

        # --- 14-17.5 s: three places to cut: encoder, bridge, LLM
        self.play(*(FadeOut(m) for m in (small, small_lab, nn, big, big_lab, times)), run_time=0.5)
        pipe_y = -0.2
        cat2 = cat_image(1.0).move_to([-5.9, pipe_y, 0])
        stages = VGroup(stage_box("encoder", 2.4), stage_box("bridge", 1.9), stage_box("LLM", 2.6))
        for st, x in zip(stages, (-3.3, 0.0, 3.6)):
            st.move_to([x, pipe_y, 0])
        links = VGroup(*(Arrow(a.get_right(), b.get_left(), buff=0.15, thickness=3, tip_width_ratio=3.5,
                               fill_color=GREY_B) for a, b in zip([cat2, *stages[:-1]], stages)))
        q2 = question_chip().scale(0.85).next_to(stages[2], DOWN, buff=0.65)
        q2_link = Arrow(q2.get_top(), stages[2].get_bottom(), buff=0.1, thickness=3, tip_width_ratio=3.5,
                        fill_color=GREY_B)
        self.play(FadeIn(cat2), LaggedStart(*(AnimationGroup(GrowArrow(l), FadeIn(st))
                                              for l, st in zip(links, stages)), lag_ratio=0.3),
                  FadeIn(q2, shift=0.15 * UP), GrowArrow(q2_link), run_time=1.3)
        marks = VGroup(*(cut_mark().next_to(st, UP, buff=0.15) for st in stages))
        # a separate yellow outline on top (animating the box itself would redraw it over its label)
        rims = VGroup(*(st[0].copy().set_fill(opacity=0).set_stroke(CUT_COLOR, 3) for st in stages))
        self.play(LaggedStart(*(AnimationGroup(FadeIn(m, shift=0.2 * DOWN), ShowCreation(r))
                                for m, r in zip(marks, rims)), lag_ratio=0.35), run_time=1.3)
        self.wait(1.5)


# ---------------------------------------------------------------------------
# 3 · BLIP-2: a fixed number of learned queries reads the patches
# ---------------------------------------------------------------------------
PATCH = 3                         # toy patch side in pixels: the 12×12 cat -> 4×4 = 16 patch tokens
N_QUERIES = 4                     # 32 in BLIP-2


def pixel_picture(colors, size: float, patch: int = PATCH) -> VGroup:
    """A pixel picture with its patch grid drawn on top."""
    n = len(colors)
    px = size / n
    img = VGroup(*(Square(px).set_fill(colors[i][j], 1).set_stroke(GREY_D, 0.4)
                   for i in range(n) for j in range(n))).arrange_in_grid(n, n, buff=0)
    lines = VGroup()
    for k in range(0, n + 1, patch):
        t = -size / 2 + k * px
        lines.add(Line([-size / 2, t, 0], [size / 2, t, 0]), Line([t, -size / 2, 0], [t, size / 2, 0]))
    lines.set_stroke(WHITE, 1.5, opacity=0.9)
    return VGroup(img, lines.move_to(img))


def big_picture_colors() -> list[list[str]]:
    """24×24: sun, sky / cat, tree (the cat is the lower-left quarter, as in the vision-bridge video)."""
    sun, sky, cat, tree = art_colors(SUN_PIXELS), art_colors(SKY_PIXELS), vlm_cat_colors(), art_colors(TREE_PIXELS)
    return [sun[i] + sky[i] for i in range(12)] + [cat[i] + tree[i] for i in range(12)]


def patch_row(n: int, width: float, y: float, x_center: float, seed=0) -> VGroup:
    rng = np.random.default_rng(seed)
    gap_ratio = 0.3
    size = width / (n + (n - 1) * gap_ratio)
    row = VGroup(*(token(VISION_COLOR, size, rng.uniform(0.55, 0.95)) for _ in range(n)))
    return row.arrange(RIGHT, buff=size * gap_ratio).move_to([x_center, y, 0])


class FixedQueries(Scene):
    """Animation only. Drawn: 16 patch tokens and 4 queries; labelled with BLIP-2's real counts (256 patches
    from ViT-g/14 at 224 px, 32 learned queries). The queries cross-attend to all patches and only they go on
    to the LLM. A picture with 4× the pixels: 64 patches drawn, no count label; still 32 queries."""

    def construct(self):
        title = scene_title("BLIP-2 (2023)")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        # --- 1-4 s: the cat, its 16 patches, the patch-token row
        img_c = np.array([-5.25, 1.25, 0])
        row_y, row_x, row_w = 1.25, 0.85, 9.0
        cat = pixel_picture(vlm_cat_colors(), 1.35).move_to(img_c)
        patches = patch_row(16, row_w * 0.85, row_y, row_x, seed=4)
        n_patch = Text("256", font_size=30, fill_color=VISION_COLOR).next_to(patches, UP, buff=0.3)
        self.play(FadeIn(cat), run_time=0.6)
        self.play(LaggedStart(*(FadeIn(t, shift=0.15 * RIGHT) for t in patches), lag_ratio=0.06),
                  FadeIn(n_patch), run_time=1.4)

        # --- 4-6 s: a few learned queries below
        q_y = -0.95
        queries = VGroup(*(token(QUERY_COLOR, 0.5, 0.95) for _ in range(N_QUERIES))).arrange(RIGHT, buff=0.75)
        queries.move_to([row_x, q_y, 0])
        n_q = Text("32", font_size=30, fill_color=QUERY_COLOR).next_to(queries, RIGHT, buff=0.45)
        qf = Text("learned queries", font_size=22, fill_color=GREY_A).next_to(queries, LEFT, buff=0.55)
        self.play(LaggedStart(*(FadeIn(q, scale=0.6) for q in queries), lag_ratio=0.15),
                  FadeIn(qf), FadeIn(n_q), run_time=1.0)
        self.wait(0.5)

        # --- 6-9.5 s: every query reads every patch; the queries take on the image
        def read_lines(row):
            return VGroup(*(VGroup(*(Line(q.get_top(), t.get_bottom(), buff=0.04).set_stroke(GREY_B, 1, opacity=0.45)
                                     for t in row)) for q in queries))

        lines = read_lines(patches)
        filled = interpolate_color(QUERY_COLOR, VISION_COLOR, 0.6)
        self.play(LaggedStart(*(ShowCreation(g, lag_ratio=0.02) for g in lines), lag_ratio=0.3), run_time=1.8)
        self.play(*(q.animate.set_fill(filled, 0.95) for q in queries), run_time=0.6)

        llm = RoundedRectangle(width=3.2, height=0.6, corner_radius=0.12).set_fill(GREY_E, 0.85).set_stroke(GREY_B, 2)
        llm.move_to([row_x, -2.65, 0])
        llm_lab = Text("LLM", font_size=24).move_to(llm)
        down = Arrow(queries.get_bottom(), llm.get_top(), buff=0.12, thickness=3, tip_width_ratio=3.5, fill_color=GREY_B)
        self.play(GrowArrow(down), FadeIn(llm), FadeIn(llm_lab), run_time=0.8)
        self.wait(0.8)

        # --- 9.5-13 s: 4× the pixels -> 64 patch tokens; still 4 queries
        big = pixel_picture(big_picture_colors(), 2.0).move_to(img_c + 0.3 * DOWN)
        patches64 = patch_row(64, row_w, row_y, row_x, seed=5)
        lines64 = read_lines(patches64)
        self.play(FadeOut(lines), *(q.animate.set_fill(QUERY_COLOR, 0.95) for q in queries), run_time=0.5)
        # the cat slides into the lower-left quarter of the bigger picture, the rest fades in around it
        quarter = big.get_center() + 0.5 * np.array([-1.0, -1.0, 0])
        self.play(cat.animate.set_width(1.0).move_to(quarter), run_time=0.6)
        self.add(big, cat)
        self.play(FadeIn(big), ReplacementTransform(patches, patches64), FadeOut(n_patch),
                  run_time=1.0)
        self.remove(cat)
        self.play(LaggedStart(*(ShowCreation(g, lag_ratio=0.005) for g in lines64), lag_ratio=0.25), run_time=1.4)
        self.play(*(q.animate.set_fill(filled, 0.95) for q in queries), run_time=0.5)
        self.play(Indicate(n_q, color=HIGHLIGHT, scale_factor=1.4), run_time=0.9)
        self.wait(1.6)


# ---------------------------------------------------------------------------
# 4 · Qwen2-VL / InternVL: 2×2 neighbours -> concat -> MLP -> one token; pixel shuffle is the same move
# ---------------------------------------------------------------------------
D_TOK = 4                        # toy token width (cells per column vector)
VCELL = 0.22                     # one cell of a column vector


def quad_shade(k: int):
    """Shade of the k-th token inside a 2×2 group (TL, TR, BL, BR): its channel block after the merge."""
    return interpolate_color(VISION_COLOR, WHITE, 0.2 * k)


def col_vec(color, n=D_TOK, cell=VCELL, seed=0) -> VGroup:
    rng = np.random.default_rng(seed)
    return VGroup(*(Square(cell).set_fill(color, rng.uniform(0.6, 1.0)).set_stroke(BLACK, 1.2)
                    for _ in range(n))).arrange(DOWN, buff=0)


def depth_stack(size: float, offset=0.07) -> VGroup:
    """Four channel blocks of one merged position, drawn as a stack seen from the front-left."""
    layers = VGroup(*(Square(size).set_fill(quad_shade(k), 0.95).set_stroke(BLACK, 1.2) for k in range(4)))
    for k, sq in enumerate(layers):
        sq.shift((3 - k) * offset * (UP + RIGHT))
    return layers   # back (k = 0 drawn first) ... front


class MergeNeighbors(Scene):
    """Animation only. 4×4 patches in 2×2 groups; one group's 4 tokens are concatenated into a 4×-long vector
    and an MLP brings it back to one token; all four groups -> 16 to 4. Pixel shuffle (InternVL) moves each
    2×2 group into the channel axis: the same stacked vector."""

    def construct(self):
        title = scene_title("Qwen2-VL · InternVL (2024)")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        # --- 1-4.5 s: the cat, 4×4 patches, four yellow 2×2 groups
        cat_size = 2.4
        cat = pixel_picture(vlm_cat_colors(), cat_size).move_to([-5.0, 0.3, 0])
        p = cat_size / 4
        corner = cat.get_corner(UL)

        def patch_center(r, c):
            return corner + np.array([(c + 0.5) * p, -(r + 0.5) * p, 0])

        frames = VGroup(*(Square(2 * p).move_to((patch_center(2 * gr, 2 * gc) + patch_center(2 * gr + 1, 2 * gc + 1)) / 2)
                          .set_stroke(CUT_COLOR, 4).set_fill(opacity=0) for gr in range(2) for gc in range(2)))
        self.play(FadeIn(cat), run_time=0.7)
        self.play(LaggedStart(*(ShowCreation(f) for f in frames), lag_ratio=0.25), run_time=1.5)
        self.wait(1.3)

        # --- 4.5-10 s: one group: 4 tokens -> stacked (concat) -> MLP -> 1 token
        quad_rc = [(0, 0), (0, 1), (1, 0), (1, 1)]
        overlays = VGroup(*(Square(p * 0.92).move_to(patch_center(r, c)).set_fill(quad_shade(k), 0.8).set_stroke(width=0)
                            for k, (r, c) in enumerate(quad_rc)))
        cols = VGroup(*(col_vec(quad_shade(k), seed=10 + k) for k in range(4))).arrange(RIGHT, buff=0.18)
        cols.move_to([-2.0, 0.3, 0])
        self.play(FadeIn(overlays), run_time=0.4)
        self.play(*(TransformFromCopy(o, c) for o, c in zip(overlays, cols)), FadeOut(overlays), run_time=1.0)
        self.wait(0.3)

        tall_x = -0.25
        tall = VGroup(*(c.copy() for c in cols)).arrange(DOWN, buff=0).move_to([tall_x, 0.3, 0])
        concat_lab = Text("concat", font_size=24, fill_color=GREY_A).next_to(tall, DOWN, buff=0.2)
        self.play(*(Transform(c, t) for c, t in zip(cols, tall)), FadeIn(concat_lab), run_time=1.0)

        mlp = RoundedRectangle(width=1.3, height=0.9, corner_radius=0.14).set_fill(GREY_E, 0.9).set_stroke(GREY_B, 2)
        mlp.move_to([1.45, 0.3, 0])
        mlp_lab = Text("MLP", font_size=26).move_to(mlp)
        out_col = col_vec(interpolate_color(VISION_COLOR, WHITE, 0.3), seed=20).move_to([3.0, 0.3, 0])
        a1 = Arrow(tall.get_right(), mlp.get_left(), buff=0.15, thickness=3, tip_width_ratio=3.5, fill_color=GREY_B)
        a2 = Arrow(mlp.get_right(), out_col.get_left(), buff=0.15, thickness=3, tip_width_ratio=3.5, fill_color=GREY_B)
        ratio = Text("4 → 1", font_size=30, weight=BOLD, fill_color=CUT_COLOR).next_to(out_col, UP, buff=0.3)
        self.play(GrowArrow(a1), FadeIn(mlp), FadeIn(mlp_lab), run_time=0.6)
        self.play(GrowArrow(a2), FadeIn(out_col, shift=0.2 * RIGHT), FadeIn(ratio), run_time=0.7)
        self.wait(0.8)

        # --- 10-14 s: every group -> one token: 16 -> 4
        slot = 0.55
        grid_c = np.array([5.15, 0.3, 0])
        slots = [grid_c + slot * 1.08 * np.array([c - 0.5, 0.5 - r, 0]) for r in range(2) for c in range(2)]
        merged_color = interpolate_color(VISION_COLOR, WHITE, 0.3)
        merged = VGroup(*(Square(slot).set_fill(merged_color, 0.6 + 0.1 * k).set_stroke(WHITE, 1.5).move_to(s)
                          for k, s in enumerate(slots)))
        count = Text("16 → 4", font_size=30, weight=BOLD, fill_color=CUT_COLOR).next_to(merged, DOWN, buff=0.35)
        self.play(TransformFromCopy(out_col, merged[0]), run_time=0.7)
        # the other groups pulse in place and their tokens appear in their slots (nothing flies across the MLP)
        self.play(LaggedStart(*(AnimationGroup(f.animate(rate_func=there_and_back).set_stroke(width=10),
                                               FadeIn(m, scale=0.6))
                                for f, m in zip(frames[1:], merged[1:])), lag_ratio=0.35), run_time=1.6)
        self.play(FadeIn(count, shift=0.1 * UP), run_time=0.5)
        self.wait(1.2)

        # --- 14-21 s: pixel shuffle: each 2×2 group goes into the channel axis = the same stacked vector
        keep_tall = VGroup(*cols)
        self.play(*(FadeOut(m) for m in (cat, frames, mlp, mlp_lab, a1, a2, out_col, ratio, merged, count, concat_lab)),
                  keep_tall.animate.scale(0.75).move_to([5.0, 0.15, 0]), run_time=0.9)
        concat_lab2 = Text("concat", font_size=22, fill_color=GREY_A).next_to(keep_tall, DOWN, buff=0.2)

        cell = 0.5
        grid = VGroup()
        for r in range(4):
            for c in range(4):
                k = 2 * (r % 2) + (c % 2)
                grid.add(Square(cell).set_fill(quad_shade(k), 0.95).set_stroke(BLACK, 1.5))
        grid.arrange_in_grid(4, 4, buff=0.04).move_to([-4.1, 0.15, 0])
        grid_lab = Text("4 × 4 × C", font_size=24, fill_color=GREY_A).next_to(grid, DOWN, buff=0.3)
        stacks = VGroup(*(depth_stack(cell) for _ in range(4))).arrange_in_grid(2, 2, buff=0.35).move_to([0.6, 0.15, 0])
        stacks_lab = Text("2 × 2 × 4C", font_size=24, fill_color=GREY_A).next_to(stacks, DOWN, buff=0.3)
        stacks_lab.align_to(grid_lab, UP)
        arrow = Arrow(grid.get_right(), stacks.get_left(), buff=0.35, thickness=3, tip_width_ratio=3.5, fill_color=GREY_B)
        ps_lab = Text("pixel shuffle", font_size=26, weight=BOLD).next_to(arrow, UP, buff=0.2)
        self.play(FadeIn(grid), FadeIn(grid_lab), FadeIn(concat_lab2), run_time=0.7)
        self.play(GrowArrow(arrow), FadeIn(ps_lab), run_time=0.6)

        # each group's 4 cells slide onto one spot, one behind the other
        moves = []
        for g in range(4):
            gr, gc = divmod(g, 2)
            for k in range(4):
                dr, dc = divmod(k, 2)
                src = grid[(2 * gr + dr) * 4 + (2 * gc + dc)]
                moves.append(TransformFromCopy(src, stacks[g][k]))
        self.play(LaggedStart(*moves, lag_ratio=0.04), run_time=1.6)
        self.play(FadeIn(stacks_lab), run_time=0.4)

        eq = Text("=", font_size=60, weight=BOLD).move_to([(stacks.get_right()[0] + keep_tall.get_left()[0]) / 2, 0.15, 0])
        hl_a = SurroundingRectangle(stacks[0], buff=0.08).set_stroke(CUT_COLOR, 3)
        hl_b = SurroundingRectangle(keep_tall, buff=0.08).set_stroke(CUT_COLOR, 3)
        self.play(FadeIn(eq, scale=1.3), ShowCreation(hl_a), ShowCreation(hl_b), run_time=0.8)
        self.wait(2.0)


# ---------------------------------------------------------------------------
# 5 · ToMe: in every encoder layer, merge the r most similar (A, B) pairs (bipartite soft matching)
# ---------------------------------------------------------------------------
TOME_R = 4                       # pairs merged per layer: 16 -> 12 -> 8 -> 4
TOME_LAYERS = 3
GROUP_COLORS = [RED_B, GREEN_B, PURPLE_B, GOLD_B, TEAL_B, MAROON_B, BLUE_B, ORANGE]


def cat_patch_pixels() -> list[np.ndarray]:
    """The 16 patches of the 12×12 cat (patch 3), each a 3×3×3 RGB array, row-major."""
    c = vlm_cat_colors()
    return [np.array([[color_to_rgb(c[PATCH * r + i][PATCH * q + j]) for j in range(PATCH)] for i in range(PATCH)])
            for r in range(4) for q in range(4)]


def tome_steps(pixels):
    """Run ToMe on the patch pixels (feature = the patch's pixels, similarity = -distance).
    Returns, per layer: the token list before the step (ids, size, pixels) and the chosen merges (a_idx, b_idx)."""
    toks = [dict(ids=[k], size=1, px=p.copy()) for k, p in enumerate(pixels)]
    steps = []
    for _ in range(TOME_LAYERS):
        a_idx, b_idx = list(range(0, len(toks), 2)), list(range(1, len(toks), 2))
        best = []
        for ai in a_idx:
            d = [np.linalg.norm(toks[ai]["px"] - toks[bi]["px"]) for bi in b_idx]
            j = int(np.argmin(d))
            best.append((d[j], ai, b_idx[j]))
        chosen = sorted(best)[:TOME_R]
        steps.append(dict(toks=[dict(t, ids=list(t["ids"]), px=t["px"].copy()) for t in toks],
                          best=[(ai, bi) for _, ai, bi in best], chosen=[(ai, bi) for _, ai, bi in chosen]))
        for _, ai, bi in chosen:               # size-weighted average, as in ToMe
            a, b = toks[ai], toks[bi]
            b["px"] = (a["px"] * a["size"] + b["px"] * b["size"]) / (a["size"] + b["size"])
            b["size"] += a["size"]
            b["ids"] += a["ids"]
        gone = {ai for _, ai, _ in chosen}
        toks = [t for k, t in enumerate(toks) if k not in gone]
    steps.append(dict(toks=toks))
    return steps


def thumb(px: np.ndarray, size: float, count: int = 1) -> VGroup:
    """A token drawn as its 3×3 patch pixels (white rim), with how many patches it holds if more than one."""
    n = px.shape[0]
    cells = VGroup(*(Square(size / n).set_fill(rgb_to_color(px[i, j]), 1).set_stroke(width=0)
                     for i in range(n) for j in range(n))).arrange_in_grid(n, n, buff=0)
    rim = Square(size).move_to(cells).set_stroke(WHITE, 1.5).set_fill(opacity=0)
    g = VGroup(cells, rim)
    if count > 1:
        badge = Text(str(count), font_size=20, weight=BOLD, fill_color=BLACK)
        badge.move_to(cells.get_corner(DR) + np.array([-0.13, 0.13, 0]))
        g.add(badge)
    return g


class TokenMerging(Scene):
    """Animation only. 16 patch tokens; per encoder layer they alternate into A and B, each A points at its most
    similar B, the r = 4 closest pairs average into one (size counted). 16 -> 12 -> 8 -> 4: the background
    collapses first, the face keeps its detail. No training needed."""

    def construct(self):
        title = scene_title("ToMe (2022)")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        pixels = cat_patch_pixels()
        steps = tome_steps(pixels)

        # --- left: the cat and three encoder layers (bottom = first)
        cat_size = 1.6
        cat = pixel_picture(vlm_cat_colors(), cat_size).move_to([-5.75, 1.55, 0])
        bars = VGroup(*(RoundedRectangle(width=1.5, height=0.24, corner_radius=0.08)
                        .set_fill(GREY_E, 0.9).set_stroke(GREY_B, 1.5) for _ in range(TOME_LAYERS)))
        bars.arrange(UP, buff=0.16).move_to([-5.75, -1.05, 0])
        enc_lab = Text("encoder", font_size=22, fill_color=GREY_A).next_to(bars, DOWN, buff=0.2)

        # --- the token row
        size, gap = 0.56, 0.1
        row_y, a_y, b_y, row_cx = 0.25, 1.2, -0.7, 1.05

        def row_positions(n):
            w = n * size + (n - 1) * gap
            return [np.array([row_cx - w / 2 + size / 2 + k * (size + gap), row_y, 0]) for k in range(n)]

        pos = row_positions(16)
        mobs = [thumb(p, size).move_to(x) for p, x in zip(pixels, pos)]
        counter = Text("16", font_size=40, weight=BOLD).move_to([row_cx, -2.3, 0])

        p = cat_size / 4
        corner = cat.get_corner(UL)
        on_cat = [thumb(px, p * 0.98).move_to(corner + np.array([(k % 4 + 0.5) * p, -(k // 4 + 0.5) * p, 0]))
                  for k, px in enumerate(pixels)]
        self.play(FadeIn(cat), FadeIn(bars), FadeIn(enc_lab), run_time=0.7)
        self.play(LaggedStart(*(Transform(src, dst) for src, dst in zip(on_cat, mobs)), lag_ratio=0.05),
                  FadeIn(counter), run_time=1.6)
        mobs = on_cat          # the transformed copies are the ones on screen
        self.wait(0.3)

        # --- one ToMe step per layer: the first slowly, then faster
        for layer in range(TOME_LAYERS):
            st, nxt = steps[layer], steps[layer + 1]
            slow = 1.0 if layer == 0 else 0.6
            n = len(st["toks"])
            hl = bars[layer].copy().set_fill(CUT_COLOR, 0.85).set_stroke(CUT_COLOR, 2)
            self.play(FadeIn(hl), run_time=0.3)

            # split into A (up) and B (down), keeping x
            self.play(*(m.animate.shift((a_y - row_y if k % 2 == 0 else b_y - row_y) * UP) for k, m in enumerate(mobs)),
                      run_time=0.7 * slow)
            lines = {}
            for ai, bi in st["best"]:
                lines[ai] = Line(mobs[ai].get_bottom(), mobs[bi].get_top(), buff=0.05).set_stroke(GREY_B, 2, opacity=0.7)
            self.play(LaggedStart(*(ShowCreation(l) for l in lines.values()), lag_ratio=0.1), run_time=1.0 * slow)
            chosen_a = [ai for ai, _ in st["chosen"]]
            self.play(*(lines[ai].animate.set_stroke(CUT_COLOR, 5, opacity=1) for ai in chosen_a),
                      *(l.animate.set_stroke(opacity=0.15) for ai, l in lines.items() if ai not in chosen_a),
                      run_time=0.6 * slow)
            if layer == 0:
                self.wait(0.5)

            # each chosen A slides onto its B; B becomes the size-weighted average
            b_after = {}
            for t_new in nxt["toks"]:
                b_after[tuple(sorted(t_new["ids"]))] = t_new
            anims = []
            for ai, bi in st["chosen"]:
                anims.append(mobs[ai].animate.move_to(mobs[bi]).set_opacity(0))
            merged_bs = sorted({bi for _, bi in st["chosen"]})
            # the B tokens after the merge, in their B place
            kept = [k for k in range(n) if k not in chosen_a]
            new_mobs = {}
            for k, t in zip(kept, nxt["toks"]):
                new_mobs[k] = thumb(t["px"], size, t["size"]).move_to(mobs[k])
            anims += [Transform(mobs[k], new_mobs[k]) for k in merged_bs]
            self.play(*anims, FadeOut(VGroup(*lines.values())), run_time=0.9 * slow)
            for ai in chosen_a:
                self.remove(mobs[ai])

            # back into one row
            new_pos = row_positions(len(kept))
            mobs = [mobs[k] for k in kept]
            new_counter = Text(str(len(kept)), font_size=40, weight=BOLD).move_to(counter)
            self.play(*(m.animate.move_to(x) for m, x in zip(mobs, new_pos)),
                      Transform(counter, new_counter), FadeOut(hl), run_time=0.7 * slow)

        # --- which patches each final token holds: the background is one token, the face keeps its parts
        final = VGroup(*mobs)
        big_cat = 2.6
        self.play(final.animate.scale(1.7).move_to([2.4, row_y, 0]),
                  cat.animate.set_width(big_cat).move_to([-2.6, row_y, 0]),
                  counter.animate.move_to([2.4, row_y - 1.25, 0]),
                  FadeOut(bars), FadeOut(enc_lab), run_time=0.9)
        p = big_cat / 4
        corner = cat.get_corner(UL)
        overlays = VGroup()
        for g, t in enumerate(steps[-1]["toks"]):
            col = GROUP_COLORS[g % len(GROUP_COLORS)]
            for k in t["ids"]:
                overlays.add(Square(p).move_to(corner + np.array([(k % 4 + 0.5) * p, -(k // 4 + 0.5) * p, 0]))
                             .set_fill(col, 0.6).set_stroke(col, 2))
            mobs[g][1].set_stroke(col, 4)
        self.play(FadeIn(overlays), *(ShowCreation(m[1]) for m in mobs), run_time=0.9)
        no_train = Text("no training", font_size=26, fill_color=GREY_A).to_corner(DR, buff=0.5)
        self.play(FadeIn(no_train), run_time=0.5)
        self.wait(2.0)


# ---------------------------------------------------------------------------
# 6 · FastV: after layer 2 the LLM hardly looks at the image -> drop the half that gets the least attention
# ---------------------------------------------------------------------------
N_LAYERS = 6
FASTV_K = 2                       # prune after this layer
N_Q = 3                           # question tokens


def toy_attention_levels() -> dict[str, np.ndarray]:
    """Attention received by each of the 16 image tokens, per phase (toy, max-normalised).
    Layer 1: spread over everything. Layer 2: on the patches that carry the cat. Layer 3+: almost nothing."""
    pixels = cat_patch_pixels()
    bg = pixels[1].reshape(-1, 3).mean(axis=0)
    info = np.array([np.linalg.norm(p.reshape(-1, 3) - bg, axis=1).mean() for p in pixels])
    rng = np.random.default_rng(3)
    l2 = info + 0.05 * rng.random(16)
    l2 = l2 / l2.max()
    l1 = 0.55 + 0.45 * rng.random(16)
    return {"l1": l1, "l2": l2, "late": 0.08 * l2}


class FastVPrune(Scene):
    """Animation only. Arcs = attention each image token receives from later tokens (the question and later image
    tokens; FastV averages over all tokens). Layers 1-2: thick; layer 3 on:
    almost gone (FastV's finding). So after layer 2 the half of the image tokens with the least attention is
    dropped and layers 3-6 run on a shorter sequence (50% of image tokens; ~45% fewer FLOPs in the paper)."""

    def construct(self):
        title = scene_title("FastV (2024)")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        # --- left: the LLM as 6 layers (bottom = layer 1); bar width = sequence length
        full_w = 2.3
        bars = VGroup(*(RoundedRectangle(width=full_w, height=0.34, corner_radius=0.1)
                        .set_fill(GREY_E, 0.9).set_stroke(GREY_B, 1.5) for _ in range(N_LAYERS)))
        bars.arrange(UP, buff=0.22).move_to([-5.2, 0.15, 0])
        nums = VGroup(*(Text(str(k + 1), font_size=18, fill_color=GREY_B).next_to(b, LEFT, buff=0.15)
                        for k, b in enumerate(bars)))
        llm_lab = Text("LLM", font_size=24, fill_color=GREY_A).next_to(bars, DOWN, buff=0.25)

        # --- the sequence: 16 image tokens (patch pixels) + 3 question tokens
        size, gap = 0.42, 0.07
        row_y = -1.9
        pixels = cat_patch_pixels()
        img = VGroup(*(thumb(px, size) for px in pixels)).arrange(RIGHT, buff=gap)
        qs = VGroup(*(token(TEXT_COLOR, size, 0.95) for _ in range(N_Q))).arrange(RIGHT, buff=gap)
        seq = VGroup(img, qs).arrange(RIGHT, buff=0.35).move_to([1.35, row_y, 0])
        self.play(FadeIn(bars), FadeIn(nums), FadeIn(llm_lab), run_time=0.6)
        self.play(LaggedStart(*(FadeIn(t, shift=0.1 * UP) for t in [*img, *qs]), lag_ratio=0.03), run_time=1.0)

        att = toy_attention_levels()

        def sources(i: int) -> list:
            """Tokens drawn as attending to image token i: all question tokens and a few later image tokens
            (causal: only later tokens can look back at it). FastV ranks by attention received from all tokens."""
            later = [img[j] for j in (i + 3, i + 7) if j < len(img)]
            return [*later, *qs]

        def arcs(levels) -> VGroup:
            # one group of incoming arcs per image token; right -> left with a positive angle bends up
            return VGroup(*(VGroup(*(ArcBetweenPoints(s.get_top() + 0.03 * UP, t.get_top() + 0.03 * UP, angle=1.6)
                                     .set_stroke(CUT_COLOR, 0.35 + 2.2 * a, opacity=0.08 + 0.6 * a)
                                     for s in sources(i)))
                            for i, (t, a) in enumerate(zip(img, levels))))

        def layer_hl(k):
            return bars[k].copy().set_fill(CUT_COLOR, 0.85).set_stroke(CUT_COLOR, 2)

        # --- layer 1: attention everywhere; layer 2: on the cat; layers 3-6: almost none
        hl = layer_hl(0)
        a = arcs(att["l1"])
        self.play(FadeIn(hl), LaggedStart(*(ShowCreation(x) for x in a), lag_ratio=0.04), run_time=1.4)
        self.wait(0.6)
        a2 = arcs(att["l2"])
        self.play(Transform(hl, layer_hl(1)), Transform(a, a2), run_time=1.0)
        self.wait(0.8)
        a_late = arcs(att["late"])
        self.play(Transform(hl, layer_hl(2)), Transform(a, a_late), run_time=0.9)
        for k in range(3, N_LAYERS):
            self.play(Transform(hl, layer_hl(k)), run_time=0.3)
        self.wait(0.6)

        # --- back to layer 2: rank the image tokens by the attention they got there; drop the lower half
        self.play(Transform(hl, layer_hl(1)), Transform(a, arcs(att["l2"])), run_time=0.8)
        order = np.argsort(att["l2"])
        drop = sorted(order[: len(img) // 2])
        keep = sorted(order[len(img) // 2:])
        dims = VGroup(*(Square(size).move_to(img[k]).set_fill(BLACK, 0.7).set_stroke(DROP_COLOR, 2) for k in drop))
        self.play(FadeIn(dims), *(a[k].animate.set_stroke(opacity=0.05) for k in drop), run_time=0.7)
        self.play(*(VGroup(img[k], dims[j], a[k]).animate.shift(0.7 * DOWN).set_opacity(0) for j, k in enumerate(drop)),
                  run_time=0.9)
        for j, k in enumerate(drop):
            self.remove(img[k], dims[j], a[k])

        # the shorter sequence: what layers 3-6 now work on
        kept = VGroup(*(img[k] for k in keep))
        new_seq = VGroup(kept.copy().arrange(RIGHT, buff=gap), qs.copy()).arrange(RIGHT, buff=0.35)
        new_seq.move_to([1.35, row_y, 0])
        self.play(FadeOut(VGroup(*(a[k] for k in keep))), run_time=0.35)
        self.play(*(m.animate.move_to(t) for m, t in zip([*kept, *qs], [*new_seq[0], *new_seq[1]])), run_time=0.7)

        short_w = full_w * (len(keep) + N_Q) / (len(img) + N_Q)
        cut_y = (bars[FASTV_K - 1].get_top()[1] + bars[FASTV_K].get_bottom()[1]) / 2
        cut = DashedLine([bars.get_left()[0] - 0.45, cut_y, 0], [bars.get_right()[0] + 0.25, cut_y, 0], dash_length=0.08)
        cut.set_stroke(CUT_COLOR, 3)
        after = Text("after layer 2", font_size=22, fill_color=CUT_COLOR).next_to(cut, RIGHT, buff=0.15)
        self.play(FadeOut(hl),
                  *(b.animate.stretch_to_fit_width(short_w).align_to(bars[0], LEFT) for b in bars[FASTV_K:]),
                  ShowCreation(cut), FadeIn(after), run_time=1.0)
        minus = Text("−50%", font_size=34, weight=BOLD, fill_color=CUT_COLOR).next_to(new_seq[0], UP, buff=0.35)
        self.play(FadeIn(minus, shift=0.1 * UP), run_time=0.5)
        self.wait(2.2)


# ---------------------------------------------------------------------------
# 7 · VisionZip: keep the tokens the CLS token attends to most; merge the rest into a contextual token
# ---------------------------------------------------------------------------
N_DOMINANT = 3


def cls_attention() -> np.ndarray:
    """Toy CLS -> patch attention: softmax over how far each patch is from the background, sharply peaked."""
    pixels = cat_patch_pixels()
    bg = pixels[1].reshape(-1, 3).mean(axis=0)
    info = np.array([np.linalg.norm(p.reshape(-1, 3) - bg, axis=1).mean() for p in pixels])
    rng = np.random.default_rng(5)
    z = 14 * info + 0.3 * rng.random(16)
    w = np.exp(z - z.max())
    return w / w.sum()


class VisionZip(Scene):
    """Animation only. The encoder's CLS token attends to a few patches; those (dominant) are kept, the rest
    are merged by similarity into a contextual token (one here; several in the paper). 16 -> 4 into the LLM."""

    def construct(self):
        title = scene_title("VisionZip (2025)")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        # --- 1-2.5 s: encoder output: CLS + 16 patch tokens
        size, gap = 0.5, 0.08
        row_y = 0.45
        pixels = cat_patch_pixels()
        chip = cls_chip(0.5)
        toks = VGroup(*(thumb(px, size) for px in pixels)).arrange(RIGHT, buff=gap)
        VGroup(chip, toks).arrange(RIGHT, buff=0.4).move_to([0, row_y, 0])
        self.play(FadeIn(chip, shift=0.1 * UP),
                  LaggedStart(*(FadeIn(t, shift=0.1 * UP) for t in toks), lag_ratio=0.04), run_time=1.3)

        # --- 2.5-5 s: where the CLS token looks
        att = cls_attention()
        a = att / att.max()
        src = chip.get_top() + np.array([0.45, 0.03, 0])
        arcs = VGroup(*(ArcBetweenPoints(src, t.get_top() + 0.03 * UP, angle=-1.3)
                        .set_stroke(CUT_COLOR, 0.6 + 5 * x, opacity=0.12 + 0.88 * x) for t, x in zip(toks, a)))
        self.play(LaggedStart(*(ShowCreation(x) for x in arcs), lag_ratio=0.04), run_time=1.4)
        self.wait(0.6)

        # --- 5-7 s: the most-attended few are the dominant tokens
        dom = sorted(np.argsort(att)[-N_DOMINANT:])
        rest = [k for k in range(16) if k not in dom]
        frames = VGroup(*(SurroundingRectangle(toks[k], buff=0.05).set_stroke(CUT_COLOR, 4) for k in dom))
        self.play(ShowCreation(frames), *(arcs[k].animate.set_stroke(opacity=0.08) for k in rest), run_time=0.8)
        self.wait(0.6)

        # --- 7-11 s: dominant tokens go to the LLM input; the rest merge into one contextual token
        out_y = -1.85
        out_size = 0.62
        slots = VGroup(*(Square(out_size) for _ in range(N_DOMINANT + 1))).arrange(RIGHT, buff=0.14)
        slots[-1].shift(0.35 * RIGHT)
        slots.move_to([-0.9, out_y, 0])
        self.play(FadeOut(arcs),
                  *(VGroup(toks[k], frames[j]).animate.scale(out_size / size).move_to(slots[j])
                    for j, k in enumerate(dom)), run_time=0.9)
        self.play(FadeOut(frames), run_time=0.3)
        dom_lab = Text("dominant", font_size=24, fill_color=CUT_COLOR).next_to(VGroup(*slots[:N_DOMINANT]), DOWN, buff=0.25)
        self.play(FadeIn(dom_lab), run_time=0.4)

        merged_px = sum(pixels[k] for k in rest) / len(rest)
        merged = thumb(merged_px, out_size, len(rest)).move_to(slots[-1])
        self.play(*(toks[k].animate.scale(out_size / size).move_to(slots[-1]).set_opacity(0.5) for k in rest),
                  run_time=1.0)
        ctx_lab = Text("contextual", font_size=24, fill_color=GREY_A).next_to(slots[-1], DOWN, buff=0.25)
        ctx_lab.align_to(dom_lab, UP)
        self.play(FadeIn(merged), *(FadeOut(toks[k]) for k in rest), FadeIn(ctx_lab), run_time=0.6)

        # --- 11-14 s: the CLS token is done; the 4 tokens move up and go into the LLM: 16 -> 4
        lift = 1.85
        result = VGroup(*(toks[k] for k in dom), merged, dom_lab, ctx_lab)
        self.play(FadeOut(chip), result.animate.shift(lift * UP), run_time=0.7)
        slots.shift(lift * UP)
        out_y += lift
        llm = RoundedRectangle(width=1.8, height=0.8, corner_radius=0.14).set_fill(GREY_E, 0.9).set_stroke(GREY_B, 2)
        llm.move_to([3.9, out_y, 0])
        llm_lab = Text("LLM", font_size=26).move_to(llm)
        arrow = Arrow(slots.get_right(), llm.get_left(), buff=0.25, thickness=3, tip_width_ratio=3.5, fill_color=GREY_B)
        ratio = Text("16 → 4", font_size=34, weight=BOLD, fill_color=CUT_COLOR).next_to(slots, UP, buff=0.45)
        self.play(GrowArrow(arrow), FadeIn(llm), FadeIn(llm_lab), run_time=0.6)
        self.play(FadeIn(ratio, shift=0.1 * UP), run_time=0.5)
        self.wait(2.2)


# ---------------------------------------------------------------------------
# 8 · Recap: the timeline returns, then each method lands on a where × how map
# ---------------------------------------------------------------------------
class ReduceRecap(Scene):
    """Animation only. Columns: where the tokens go away (encoder / bridge / LLM); rows: how (drop / merge).
    VisionZip sits on the line (keeps the dominant ones, merges the rest). The bridge·merge cell is what
    most large VLMs do by default (2×2 / pixel shuffle)."""

    def construct(self):
        axis, nodes = lineage_timeline()
        self.play(ShowCreation(axis), LaggedStart(*(FadeIn(nd, shift=0.2 * UP) for nd in nodes), lag_ratio=0.15),
                  run_time=1.2)
        self.wait(0.8)

        # --- 2-4 s: the map
        qw, qh = 3.8, 2.55
        cols_x, rows_y = [-3.3, 0.6, 4.5], [1.45, -1.2]
        cells = VGroup(*(Rectangle(width=qw, height=qh).move_to([x, y, 0]) for y in rows_y for x in cols_x))
        cells.set_stroke(GREY_D, 2).set_fill(GREY_E, 0.25)
        x_labs = VGroup(*(Text(t, font_size=26, fill_color=GREY_A).set_x(x)
                          for t, x in zip(("encoder", "bridge", "LLM"), cols_x)))
        for lab in x_labs:   # align by the top edge so descenders don't shift them
            lab.shift((rows_y[1] - qh / 2 - 0.2 - lab.get_top()[1]) * UP)
        y_labs = VGroup(*(Text(t, font_size=26, fill_color=GREY_A).move_to([-6.2, y, 0])
                          for t, y in zip(("drop", "merge"), rows_y)))
        self.play(FadeOut(axis), *(FadeOut(VGroup(nd[0], nd[2], nd[4])) for nd in nodes), run_time=0.6)
        self.play(FadeIn(cells), FadeIn(x_labs), FadeIn(y_labs), run_time=1.0)

        # --- 4-8 s: every method lands on its spot (LINEAGE order)
        spots = [(-0.3, -1.05),      # BLIP-2: bridge, merge (a few queries summarise all patches)
                 (1.55, -1.05),      # Qwen2-VL · InternVL: bridge, merge
                 (-3.3, -1.05),      # ToMe: encoder, merge
                 (4.5, 1.6),         # FastV: LLM, drop
                 None]               # VisionZip: encoder, on the drop / merge line (placed below)
        line_y = (rows_y[0] + rows_y[1]) / 2
        moves = []
        for i, (nd, spot) in enumerate(zip(nodes, spots)):
            nm, gl = nd[1], nd[3]
            gl.generate_target()
            nm.generate_target()
            nm.target.scale(0.7)
            if spot is None:     # straddles the line; its name sits to the right, inside the column
                gl.target.scale(0.85).move_to([cols_x[0] - 0.55, line_y, 0])
                nm.target.next_to(gl.target, RIGHT, buff=0.2)
            else:
                x, y = spot
                gl.target.scale(0.85).move_to([x, y + 0.2, 0])
                nm.target.set_x(x)
                nm.target.shift((y - 0.35 - nm.target.get_top()[1]) * UP)   # same name line per row
            moves.append(AnimationGroup(MoveToTarget(gl), MoveToTarget(nm)))
        self.play(LaggedStart(*moves, lag_ratio=0.3), run_time=2.6)
        self.wait(0.6)

        # --- 8-12 s: the default today: merge 2×2 at the bridge
        bridge_merge = cells[4]
        self.play(bridge_merge.animate.set_stroke(CUT_COLOR, 3).set_fill(CUT_COLOR, 0.08),
                  x_labs[1].animate.set_fill(CUT_COLOR), y_labs[1].animate.set_fill(CUT_COLOR), run_time=0.8)
        self.wait(3.0)
