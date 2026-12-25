"""
How do Vision-Language Models (VLMs) generally work?

A toy, LLaVA-style walk-through built with 3b1b's manim (manimgl):

    image ─► patches ─► CLIP vision encoder ─► MLP connector ─┐
                                                             ├─► context X ─► decoder ×32 ─► LM head ─► softmax ─► next word
    prompt ─► token ids ─► embedding lookup ─────────────────┘                                              │
                                    ▲───────────────────────── append & repeat ◄─────────────────────────────┘

Toy parameters (match the reference diagram):
    image 12×12, patch_size 4, vision_hidden_size 5,
    language_hidden_size 6, vocab 32, 32 decoder blocks (as in LLaVA-7B)

Render one scene (low quality preview):
    manimgl videos/vlm/vlm_overview.py ImageToPatches -w -l
Render everything in 1080p:
    manimgl videos/vlm/vlm_overview.py -a -w --hd
"""
from __future__ import annotations

import math
import os

import numpy as np
from manimlib import *


# ---------------------------------------------------------------------------
# Toy parameters
# ---------------------------------------------------------------------------
IMG_SIZE = 12
PATCH_SIZE = 4
N_PATCHES = (IMG_SIZE // PATCH_SIZE) ** 2  # 9
PATCH_DIM = PATCH_SIZE ** 2  # 16 (×3 for RGB in real life)
VISION_DIM = 5
LANG_DIM = 6
VOCAB = 32
PROMPT = ["Describe", "this", "Image"]
PROMPT_IDS = [6443, 495, 3621]  # Llama 2 token ids from the reference diagram
PROMPT_ROWS = [5, 14, 24]  # which rows of the toy 32-row table we highlight
NEXT_WORD_INDEX = 9  # position of "a" in the toy vocabulary
N_CONTEXT = N_PATCHES + len(PROMPT)  # 12 rows of X (LLaVA drops the CLS token)

OUTPUT_LINES = [
    "a cute pixel-art drawing of a pink",
    "cat with big dark eyes, pink cheeks",
    "and a tiny pink nose.",
]

# Optional: drop a photo here and the toy image will be sampled from it
IMAGE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "image.png")

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
CLS_COLOR = BLUE_B
VISION_COLOR = BLUE_D
TEXT_COLOR = ORANGE
GEN_COLOR = GREEN_C
WEIGHT_COLOR = GREY_C
HIGHLIGHT = YELLOW
GRID_STROKE = GREY_B


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
class Grid(VGroup):
    """A rows × cols matrix drawn as little squares (row-major order)."""

    def __init__(
        self,
        n_rows: int,
        n_cols: int,
        cell_size: float = 0.2,
        stroke_color=GRID_STROKE,
        stroke_width: float = 1.0,
        fill_color=BLACK,
        fill_opacity: float = 0.0,
        **kwargs,
    ):
        self.n_rows = n_rows
        self.n_cols = n_cols
        cells = [Square(side_length=cell_size) for _ in range(n_rows * n_cols)]
        super().__init__(*cells, **kwargs)
        self.arrange_in_grid(n_rows, n_cols, buff=0)
        self.set_stroke(stroke_color, stroke_width)
        self.set_fill(fill_color, fill_opacity)

    def cell(self, i: int, j: int):
        return self[i * self.n_cols + j]

    def row(self, i: int) -> VGroup:
        i = i % self.n_rows
        return VGroup(*self[i * self.n_cols:(i + 1) * self.n_cols])

    def rows(self) -> VGroup:
        return VGroup(*(self.row(i) for i in range(self.n_rows)))

    def tint_rows(self, row_colors, rng, low=0.25, high=0.95):
        """Fill each cell with its row's color and a random 'value' opacity."""
        for i in range(self.n_rows):
            for j in range(self.n_cols):
                self.cell(i, j).set_fill(row_colors[i], rng.uniform(low, high))
        return self


def tinted_grid(n_rows, n_cols, row_colors, seed=0, low=0.25, high=0.95, **kwargs) -> Grid:
    grid = Grid(n_rows, n_cols, **kwargs)
    return grid.tint_rows(row_colors, np.random.default_rng(seed), low, high)


def heat_color(value: float):
    return interpolate_color(BLUE_E, YELLOW, clip(value, 0, 1))


def label(text: str, font_size: int = 24, color=GREY_A, **kwargs) -> Text:
    return Text(text, font_size=font_size, fill_color=color, **kwargs)


def shape_label(shape: str, mob: Mobject, direction=UP, buff=0.15, **kwargs) -> Text:
    return label(shape, **kwargs).next_to(mob, direction, buff=buff)


def section_title(text: str) -> Text:
    return Text(text, font_size=40).to_edge(UP, buff=0.35)


def caption(text: str, font_size: int = 26) -> Text:
    return Text(text, font_size=font_size, fill_color=GREY_A).to_edge(DOWN, buff=0.35)


def block(text: str, width: float, height: float, color=WHITE, font_size=28, vertical=False):
    rect = RoundedRectangle(width=width, height=height, corner_radius=0.12)
    rect.set_stroke(color, 2.5)
    rect.set_fill(BLACK, 1)
    words = Text(text, font_size=font_size, fill_color=color, alignment="CENTER")
    if vertical:
        words.rotate(PI / 2)
    words.move_to(rect)
    return VGroup(rect, words)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def make_bars(probs, bar_width=0.12, max_height=2.0, buff=0.03, color=GREY_B) -> VGroup:
    peak = max(probs)
    bars = VGroup(*(
        Rectangle(width=bar_width, height=max(max_height * p / peak, 0.02))
        for p in probs
    ))
    bars.arrange(RIGHT, buff=buff, aligned_edge=DOWN)
    bars.set_stroke(width=0)
    bars.set_fill(color, 1)
    return bars


def toy_logits(rng, peak_index, size=VOCAB, peak=1.5) -> np.ndarray:
    logits = rng.normal(0, 1.0, size)
    logits[peak_index] = logits.max() + peak
    return logits


# 12×12 pixel-art cat. B background, O pink fur, D darker stripe, P pink inner ear,
# E eye, C blush cheek, N nose, M mouth, W white muzzle
CAT_PIXELS = [
    "BBBBBBBBBBBB",
    "BBOBBBBBBOBB",
    "BOPOBBBBOPOB",
    "BOOOODDOOOOB",
    "BOOOOODOOOOB",
    "BOOEOOOOEOOB",
    "BOOEOOOOEOOB",
    "BOCOONNOOCOB",
    "BOOOWMMWOOOB",
    "BBOOWWWWOOBB",
    "BBBOOOOOOBBB",
    "BBBBBBBBBBBB",
]
CAT_COLORS = {
    "B": "#CFE6F2",  # pale blue
    "O": "#F7A8C8",  # pink fur
    "D": "#E57AA8",  # stripe
    "P": "#FFE0EC",  # inner ear
    "E": "#2B2B2B",  # eyes
    "C": "#E0507F",  # cheeks
    "N": "#C93A6B",  # nose
    "M": "#7A4A3A",  # mouth
    "W": "#FFF8EE",  # muzzle
}


def get_image_colors(n: int = IMG_SIZE) -> list[list[str]]:
    """n × n colors: sampled from IMAGE_PATH if present, else the pixel-art cat."""
    if os.path.exists(IMAGE_PATH):
        from PIL import Image
        img = Image.open(IMAGE_PATH).convert("RGB").resize((n, n))
        arr = np.asarray(img) / 255.0
        return [[rgb_to_hex(arr[i, j]) for j in range(n)] for i in range(n)]
    return [[CAT_COLORS[ch] for ch in row] for row in CAT_PIXELS]


def patch_cell_indices(pr: int, pc: int, p: int = PATCH_SIZE):
    return [(pr * p + i, pc * p + j) for i in range(p) for j in range(p)]


def patch_token_colors() -> list[list[str]]:
    """Colors of the 9 flattened patches (each a list of 16 pixel colors)."""
    colors = get_image_colors()
    n_side = IMG_SIZE // PATCH_SIZE
    return [
        [colors[i][j] for i, j in patch_cell_indices(pr, pc)]
        for pr in range(n_side)
        for pc in range(n_side)
    ]


def vision_rows(n=N_PATCHES, with_cls=False):
    """Row colors of the vision tokens; CLIP's output has an extra CLS row on top."""
    return [CLS_COLOR] * with_cls + [VISION_COLOR] * n


def context_row_colors():
    return vision_rows() + [TEXT_COLOR] * len(PROMPT)


def contextualize(grid: Grid, rng, strength=0.45) -> Grid:
    """Return a copy whose row colors bleed into each other, i.e. 'attention mixed them'."""
    result = grid.copy()
    row_colors = [grid.cell(i, 0).get_fill_color() for i in range(grid.n_rows)]
    mean = average_color(*row_colors)
    for i in range(grid.n_rows):
        mixed = interpolate_color(row_colors[i], mean, strength)
        for j in range(grid.n_cols):
            result.cell(i, j).set_fill(mixed, rng.uniform(0.3, 0.95))
    return result


# ---------------------------------------------------------------------------
# Scenes
# ---------------------------------------------------------------------------
class VLMScene(InteractiveScene):
    """Base scene. The `...Short` subclasses at the bottom set short = True:
    fewer details and shorter pauses, for the ~1 minute narrated cut."""

    short = False

    def hold(self, t: float = 1.0, short_t: float | None = None):
        if self.short:
            t = 0.4 * t if short_t is None else short_t
        if t > 0:
            self.wait(t)

    def rt(self, t: float, short_t: float | None = None) -> float:
        """run_time that shrinks in the short cut."""
        if self.short:
            return 0.6 * t if short_t is None else short_t
        return t


class TitleCard(VLMScene):
    def construct(self):
        question = Text("How do Vision-Language Models work?", font_size=56)
        question.to_edge(UP, buff=1.2)

        # Image icon + prompt -> VLM -> text answer
        img = Grid(IMG_SIZE, IMG_SIZE, cell_size=0.12, stroke_width=0)
        for (i, j), cell in zip(((i, j) for i in range(IMG_SIZE) for j in range(IMG_SIZE)), img):
            cell.set_fill(get_image_colors()[i][j], 1)
        prompt = Text('"Describe this image"', font_size=30, fill_color=TEXT_COLOR)
        inputs = VGroup(img, Text("+", font_size=40), prompt).arrange(DOWN, buff=0.25)
        inputs.move_to(4.3 * LEFT + 0.6 * DOWN)

        vlm = block("VLM", 2.2, 1.6, color=BLUE_B, font_size=48)
        vlm.move_to(0.6 * DOWN)

        answer = Text(
            '"a cute pixel-art drawing of a\npink cat with big dark eyes..."',
            font_size=28, fill_color=GEN_COLOR, slant=ITALIC,
        )
        answer.move_to(4.3 * RIGHT + 0.6 * DOWN)

        arrow1 = Arrow(inputs.get_right(), vlm.get_left(), buff=0.25)
        arrow2 = Arrow(vlm.get_right(), answer.get_left(), buff=0.25)

        self.play(Write(question, run_time=self.rt(2, 1.2)))
        self.hold(1, 0.2)
        self.play(LaggedStartMap(FadeIn, img, lag_ratio=0.004, run_time=self.rt(1.5, 0.8)))
        self.play(FadeIn(inputs[1]), Write(prompt), run_time=self.rt(1, 0.6))
        self.play(GrowArrow(arrow1), FadeIn(vlm, scale=0.8), run_time=self.rt(1, 0.6))
        self.play(GrowArrow(arrow2), Write(answer, run_time=self.rt(2, 1.2)))
        self.hold(2, 0.6)

        q_mark = Text("?", font_size=96, fill_color=HIGHLIGHT).move_to(vlm)
        self.play(FadeOut(vlm[1]), FadeIn(q_mark, scale=1.5))
        self.play(FlashAround(vlm, color=HIGHLIGHT))
        self.hold(2, 1)


class ImageToPatches(VLMScene):
    """12×12 image → 3×3 grid of 4×4 patches → (9, 16) matrix."""

    def construct(self):
        n, p = IMG_SIZE, PATCH_SIZE
        colors = get_image_colors()
        title = section_title("Step 1 · Cut the image into patches")

        image = Grid(n, n, cell_size=0.32, stroke_color=BLACK, stroke_width=0.5)
        for i in range(n):
            for j in range(n):
                image.cell(i, j).set_fill(colors[i][j], 1)
        image.move_to(3.4 * LEFT + 0.3 * DOWN)

        self.play(FadeIn(title), LaggedStartMap(FadeIn, image, lag_ratio=0.004, run_time=self.rt(2, 1.2)))

        # Resolution
        w_brace = Brace(image, UP)
        w_label = label("W = 12 pixels", 28).next_to(w_brace, UP, SMALL_BUFF)
        h_brace = Brace(image, LEFT)
        h_label = label("H = 12", 28).next_to(h_brace, LEFT, SMALL_BUFF)
        if not self.short:
            self.play(
                GrowFromCenter(w_brace), FadeIn(w_label, shift=0.2 * UP),
                GrowFromCenter(h_brace), FadeIn(h_label, shift=0.2 * LEFT),
            )
            self.wait(2)

        # Patch outlines
        n_side = n // p
        patch_groups = [
            VGroup(*(image.cell(i, j) for i, j in patch_cell_indices(pr, pc)))
            for pr in range(n_side) for pc in range(n_side)
        ]
        outlines = VGroup(*(
            SurroundingRectangle(group, buff=0).set_stroke(WHITE, 3)
            for group in patch_groups
        ))
        p_brace = Brace(patch_groups[0], UP, buff=0.05)
        p_label = label("patch_size p = 4", 28, HIGHLIGHT).next_to(p_brace, UP, SMALL_BUFF)

        self.play(
            *([] if self.short else [FadeOut(VGroup(w_brace, w_label))]),
            LaggedStartMap(ShowCreation, outlines, lag_ratio=0.1, run_time=self.rt(1.5, 1)),
        )
        self.play(GrowFromCenter(p_brace), FadeIn(p_label), run_time=self.rt(1, 0.6))
        self.hold(1, 0.3)

        # Flatten every patch into one row vector
        rows = VGroup(*(Grid(1, PATCH_DIM, cell_size=0.22) for _ in range(N_PATCHES)))
        rows.arrange(DOWN, buff=0.08).move_to(3.4 * RIGHT + 0.5 * UP)
        for row, group in zip(rows, patch_groups):
            for target, source in zip(row, group):
                target.set_fill(source.get_fill_color(), 1)

        flatten_note = label("flattening", 24, HIGHLIGHT)
        flatten_note.next_to(rows, UP, buff=0.5)

        self.play(
            outlines[0].animate.set_stroke(HIGHLIGHT, 5),
            run_time=self.rt(1, 0.5),
        )
        self.play(TransformFromCopy(patch_groups[0], rows[0], run_time=self.rt(2.5, 1.5), lag_ratio=0.03))
        self.play(FadeIn(flatten_note), run_time=self.rt(1, 0.5))
        self.hold(1, 0.5)
        self.play(
            outlines[0].animate.set_stroke(WHITE, 3),
            LaggedStart(*(
                TransformFromCopy(group, row, lag_ratio=0.01)
                for group, row in zip(patch_groups[1:], rows[1:])
            ), lag_ratio=0.2, run_time=self.rt(4, 2.2)),
        )

        matrix_label = label("(9, 16)", 30).next_to(rows, UP, buff=0.5)
        token_brace = Brace(rows, RIGHT, buff=0.1)
        token_label = label("9 vision\ntokens", 22).next_to(token_brace, RIGHT, SMALL_BUFF)
        self.play(
            FadeTransform(flatten_note, matrix_label),
            GrowFromCenter(token_brace), FadeIn(token_label),
        )
        self.hold(1, 1.5)
        if self.short:
            return

        # Formulas
        n_tokens = Tex(
            R"\#\text{tokens} = \frac{W}{p} \times \frac{H}{p} = 3 \times 3 = 9",
            font_size=36,
        )
        dim = Tex(R"\text{token dim} = p^2 \times 3 \;\;(\text{RGB})", font_size=36)
        formulas = VGroup(n_tokens, dim).arrange(DOWN, buff=0.22)
        formulas.next_to(rows, DOWN, buff=0.4)

        self.play(Write(n_tokens))
        self.wait()
        self.play(Write(dim))
        self.wait(2.5)


class VisionEncoder(VLMScene):
    """(9, 16) + CLS → CLIP ViT → (10, 5) → drop CLS → (9, 5) → MLP connector → (9, 6)."""

    def construct(self):
        title = section_title("Step 2 · Encoding")
        rng = np.random.default_rng(1)

        # Input patch matrix
        patches = Grid(N_PATCHES, PATCH_DIM, cell_size=0.15)
        for i, row_colors in enumerate(patch_token_colors()):
            for j, color in enumerate(row_colors):
                patches.cell(i, j).set_fill(color, 1)
        patches.move_to(5.3 * LEFT + 0.2 * UP)
        patches_label = shape_label("(9, 16)", patches)

        clip = block("CLIP Encoder", 1.1, 4.0, color=WHITE, font_size=32, vertical=True)
        clip.move_to(3.0 * LEFT + 0.2 * UP)
        clip_sub = label("Vision Transformer", 18, GREY_B).rotate(PI / 2)
        clip_sub.next_to(clip[1], RIGHT, buff=0.1)
        clip.add(clip_sub)

        clip_out = tinted_grid(N_PATCHES + 1, VISION_DIM, vision_rows(with_cls=True), seed=2, cell_size=0.25)
        clip_out.move_to(1.25 * LEFT + 0.2 * UP)
        clip_out_label = shape_label("(10, 5)", clip_out)
        cls_row = clip_out.row(0)
        patch_feats = VGroup(*clip_out.rows()[1:])
        cls_rect = SurroundingRectangle(cls_row, buff=0.03).set_stroke(CLS_COLOR, 3)

        arrow1 = Arrow(patches.get_right(), clip.get_left(), buff=0.1)
        arrow2 = Arrow(clip.get_right(), clip_out.get_left(), buff=0.1)

        self.play(FadeIn(title), FadeIn(patches), FadeIn(patches_label), run_time=self.rt(1, 0.8))
        self.play(GrowArrow(arrow1), FadeIn(clip), run_time=self.rt(1, 0.6))

        # A CLS token joins the patches. It is learned, and has no pixels of its own.
        cls_bar = Rectangle(width=patches.get_width(), height=0.3).set_fill(CLS_COLOR, 1).set_stroke(WHITE, 1.5)
        cls_tag = label("CLS", 20, BLACK).move_to(cls_bar)
        cls_in = VGroup(cls_bar, cls_tag).next_to(patches, UP, buff=0.12)
        cls_in_note = label("+ 1 learned token (no pixels)", 20, CLS_COLOR)
        cls_in_note.next_to(cls_in, UP, buff=0.15)
        self.play(
            patches_label.animate.next_to(patches, DOWN, buff=0.15),
            FadeIn(cls_in, shift=0.2 * DOWN), FadeIn(cls_in_note, shift=0.1 * DOWN),
            run_time=self.rt(1, 0.8),
        )
        self.hold(1, 0.8)

        # Rows (and the CLS token) flow into the encoder ...
        row_copies = patches.rows().copy()
        self.play(
            LaggedStart(*(
                row.animate.scale(0.3).move_to(clip).set_opacity(0)
                for row in row_copies
            ), lag_ratio=0.08),
            cls_in.animate.scale(0.3).move_to(clip.get_top() + 0.5 * DOWN).set_opacity(0),
            FadeOut(cls_in_note),
            run_time=self.rt(1.5, 1.2),
        )
        self.remove(row_copies, cls_in)

        # ... where every token attends to every other token
        dots = VGroup(*(Dot(radius=0.05, fill_color=VISION_COLOR) for _ in range(N_PATCHES)))
        dots.arrange_in_grid(3, 3, buff=0.25).move_to(clip).shift(0.4 * DOWN)
        cls_dot = Dot(radius=0.1, fill_color=CLS_COLOR).move_to(clip).shift(1.1 * UP)
        links = VGroup(*(
            Line(dots[a].get_center(), dots[b].get_center(), path_arc=0.6).set_stroke(BLUE_B, 1.2, 0.7)
            for a in range(N_PATCHES) for b in range(a + 1, N_PATCHES)
            if rng.random() < 0.5
        ))
        attention_label = label("self-attention", 20, BLUE_B).next_to(clip, DOWN, buff=0.15)
        clip_text = VGroup(clip[1], clip_sub)
        self.play(
            clip_text.animate.set_opacity(0.12),
            FadeIn(dots), FadeIn(cls_dot), FadeIn(attention_label),
            run_time=self.rt(1, 0.5),
        )
        self.play(ShowCreation(links, lag_ratio=0.05, run_time=self.rt(1.5, 1)))

        # The CLS token gathers information from all 9 patches
        cls_links = VGroup(*(
            Line(cls_dot.get_center(), d.get_center()).set_stroke(CLS_COLOR, 2.5)
            for d in dots
        ))
        gather_note = label("CLS looks at\nall 9 patches", 20, CLS_COLOR)
        gather_note.next_to(clip, UP, buff=0.15)
        self.play(
            links.animate.set_stroke(opacity=0.15),
            ShowCreation(cls_links, lag_ratio=0.1),
            FadeIn(gather_note),
            run_time=self.rt(1.5, 1.2),
        )
        self.play(LaggedStart(*(
            ShowPassingFlash(line.copy().reverse_points().set_stroke(HIGHLIGHT, 4), time_width=0.6)
            for line in cls_links
        ), lag_ratio=0.08, run_time=self.rt(1.5, 1.2)), Flash(cls_dot, color=CLS_COLOR))
        self.play(
            FadeOut(VGroup(links, cls_links, dots, cls_dot, attention_label, gather_note)),
            clip_text.animate.set_opacity(1),
            run_time=self.rt(1, 0.5),
        )

        # ... and come out as 5-dim embeddings: 9 patch tokens + 1 CLS token
        self.play(GrowArrow(arrow2), run_time=self.rt(1, 0.5))
        self.play(
            LaggedStart(*(
                FadeIn(row, shift=0.4 * RIGHT)
                for row in clip_out.rows()
            ), lag_ratio=0.1, run_time=self.rt(1.5, 1)),
            FadeIn(clip_out_label),
        )
        cls_label = label("CLS = summary of\nthe whole image", 20, CLS_COLOR)
        cls_label.next_to(cls_rect, RIGHT, buff=0.2).shift(0.25 * UP)
        patch_brace = Brace(patch_feats, RIGHT, buff=0.08)
        patch_label = label("one token per patch\n(what is where)", 20, BLUE_C).next_to(patch_brace, RIGHT, SMALL_BUFF)
        self.play(ShowCreation(cls_rect), FadeIn(cls_label, shift=0.1 * LEFT), run_time=self.rt(1, 0.7))
        self.play(FlashAround(cls_row, color=CLS_COLOR), run_time=self.rt(1, 0.7))
        self.play(GrowFromCenter(patch_brace), FadeIn(patch_label), run_time=self.rt(1, 0.7))
        self.hold(2, 1.2)

        # LLaVA drops CLS and keeps the 9 patch tokens
        cross = Cross(cls_row, stroke_width=[0, 5, 0]).set_stroke(RED)
        self.play(ShowCreation(cross), run_time=self.rt(1, 0.7))
        self.hold(1.5, 1)
        self.play(
            FadeOut(VGroup(cls_row, cross, cls_rect, cls_label), shift=0.3 * UP),
            FadeOut(VGroup(patch_brace, patch_label)),
            patch_feats.animate.shift(0.125 * UP),
            Transform(clip_out_label, shape_label("(9, 5)", patch_feats.copy().shift(0.125 * UP))),
            run_time=self.rt(1.2, 0.9),
        )
        self.hold(1, 0.6)

        # Connector MLP
        mlp_frame = RoundedRectangle(width=3.9, height=3.6, corner_radius=0.12)
        mlp_frame.set_stroke(WHITE, 2.5)
        mlp_frame.move_to(2.15 * RIGHT + 0.2 * UP)
        mlp_title = label("Connector · MLP", 26, WHITE).next_to(mlp_frame.get_top(), DOWN, buff=0.15)

        w1 = tinted_grid(VISION_DIM, LANG_DIM, [WEIGHT_COLOR] * VISION_DIM, seed=3, cell_size=0.2)
        w2 = tinted_grid(LANG_DIM, LANG_DIM, [WEIGHT_COLOR] * LANG_DIM, seed=4, cell_size=0.2)
        axes = Axes(
            x_range=(-2, 2, 1), y_range=(-0.5, 2, 1),
            width=1.0, height=0.8,
            axis_config=dict(stroke_width=1, include_tip=False, tick_size=0.03),
        )
        gelu = axes.get_graph(lambda x: 0.5 * x * (1 + math.erf(x / math.sqrt(2))))
        gelu.set_stroke(BLUE_B, 3)
        gelu_group = VGroup(axes, gelu)
        gelu_label = label("GELU", 22, BLUE_B).next_to(gelu_group, UP, buff=0.1)

        mlp_parts = VGroup(w1, VGroup(gelu_label, gelu_group), w2).arrange(RIGHT, buff=0.3)
        mlp_parts.move_to(mlp_frame).shift(0.1 * DOWN)
        w1_label = shape_label("W₁ (5, 6)", w1, DOWN, font_size=20)
        w2_label = shape_label("W₂ (6, 6)", w2, DOWN, font_size=20)

        mlp_out = tinted_grid(N_PATCHES, LANG_DIM, vision_rows(), seed=5, cell_size=0.25)
        mlp_out.move_to(5.4 * RIGHT + 0.2 * UP)
        mlp_out_label = shape_label("(9, 6)", mlp_out)

        arrow3 = Arrow(clip_out.get_right(), mlp_frame.get_left(), buff=0.1)
        arrow4 = Arrow(mlp_frame.get_right(), mlp_out.get_left(), buff=0.1)

        self.play(
            GrowArrow(arrow3),
            ShowCreation(mlp_frame), FadeIn(mlp_title),
            run_time=self.rt(1, 0.7),
        )
        step1 = Tex(R"(9, 5) \cdot (5, 6) \rightarrow (9, 6)", font_size=30)
        step2 = Tex(R"(9, 6) \cdot (6, 6) \rightarrow (9, 6)", font_size=30)
        for step in (step1, step2):
            step.next_to(mlp_frame, DOWN, buff=0.35)

        if self.short:
            self.play(
                FadeIn(w1), FadeIn(gelu_label), ShowCreation(axes), ShowCreation(gelu), FadeIn(w2),
                TransformFromCopy(patch_feats, w1, lag_ratio=0.005),
                run_time=1.2,
            )
        else:
            self.play(FadeIn(w1), FadeIn(w1_label), Write(step1))
            self.play(TransformFromCopy(patch_feats, w1, lag_ratio=0.005, run_time=1.2))
            self.play(FadeIn(gelu_label), ShowCreation(axes), ShowCreation(gelu, run_time=1.5))
            self.play(
                FadeIn(w2), FadeIn(w2_label),
                FadeTransform(step1, step2),
            )
        self.play(GrowArrow(arrow4), run_time=self.rt(1, 0.5))
        self.play(
            LaggedStart(*(
                FadeIn(row, shift=0.4 * RIGHT)
                for row in mlp_out.rows()
            ), lag_ratio=0.1, run_time=self.rt(1.5, 1)),
            FadeIn(mlp_out_label),
        )
        if not self.short:
            self.play(FadeOut(step2))
        self.play(FlashAround(mlp_out, color=VISION_COLOR))
        self.hold(2, 1.5)


class TextEmbedding(VLMScene):
    """"Describe this Image" → token ids → rows of the (32, 6) embedding table → (3, 6)."""

    def construct(self):
        title = section_title("Step 3 · Turn the prompt into vectors")

        words = VGroup(*(
            VGroup(
                Rectangle(width=1.8, height=0.55).set_stroke(GREY_B, 1.5),
                Text(word, font_size=28, slant=ITALIC),
            )
            for word in PROMPT
        ))
        for w in words:
            w[1].move_to(w[0])
        words.arrange(DOWN, buff=0.8).move_to(5.6 * LEFT + 0.3 * DOWN)

        ids = VGroup(*(
            VGroup(
                Rectangle(width=1.0, height=0.45).set_stroke(GREY_B, 1.5),
                Text(str(i), font_size=24, font="Menlo"),
            )
            for i in PROMPT_IDS
        ))
        for box, word in zip(ids, words):
            box[1].move_to(box[0])
            box.next_to(word, RIGHT, buff=0.5)
        ids_header = label("token ids", 22, GREY_B).next_to(ids, UP, buff=0.4)

        table = tinted_grid(VOCAB, LANG_DIM, [GREY_B] * VOCAB, seed=6, cell_size=0.16, low=0.3, high=1.0)
        table.move_to(1.2 * LEFT + 0.35 * DOWN)
        table_label = shape_label("Embedding matrix (32, 6)", table, font_size=24)
        vocab_brace = Brace(table, RIGHT, buff=0.1)
        vocab_label = label("vocab_size", 22).next_to(vocab_brace, RIGHT, SMALL_BUFF)

        rows = [table.row(i) for i in PROMPT_ROWS]
        row_rects = VGroup(*(
            SurroundingRectangle(row, buff=0.01).set_stroke(RED, 2.5)
            for row in rows
        ))

        out = Grid(len(PROMPT), LANG_DIM, cell_size=0.32)
        out.move_to(4.6 * RIGHT + 0.3 * DOWN)
        out.tint_rows([TEXT_COLOR] * len(PROMPT), np.random.default_rng(7), low=0.4, high=1.0)
        out_label = shape_label("(3, 6)", out)

        self.play(FadeIn(title), LaggedStartMap(FadeIn, words, shift=0.2 * RIGHT, lag_ratio=0.2), run_time=self.rt(1, 1))
        self.hold(1, 0.3)
        self.play(
            FadeIn(ids_header),
            LaggedStart(*(
                TransformFromCopy(word, box)
                for word, box in zip(words, ids)
            ), lag_ratio=0.2),
            run_time=self.rt(1, 0.8),
        )
        self.hold(1.5, 0.3)

        self.play(
            LaggedStartMap(FadeIn, table, lag_ratio=0.002, run_time=self.rt(1.5, 0.8)),
            FadeIn(table_label),
        )
        if not self.short:
            self.play(GrowFromCenter(vocab_brace), FadeIn(vocab_label))
            self.wait()

        pointers = VGroup(*(
            Arrow(box.get_right(), rect.get_left(), buff=0.08, stroke_width=2).set_color(GREY_B)
            for box, rect in zip(ids, row_rects)
        ))
        if self.short:
            self.play(
                LaggedStart(*(
                    AnimationGroup(GrowArrow(pointer), ShowCreation(rect))
                    for pointer, rect in zip(pointers, row_rects)
                ), lag_ratio=0.3),
                run_time=1.2,
            )
        else:
            for pointer, rect in zip(pointers, row_rects):
                self.play(GrowArrow(pointer), ShowCreation(rect), run_time=0.8)
            self.wait()

        self.play(FadeIn(out_label), run_time=self.rt(1, 0.4))
        self.play(LaggedStart(*(
            TransformFromCopy(row, target, lag_ratio=0.02)
            for row, target in zip(rows, out.rows())
        ), lag_ratio=0.3, run_time=self.rt(2.5, 1.5)))
        self.play(FlashAround(out, color=TEXT_COLOR))
        self.hold(1, 1.5)
        if not self.short:
            self.wait(2)


class ContextWindow(VLMScene):
    """Stack vision tokens (9, 6) and text tokens (3, 6) into X (12, 6); every context item is vision or text rows."""

    def construct(self):
        title = section_title("Step 4 · Input for the language model")

        vision = tinted_grid(N_PATCHES, LANG_DIM, vision_rows(), seed=5, cell_size=0.25)
        text = Grid(len(PROMPT), LANG_DIM, cell_size=0.25)
        text.tint_rows([TEXT_COLOR] * len(PROMPT), np.random.default_rng(7), low=0.4, high=1.0)
        vision.move_to(5.0 * LEFT + 0.6 * UP)
        text.move_to(2.6 * LEFT + 0.6 * UP)
        vision_label = shape_label("vision tokens (9, 6)", vision, font_size=22, color=VISION_COLOR)
        text_label = shape_label("text tokens (3, 6)", text, font_size=22, color=TEXT_COLOR)

        self.play(FadeIn(title), run_time=self.rt(1, 0.5))
        self.play(FadeIn(vision), FadeIn(vision_label), FadeIn(text), FadeIn(text_label), run_time=self.rt(1, 0.6))
        self.hold(1, 0.6)

        # Concatenate along the sequence axis
        target_v = vision.copy()
        target_t = text.copy()
        stacked = VGroup(target_v, target_t).arrange(DOWN, buff=0).move_to(3.2 * LEFT + 0.1 * DOWN)
        x_label = Tex(R"X \;\; (12, 6)", font_size=36).next_to(stacked, UP, buff=0.2)
        brace_v = Brace(target_v, LEFT, buff=0.1)
        brace_t = Brace(target_t, LEFT, buff=0.1)
        brace_v_label = label("vision", 22, VISION_COLOR).next_to(brace_v, LEFT, SMALL_BUFF)
        brace_t_label = label("language", 22, TEXT_COLOR).next_to(brace_t, LEFT, SMALL_BUFF)

        self.play(
            Transform(vision, target_v),
            Transform(text, target_t),
            FadeOut(vision_label), FadeOut(text_label),
            run_time=self.rt(1.5, 1.2),
        )
        self.play(
            Write(x_label),
            GrowFromCenter(brace_v), FadeIn(brace_v_label),
            GrowFromCenter(brace_t), FadeIn(brace_t_label),
        )
        if self.short:
            same_note = label(
                "To the language model, image tokens\nare just more rows of the same kind.",
                26, GREY_A,
            ).move_to(3.0 * RIGHT + 0.1 * DOWN)
            self.play(FadeIn(same_note, shift=0.2 * LEFT))
            self.play(FlashAround(stacked, color=HIGHLIGHT, run_time=1.5))
            self.hold(short_t=2)
            return
        seq_brace = Brace(stacked, RIGHT, buff=0.1)
        seq_label = label("sequence_length", 22).next_to(seq_brace, RIGHT, SMALL_BUFF)
        dim_brace = Brace(stacked, DOWN, buff=0.1)
        dim_label = label("hidden_dim (Llama 2: 4096, toy: 6)", 22).next_to(dim_brace, DOWN, SMALL_BUFF)
        self.play(
            GrowFromCenter(seq_brace), FadeIn(seq_label),
            GrowFromCenter(dim_brace), FadeIn(dim_label),
        )
        self.wait(1.5)

        # The context: every item is either vision tokens or text tokens
        pill_specs = [  # (text, color, rows it adds to X in the "real conversation" column)
            ("System prompt", TEXT_COLOR, 3),
            ("Tool 1", TEXT_COLOR, 2), ("Tool 2", TEXT_COLOR, 2),
            ("Message history", TEXT_COLOR, 3),
            ("Img 1", VISION_COLOR, 4),
            ("PDF 1 · page image", VISION_COLOR, 3), ("PDF 1 · text", TEXT_COLOR, 2),
            ("User prompt", TEXT_COLOR, 2),
            ("Structured Output", TEXT_COLOR, 2),
        ]
        pills = VGroup()
        for text_str, color, _ in pill_specs:
            words = Text(text_str, font_size=22)
            pill = RoundedRectangle(
                width=words.get_width() + 0.4, height=0.45, corner_radius=0.2,
            ).set_fill(color, 1).set_stroke(width=0)
            words.move_to(pill)
            pills.add(VGroup(pill, words))
        rows_spec = [[0], [1, 2], [3], [4], [5, 6], [7], [8]]
        pill_rows = VGroup(*(
            VGroup(*(pills[k] for k in ks)).arrange(RIGHT, buff=0.15)
            for ks in rows_spec
        )).arrange(DOWN, buff=0.15)
        panel = SurroundingRectangle(pill_rows, buff=0.3).set_stroke(GREY_B, 1.5)
        panel_title = label("CONTEXT", 22, GREY_B).next_to(panel, DOWN, buff=0.1)
        legend = VGroup(*(
            VGroup(Square(0.22).set_fill(color, 1).set_stroke(width=0), label(name, 22, color)).arrange(RIGHT, buff=0.12)
            for name, color in (("vision", VISION_COLOR), ("language", TEXT_COLOR))
        )).arrange(RIGHT, buff=0.5).next_to(panel_title, DOWN, buff=0.2)
        context = VGroup(panel, pill_rows, panel_title, legend).move_to(4.35 * RIGHT + 0.35 * DOWN)

        self.play(
            FadeOut(VGroup(seq_brace, seq_label, dim_brace, dim_label)),
            ShowCreation(panel), FadeIn(panel_title),
            LaggedStartMap(FadeIn, pills, shift=0.2 * UP, lag_ratio=0.1, run_time=2),
        )
        self.play(FadeIn(legend, shift=0.1 * UP))
        self.wait()

        # Our toy X is just two of these items: one image + one prompt
        img_pill, prompt_pill = pills[4], pills[7]
        others = VGroup(*(p for k, p in enumerate(pills) if k not in (4, 7)))
        highlights = VGroup(*(
            SurroundingRectangle(p, buff=0.06).set_stroke(HIGHLIGHT, 2.5)
            for p in (img_pill, prompt_pill)
        ))
        links = VGroup(
            Arrow(img_pill.get_left(), target_v.get_right(), buff=0.15, path_arc=20 * DEGREES).set_color(VISION_COLOR),
            Arrow(prompt_pill.get_left(), target_t.get_right(), buff=0.15, path_arc=-10 * DEGREES).set_color(TEXT_COLOR),
        )
        toy_note = label("our example:\n1 image + 1 prompt", 22, HIGHLIGHT).next_to(stacked, DOWN, buff=0.3)
        self.play(others.animate.set_opacity(0.3), ShowCreation(highlights))
        self.play(LaggedStartMap(GrowArrow, links, lag_ratio=0.4), FadeIn(toy_note), run_time=1.5)
        self.wait(2)

        # A real conversation: every item adds its own rows, in order
        segments = VGroup()
        for (_, color, n_rows), seed in zip(pill_specs, range(30, 40)):
            segments.add(tinted_grid(n_rows, LANG_DIM, [color] * n_rows, seed=seed, cell_size=0.11))
        segments.arrange(DOWN, buff=0).move_to(0.55 * RIGHT + 0.35 * DOWN)
        self.play(
            FadeOut(links), FadeOut(highlights),
            others.animate.set_opacity(1),
        )
        self.play(LaggedStart(*(
            TransformFromCopy(pill[0], seg)
            for pill, seg in zip(pills, segments)
        ), lag_ratio=0.25, run_time=3))
        self.wait(4)


class DecoderAndHead(VLMScene):
    """X → decoder blocks (masked self-attention) → contextualised H → H · Eᵀ = logits → softmax → next word."""

    def show_attention(self, x: Grid, blk: VGroup):
        """Inside the first block: one dot per row of X; a row attends only to itself and the rows above it."""
        colors = context_row_colors()
        dots = VGroup(*(
            Dot(radius=0.06, fill_color=colors[i]).move_to([blk.get_x() - 0.45, x.row(i).get_y(), 0])
            for i in range(N_CONTEXT)
        ))
        attn_label = label("masked self-attention", 20, BLUE_B).next_to(blk, DOWN, buff=0.15)
        blk_text = blk[1]
        self.play(
            blk_text.animate.set_opacity(0),
            FadeIn(dots, lag_ratio=0.05),
            FadeIn(attn_label),
            run_time=self.rt(1, 0.6),
        )

        # a vision row (sees only patches), a text row (sees the image + earlier words), the last row (sees all)
        queries = [N_CONTEXT - 1] if self.short else [4, N_PATCHES + 1, N_CONTEXT - 1]
        for q in queries:
            row_rect = SurroundingRectangle(x.row(q), buff=0.02).set_stroke(HIGHLIGHT, 2.5)
            arcs = VGroup(*(
                Line(dots[q].get_center(), dots[j].get_center(), path_arc=2.0).set_stroke(colors[j], 2, 0.9)
                for j in range(q)
            ))
            self.play(
                ShowCreation(row_rect),
                dots[q].animate.scale(1.8).set_fill(HIGHLIGHT),
                run_time=self.rt(0.6, 0.4),
            )
            self.play(ShowCreation(arcs, lag_ratio=0.05), run_time=self.rt(1.2, 1))
            self.hold(1, 0.8)
            self.play(
                FadeOut(arcs), FadeOut(row_rect),
                dots[q].animate.scale(1 / 1.8).set_fill(colors[q]),
                run_time=self.rt(0.6, 0.4),
            )

        self.play(FadeOut(dots), FadeOut(attn_label), blk_text.animate.set_opacity(1), run_time=self.rt(0.8, 0.5))


    def construct(self):
        rng = np.random.default_rng(11)
        title = section_title("Step 5 · Decoding")

        x = tinted_grid(N_CONTEXT, LANG_DIM, context_row_colors(), seed=8, cell_size=0.2)
        x.move_to(5.8 * LEFT + 0.2 * DOWN)
        x_label = shape_label("X (12, 6)", x)

        block1 = block("DECODER\nBLOCK", 1.5, 3.2, font_size=24)
        block2 = block("DECODER\nBLOCK", 1.5, 3.2, font_size=24)
        block1.move_to(3.8 * LEFT + 0.2 * DOWN)
        block2.move_to(0.2 * LEFT + 0.2 * DOWN)
        x1 = contextualize(x, rng, 0.3).move_to(2.0 * LEFT + 0.2 * DOWN)
        x2 = contextualize(x1, rng, 0.35).move_to(2.0 * RIGHT + 0.2 * DOWN)
        x1_label = shape_label("X′ (12, 6)", x1)
        x2_label = shape_label("H (12, 6)", x2)
        blocks_brace = Brace(VGroup(block1, block2), UP, buff=0.7)
        blocks_label = label("32 decoder blocks", 24).next_to(blocks_brace, UP, SMALL_BUFF)

        arrows = VGroup(
            Arrow(x.get_right(), block1.get_left(), buff=0.1),
            Arrow(block1.get_right(), x1.get_left(), buff=0.1),
            Arrow(x1.get_right(), block2.get_left(), buff=0.1),
            Arrow(block2.get_right(), x2.get_left(), buff=0.1),
        )

        self.play(FadeIn(title), FadeIn(x), FadeIn(x_label), run_time=self.rt(1, 0.6))
        self.play(
            GrowArrow(arrows[0]), FadeIn(block1),
            GrowFromCenter(blocks_brace), FadeIn(blocks_label),
            run_time=self.rt(1, 0.6),
        )
        self.show_attention(x, block1)
        self.play(GrowArrow(arrows[1]), TransformFromCopy(x, x1, path_arc=-30 * DEGREES), FadeIn(x1_label),
                  run_time=self.rt(1, 0.8))
        self.play(GrowArrow(arrows[2]), FadeIn(block2), run_time=self.rt(1, 0.5))
        if not self.short:
            self.play(Indicate(block2, color=HIGHLIGHT, scale_factor=1.03))
        self.play(GrowArrow(arrows[3]), TransformFromCopy(x1, x2, path_arc=-30 * DEGREES), FadeIn(x2_label),
                  run_time=self.rt(1, 0.8))

        self.hold(2.5, 1.5)

        # LM head: H · Eᵀ = logits
        h = x2.copy()
        self.add(h)
        self.play(
            FadeOut(VGroup(x, x_label, block1, block2, x1, x1_label, x2, x2_label, arrows,
                           blocks_brace, blocks_label)),
            h.animate.set_width(0.9).move_to(5.6 * LEFT + 1.2 * UP),
            run_time=self.rt(1.5, 1),
        )
        h_label = shape_label("H (12, 6)", h)

        e_t = tinted_grid(LANG_DIM, VOCAB, [GREY_B] * LANG_DIM, seed=6, cell_size=0.15, low=0.3, high=1.0)
        e_t.move_to(2.0 * LEFT + 1.2 * UP)
        e_t_label = shape_label("Eᵀ (6, 32)", e_t)
        dot = Tex(R"\cdot", font_size=60).move_to(VGroup(h, e_t).get_center())
        dot.set_x((h.get_right()[0] + e_t.get_left()[0]) / 2)

        logits = Grid(N_CONTEXT, VOCAB, cell_size=0.15)
        logit_values = [softmax(rng.normal(0, 1.2, VOCAB)) * 6 for _ in range(N_CONTEXT - 1)]
        last_logits = toy_logits(rng, NEXT_WORD_INDEX)
        last_values = (last_logits - last_logits.min()) / (last_logits.max() - last_logits.min())
        logit_values.append(last_values)
        for i in range(N_CONTEXT):
            for j in range(VOCAB):
                logits.cell(i, j).set_fill(heat_color(logit_values[i][j]), 0.9)
        logits.move_to(3.6 * RIGHT + 1.2 * UP)
        logits_label = shape_label("logits (12, 32)", logits)
        eq = Tex("=", font_size=48)
        eq.set_x((e_t.get_right()[0] + logits.get_left()[0]) / 2).set_y(logits.get_y())

        self.play(FadeIn(h_label), Write(dot), FadeIn(e_t), FadeIn(e_t_label), run_time=self.rt(1.5, 0.8))
        self.hold(1.5, 0)
        self.play(
            Write(eq),
            LaggedStart(*(
                FadeIn(row, shift=0.1 * RIGHT) for row in logits.rows()
            ), lag_ratio=0.08, run_time=self.rt(2, 1.2)),
            FadeIn(logits_label),
        )
        self.hold(1, 0.3)

        # Only the last row matters for the next word
        last_rect = SurroundingRectangle(logits.row(-1), buff=0.02).set_stroke(HIGHLIGHT, 3)
        code = Text("last_token_logits = logits[-1, :]", font_size=24, font="Menlo", fill_color=HIGHLIGHT)
        code.next_to(logits, DOWN, buff=0.3)
        self.play(ShowCreation(last_rect), FadeIn(code, shift=0.1 * DOWN),
                  run_time=self.rt(1, 0.7))
        self.hold(1, 0.5)

        bars = make_bars(softmax(last_logits), bar_width=0.12, max_height=1.8)
        bars.move_to(1.0 * RIGHT + 2.3 * DOWN)
        bars.align_to(2.9 * DOWN, DOWN)
        softmax_label = Text("softmax(last_token_logits)", font_size=24, font="Menlo")
        softmax_label.next_to(bars, LEFT, buff=0.5).align_to(bars, DOWN).shift(0.6 * UP)
        baseline = Line(bars.get_corner(DL), bars.get_corner(DR)).shift(0.02 * DOWN).set_stroke(GREY_B, 1)

        self.play(
            TransformFromCopy(logits.row(-1), bars, lag_ratio=0.01, run_time=self.rt(2, 1.4)),
            ShowCreation(baseline),
            FadeIn(softmax_label),
        )
        peak = bars[NEXT_WORD_INDEX]
        self.play(peak.animate.set_fill(RED), FlashAround(peak, color=RED))
        next_word = Text('next word: "a"', font_size=32, fill_color=RED)
        next_word.next_to(peak, UP, buff=0.2).shift(1.2 * RIGHT)
        pointer = Arrow(next_word.get_left(), peak.get_top(), buff=0.1, stroke_width=2).set_color(RED)
        self.play(FadeIn(next_word, shift=0.2 * DOWN), GrowArrow(pointer))
        self.hold(3, 1.5)


class AutoregressiveGeneration(VLMScene):
    """Append the predicted word to the context and repeat until <eos>."""

    def construct(self):
        rng = np.random.default_rng(21)
        title = section_title("Step 6 · Autoregressive generation")
        cell = 0.12

        context = tinted_grid(N_CONTEXT, LANG_DIM, context_row_colors(), seed=8, cell_size=cell)
        context.move_to(5.0 * LEFT).to_edge(UP, buff=1.6)
        context_label = shape_label("context", context, font_size=22)
        rows_counter = Integer(N_CONTEXT, font_size=26)
        rows_text = VGroup(rows_counter, label("tokens", 22)).arrange(RIGHT, buff=0.12)
        rows_text.next_to(context, LEFT, buff=0.25).align_to(context, UP).shift(0.4 * DOWN)

        vlm = block("Decoder ×32\n+ LM head", 2.4, 1.6, color=BLUE_B, font_size=26)
        vlm.move_to(2.8 * LEFT + 1.5 * UP)
        in_arrow = Arrow(context.get_right() + 0.9 * DOWN, vlm.get_left(), buff=0.15)

        bars_anchor = 1.0 * RIGHT + 0.7 * UP
        out_arrow = Arrow(vlm.get_right(), bars_anchor + 0.8 * UP + 0.2 * LEFT, buff=0.15)

        # Sentence, revealed word by word
        lines = VGroup(*(Text(line, font_size=30, slant=ITALIC) for line in OUTPUT_LINES))
        lines.arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        lines.move_to(2.6 * RIGHT + 2.3 * DOWN)
        lines.set_color(GEN_COLOR)
        out_title = label("Full model output", 22, GREY_B).next_to(lines, UP, aligned_edge=LEFT, buff=0.3)

        word_glyphs = []
        for line_str, line_mob in zip(OUTPUT_LINES, lines):
            n_chars = len(line_str.replace(" ", ""))
            if len(line_mob) != n_chars:  # glyph/char mismatch: reveal whole lines instead
                word_glyphs.append((line_str, line_mob))
                continue
            idx = 0
            for word in line_str.split(" "):
                word_glyphs.append((word, line_mob[idx:idx + len(word)]))
                idx += len(word)

        self.play(FadeIn(title), FadeIn(context), FadeIn(context_label), FadeIn(rows_text), run_time=self.rt(1, 0.6))
        self.play(GrowArrow(in_arrow), FadeIn(vlm), GrowArrow(out_arrow), FadeIn(out_title), run_time=self.rt(1, 0.6))


        last_row = context.row(-1)
        n_detailed = 2 if self.short else 3
        for k, (word, glyphs) in enumerate(word_glyphs):
            new_row = Grid(1, LANG_DIM, cell_size=cell)
            new_row.tint_rows([GEN_COLOR], rng, low=0.4, high=1.0)
            new_row.next_to(last_row, DOWN, buff=0)
            last_row = new_row

            if k < n_detailed:
                peak_index = rng.integers(4, VOCAB - 4)
                bars = make_bars(softmax(toy_logits(rng, peak_index)), bar_width=0.1, max_height=1.4, buff=0.025)
                bars.move_to(bars_anchor).align_to(bars_anchor + 0.7 * DOWN, DOWN)
                bars[peak_index].set_fill(RED)
                word_tag = Text(word, font_size=30, fill_color=RED, slant=ITALIC)
                word_tag.next_to(bars[peak_index], UP, buff=0.15)

                self.play(
                    ShowPassingFlash(in_arrow.copy().set_color(HIGHLIGHT), time_width=0.6),
                    Indicate(vlm, color=HIGHLIGHT, scale_factor=1.03),
                    run_time=self.rt(1, 0.7),
                )
                self.play(LaggedStartMap(GrowFromEdge, bars, edge=DOWN, lag_ratio=0.02, run_time=self.rt(1, 0.7)))
                self.play(FadeIn(word_tag, shift=0.2 * UP), run_time=self.rt(1, 0.5))
                self.play(
                    FadeTransform(word_tag, glyphs),
                    FadeOut(bars),
                    FadeIn(new_row, shift=0.2 * DOWN),
                    ChangeDecimalToValue(rows_counter, rows_counter.get_value() + 1),
                    run_time=self.rt(1.2, 0.9),
                )
            else:
                self.play(
                    Indicate(vlm, color=HIGHLIGHT, scale_factor=1.03),
                    FadeIn(glyphs, shift=0.1 * UP),
                    FadeIn(new_row, shift=0.1 * DOWN),
                    ChangeDecimalToValue(rows_counter, rows_counter.get_value() + 1),
                    run_time=self.rt(0.45, 0.22),
                )

        eos = Text("<eos>", font_size=30, font="Menlo", fill_color=RED).next_to(lines[-1], RIGHT, buff=0.25)
        self.play(Indicate(vlm, color=HIGHLIGHT, scale_factor=1.03), FadeIn(eos, scale=1.3))
        self.play(FlashAround(lines, color=GEN_COLOR, run_time=self.rt(2, 1.2)))
        self.hold(3, 1.5)


class FullPipeline(VLMScene):
    """Zoomed-out recap of the whole VLM."""

    def construct(self):
        title = section_title("How a Vision-Language Model works")

        img = Grid(IMG_SIZE, IMG_SIZE, cell_size=0.09, stroke_width=0)
        colors = get_image_colors()
        for i in range(IMG_SIZE):
            for j in range(IMG_SIZE):
                img.cell(i, j).set_fill(colors[i][j], 1)
        img.move_to(6.0 * LEFT + 1.6 * UP)

        prompt = Text('"Describe\nthis Image"', font_size=24, fill_color=TEXT_COLOR, slant=ITALIC)
        prompt.move_to(6.0 * LEFT + 1.2 * DOWN)

        clip = block("CLIP\nViT", 1.3, 1.0, font_size=24)
        mlp = block("MLP\nconnector", 1.5, 1.0, font_size=22)
        embed = block("Embedding\nlookup", 1.7, 1.0, font_size=22)
        clip.move_to(4.0 * LEFT + 1.6 * UP)
        mlp.move_to(2.0 * LEFT + 1.6 * UP)
        embed.move_to(3.0 * LEFT + 1.2 * DOWN)

        x = VGroup(
            tinted_grid(N_PATCHES, LANG_DIM, vision_rows(), seed=5, cell_size=0.13),
            Grid(len(PROMPT), LANG_DIM, cell_size=0.13).tint_rows(
                [TEXT_COLOR] * len(PROMPT), np.random.default_rng(7), 0.4, 1.0,
            ),
        ).arrange(DOWN, buff=0)
        x.move_to(0.3 * RIGHT + 0.2 * UP)
        x_label = label("X", 24).next_to(x, UP, buff=0.1)

        decoder = block("Decoder\n×32", 1.4, 1.6, color=BLUE_B, font_size=24)
        head = block("LM\nhead", 1.1, 1.6, font_size=24)
        decoder.move_to(2.4 * RIGHT + 0.2 * UP)
        head.move_to(4.2 * RIGHT + 0.2 * UP)
        word = Text('"a"', font_size=40, fill_color=RED, slant=ITALIC).move_to(5.9 * RIGHT + 0.2 * UP)
        word_label = label("softmax\n→ sample", 18, GREY_B).next_to(word, DOWN, buff=0.15)

        def link(a, b, **kw):
            return Arrow(a.get_right(), b.get_left(), buff=0.12, **kw)

        vis_path = VGroup(link(img, clip), link(clip, mlp), Arrow(mlp.get_right(), x[0].get_left(), buff=0.12))
        txt_path = VGroup(link(prompt, embed), Arrow(embed.get_right(), x[1].get_left(), buff=0.12))
        lm_path = VGroup(link(x, decoder), link(decoder, head), link(head, word))
        loop = CurvedArrow(word.get_bottom() + 0.6 * DOWN, x.get_bottom() + 0.1 * DOWN, angle=-PI / 2)
        loop.set_color(GEN_COLOR)
        loop_label = label("append & repeat", 22, GEN_COLOR).next_to(loop, DOWN, buff=0.1)

        vis_label = label("vision encoder", 22, VISION_COLOR).next_to(VGroup(clip, mlp), UP, buff=0.25)
        txt_label = label("text tokens", 22, TEXT_COLOR).next_to(embed, DOWN, buff=0.25)
        lm_label = label("language decoder", 22, BLUE_B).next_to(VGroup(decoder, head), UP, buff=0.5)

        self.play(FadeIn(title), FadeIn(img), FadeIn(prompt), run_time=self.rt(1, 0.6))
        self.play(
            LaggedStart(GrowArrow(vis_path[0]), FadeIn(clip), GrowArrow(vis_path[1]), FadeIn(mlp), lag_ratio=0.4),
            LaggedStart(GrowArrow(txt_path[0]), FadeIn(embed), lag_ratio=0.4),
            FadeIn(vis_label), FadeIn(txt_label),
            run_time=self.rt(2, 1.4),
        )
        self.play(
            GrowArrow(vis_path[2]), GrowArrow(txt_path[1]),
            FadeIn(x), FadeIn(x_label),
        )
        self.play(
            LaggedStart(
                GrowArrow(lm_path[0]), FadeIn(decoder),
                GrowArrow(lm_path[1]), FadeIn(head),
                GrowArrow(lm_path[2]), FadeIn(word),
                lag_ratio=0.3,
            ),
            FadeIn(lm_label), FadeIn(word_label),
            run_time=self.rt(2.5, 1.6),
        )
        self.play(ShowCreation(loop), FadeIn(loop_label), run_time=self.rt(1, 0.7))
        self.hold(1, 0.3)

        # Send a few pulses of "data" through the whole system
        all_paths = [*vis_path, *txt_path, *lm_path, loop]
        for _ in range(1 if self.short else 2):
            self.play(LaggedStart(*(
                ShowPassingFlash(path.copy().set_stroke(HIGHLIGHT, 6), time_width=0.5)
                for path in all_paths
            ), lag_ratio=0.15, run_time=self.rt(3, 2.5)))

        self.hold(4, 3.5)


# ---------------------------------------------------------------------------
# ~1 minute narrated cut: same scenes, fewer details, shorter pauses
#   manimgl videos/vlm/vlm_overview.py TitleCardShort ... -w --hd
#   then: videos/vlm/concat_short.sh  →  media/VLMShort.mp4
# ---------------------------------------------------------------------------
class TitleCardShort(TitleCard):
    short = True


class ImageToPatchesShort(ImageToPatches):
    short = True


class VisionEncoderShort(VisionEncoder):
    short = True


class TextEmbeddingShort(TextEmbedding):
    short = True


class ContextWindowShort(ContextWindow):
    short = True


class DecoderAndHeadShort(DecoderAndHead):
    short = True


class AutoregressiveGenerationShort(AutoregressiveGeneration):
    short = True


class FullPipelineShort(FullPipeline):
    short = True
