"""
How do Vision-Language Models (VLMs) generally work?

A toy, LLaVA-style walk-through built with 3b1b's manim (manimgl):

    image ─► patches ─► CLIP vision encoder ─► MLP connector ─┐
                                                             ├─► context X ─► decoder ×12 ─► LM head ─► softmax ─► next word
    prompt ─► token ids ─► embedding lookup ─────────────────┘                                              │
                                    ▲───────────────────────── append & repeat ◄─────────────────────────────┘

Toy parameters (match the reference diagram):
    image 12×12, patch_size 4, vision_hidden_size 5,
    language_hidden_size 6, vocab 32, 12 decoder blocks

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

OUTPUT_LINES = [
    "a vibrant oil painting of a bouquet",
    "of dahlias and lavender on a white",
    "canvas, within a minimalist studio space.",
]

# Optional: drop a photo here and the toy image will be sampled from it
IMAGE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "painting.png")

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


def get_painting_colors(n: int = IMG_SIZE) -> list[list[str]]:
    """n × n colors: sampled from IMAGE_PATH if present, else a procedural flower painting."""
    if os.path.exists(IMAGE_PATH):
        from PIL import Image
        img = Image.open(IMAGE_PATH).convert("RGB").resize((n, n))
        arr = np.asarray(img) / 255.0
        return [[rgb_to_hex(arr[i, j]) for j in range(n)] for i in range(n)]

    rng = np.random.default_rng(7)
    flowers = np.array([
        [0.55, 0.25, 0.65],  # lavender
        [0.85, 0.35, 0.20],  # orange dahlia
        [0.80, 0.15, 0.30],  # crimson
        [0.95, 0.70, 0.25],  # yellow
        [0.35, 0.30, 0.75],  # blue-violet
    ])
    leaves = np.array([[0.25, 0.45, 0.25], [0.35, 0.55, 0.30]])
    colors = []
    for i in range(n):
        row = []
        for j in range(n):
            y, x = i / (n - 1), j / (n - 1)
            if y > 0.78:  # floor / easel
                rgb = np.array([0.45, 0.32, 0.20]) + rng.normal(0, 0.05, 3)
            elif 0.08 < x < 0.92 and y < 0.75:  # canvas
                r = math.hypot(x - 0.5, (y - 0.33) * 1.2)
                if r < 0.28:
                    rgb = flowers[rng.integers(len(flowers))]
                elif r < 0.38 or (y > 0.5 and abs(x - 0.5) < 0.08):
                    rgb = leaves[rng.integers(len(leaves))]
                else:
                    rgb = np.array([0.93, 0.92, 0.88])
                rgb = rgb + rng.normal(0, 0.04, 3)
            else:  # wall
                rgb = np.array([0.78, 0.78, 0.76]) + rng.normal(0, 0.02, 3)
            row.append(rgb_to_hex(np.clip(rgb, 0, 1)))
        colors.append(row)
    return colors


def patch_cell_indices(pr: int, pc: int, p: int = PATCH_SIZE):
    return [(pr * p + i, pc * p + j) for i in range(p) for j in range(p)]


def patch_token_colors() -> list[list[str]]:
    """Colors of the 9 flattened patches (each a list of 16 pixel colors)."""
    colors = get_painting_colors()
    n_side = IMG_SIZE // PATCH_SIZE
    return [
        [colors[i][j] for i, j in patch_cell_indices(pr, pc)]
        for pr in range(n_side)
        for pc in range(n_side)
    ]


def vision_rows(n=N_PATCHES + 1):
    return [CLS_COLOR] + [VISION_COLOR] * (n - 1)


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
class TitleCard(InteractiveScene):
    def construct(self):
        question = Text("How do Vision-Language Models work?", font_size=56)
        question.to_edge(UP, buff=1.2)

        # Image icon + prompt -> VLM -> text answer
        img = Grid(IMG_SIZE, IMG_SIZE, cell_size=0.12, stroke_width=0)
        for (i, j), cell in zip(((i, j) for i in range(IMG_SIZE) for j in range(IMG_SIZE)), img):
            cell.set_fill(get_painting_colors()[i][j], 1)
        prompt = Text('"Describe this image"', font_size=30, fill_color=TEXT_COLOR)
        inputs = VGroup(img, Text("+", font_size=40), prompt).arrange(DOWN, buff=0.25)
        inputs.move_to(4.3 * LEFT + 0.6 * DOWN)

        vlm = block("VLM", 2.2, 1.6, color=BLUE_B, font_size=48)
        vlm.move_to(0.6 * DOWN)

        answer = Text(
            '"a vibrant oil painting of a\nbouquet of dahlias and lavender..."',
            font_size=28, fill_color=GEN_COLOR, slant=ITALIC,
        )
        answer.move_to(4.3 * RIGHT + 0.6 * DOWN)

        arrow1 = Arrow(inputs.get_right(), vlm.get_left(), buff=0.25)
        arrow2 = Arrow(vlm.get_right(), answer.get_left(), buff=0.25)

        self.play(Write(question, run_time=2))
        self.wait()
        self.play(LaggedStartMap(FadeIn, img, lag_ratio=0.004, run_time=1.5))
        self.play(FadeIn(inputs[1]), Write(prompt))
        self.play(GrowArrow(arrow1), FadeIn(vlm, scale=0.8))
        self.play(GrowArrow(arrow2), Write(answer, run_time=2))
        self.wait(2)

        q_mark = Text("?", font_size=96, fill_color=HIGHLIGHT).move_to(vlm)
        self.play(FadeOut(vlm[1]), FadeIn(q_mark, scale=1.5))
        self.play(FlashAround(vlm, color=HIGHLIGHT))
        self.wait(2)


class ImageToPatches(InteractiveScene):
    """12×12 image → 3×3 grid of 4×4 patches → (9, 16) matrix."""

    def construct(self):
        n, p = IMG_SIZE, PATCH_SIZE
        colors = get_painting_colors()
        title = section_title("Step 1 · Cut the image into patches")

        image = Grid(n, n, cell_size=0.32, stroke_color=BLACK, stroke_width=0.5)
        for i in range(n):
            for j in range(n):
                image.cell(i, j).set_fill(colors[i][j], 1)
        image.move_to(3.4 * LEFT + 0.3 * DOWN)

        self.play(FadeIn(title))
        self.play(LaggedStartMap(FadeIn, image, lag_ratio=0.004, run_time=2))

        # Resolution
        w_brace = Brace(image, UP)
        w_label = label("W = 12 pixels", 28).next_to(w_brace, UP, SMALL_BUFF)
        h_brace = Brace(image, LEFT)
        h_label = label("H = 12", 28).next_to(h_brace, LEFT, SMALL_BUFF)
        resize_note = label(
            "CLIP ViT-L/14@336 resizes every image to 336×336.\n"
            "In this toy example we use 12×12 pixels.",
            22, GREY_B,
        ).to_corner(DR)
        self.play(
            GrowFromCenter(w_brace), FadeIn(w_label, shift=0.2 * UP),
            GrowFromCenter(h_brace), FadeIn(h_label, shift=0.2 * LEFT),
        )
        self.play(FadeIn(resize_note))
        self.wait()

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
            FadeOut(VGroup(w_brace, w_label)),
            LaggedStartMap(ShowCreation, outlines, lag_ratio=0.1, run_time=1.5),
        )
        self.play(GrowFromCenter(p_brace), FadeIn(p_label))
        self.wait()

        # Flatten every patch into one row vector
        rows = VGroup(*(Grid(1, PATCH_DIM, cell_size=0.22) for _ in range(N_PATCHES)))
        rows.arrange(DOWN, buff=0.08).move_to(3.4 * RIGHT + 0.5 * UP)
        for row, group in zip(rows, patch_groups):
            for target, source in zip(row, group):
                target.set_fill(source.get_fill_color(), 1)

        flatten_note = label("flatten 4×4 patch → vector of 16 numbers", 24, HIGHLIGHT)
        flatten_note.next_to(rows, UP, buff=0.5)

        self.play(
            FadeOut(resize_note),
            outlines[0].animate.set_stroke(HIGHLIGHT, 5),
        )
        self.play(TransformFromCopy(patch_groups[0], rows[0], run_time=2.5, lag_ratio=0.03))
        self.play(FadeIn(flatten_note))
        self.wait()
        self.play(
            outlines[0].animate.set_stroke(WHITE, 3),
            LaggedStart(*(
                TransformFromCopy(group, row, lag_ratio=0.01)
                for group, row in zip(patch_groups[1:], rows[1:])
            ), lag_ratio=0.2, run_time=4),
        )

        matrix_label = label("(9, 16)", 30).next_to(rows, UP, buff=0.5)
        token_brace = Brace(rows, RIGHT, buff=0.1)
        token_label = label("9 vision\ntokens", 22).next_to(token_brace, RIGHT, SMALL_BUFF)
        self.play(
            FadeTransform(flatten_note, matrix_label),
            GrowFromCenter(token_brace), FadeIn(token_label),
        )
        self.wait()

        # Formulas
        n_tokens = Tex(
            R"\#\text{tokens} = \frac{W}{p} \times \frac{H}{p} = 3 \times 3 = 9",
            font_size=36,
        )
        dim = Tex(R"\text{token dim} = p^2 \times 3 \;\;(\text{RGB})", font_size=36)
        dim_note = label("toy: we drop the ×3 → p² = 16", 22, GREY_B)
        clip_note = Tex(
            R"\text{CLIP: } \frac{336}{14} \times \frac{336}{14} = 576 \text{ tokens}",
            font_size=32, fill_color=GREY_B,
        )
        formulas = VGroup(n_tokens, dim, dim_note, clip_note).arrange(DOWN, buff=0.22)
        formulas.next_to(rows, DOWN, buff=0.4)

        self.play(Write(n_tokens))
        self.wait()
        self.play(Write(dim), FadeIn(dim_note, shift=0.1 * DOWN))
        self.wait()
        self.play(FadeIn(clip_note, shift=0.1 * DOWN))
        self.wait(2)


class VisionEncoder(InteractiveScene):
    """(9, 16) → CLIP ViT → (10, 5) with CLS → MLP connector → (10, 6)."""

    def construct(self):
        title = section_title("Step 2 · Encode the patches, then project them")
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

        clip_out = tinted_grid(N_PATCHES + 1, VISION_DIM, vision_rows(), seed=2, cell_size=0.25)
        clip_out.move_to(1.25 * LEFT + 0.2 * UP)
        clip_out_label = shape_label("(10, 5)", clip_out)
        cls_rect = SurroundingRectangle(clip_out.row(0), buff=0.02).set_stroke(CLS_COLOR, 3)
        cls_label = label("CLS token", 22, CLS_COLOR).next_to(clip_out_label, UP, buff=0.15)

        arrow1 = Arrow(patches.get_right(), clip.get_left(), buff=0.1)
        arrow2 = Arrow(clip.get_right(), clip_out.get_left(), buff=0.1)

        self.play(FadeIn(title))
        self.play(FadeIn(patches), FadeIn(patches_label))
        self.play(GrowArrow(arrow1), FadeIn(clip))

        # Rows flow into the encoder ...
        row_copies = patches.rows().copy()
        self.play(LaggedStart(*(
            row.animate.scale(0.3).move_to(clip).set_opacity(0)
            for row in row_copies
        ), lag_ratio=0.08, run_time=1.5))
        self.remove(row_copies)

        # ... where every patch attends to every other patch
        dots = VGroup(*(Dot(radius=0.05, fill_color=VISION_COLOR) for _ in range(N_PATCHES)))
        dots.arrange(DOWN, buff=0.3).move_to(clip).shift(0.3 * LEFT)
        links = VGroup(*(
            Line(dots[a].get_center(), dots[b].get_center()).set_stroke(BLUE_B, 1, 0.6)
            for a in range(N_PATCHES) for b in range(a + 1, N_PATCHES)
            if rng.random() < 0.35
        ))
        attention_label = label("self-attention", 20, BLUE_B).next_to(clip, DOWN, buff=0.15)
        self.play(FadeIn(dots), FadeIn(attention_label))
        self.play(ShowCreation(links, lag_ratio=0.05, run_time=1.5))
        self.play(FadeOut(links), FadeOut(dots), FadeOut(attention_label))

        # ... and come out as 5-dim embeddings, plus a CLS summary token
        self.play(GrowArrow(arrow2))
        self.play(
            LaggedStart(*(
                FadeIn(row, shift=0.4 * RIGHT)
                for row in clip_out.rows()
            ), lag_ratio=0.1, run_time=1.5),
            FadeIn(clip_out_label),
        )
        self.play(ShowCreation(cls_rect), FadeIn(cls_label, shift=0.1 * UP))
        self.play(FlashAround(clip_out.row(0), color=CLS_COLOR))
        enc_caption = caption(
            "CLIP's output dim is 768 (1024 for ViT-L/14). Toy: vision_hidden_size = 5.\n"
            "A learned CLS token is prepended → 9 patches + 1 = 10 tokens."
        )
        self.play(FadeIn(enc_caption))
        self.wait(2)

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

        mlp_out = tinted_grid(N_PATCHES + 1, LANG_DIM, vision_rows(), seed=5, cell_size=0.25)
        mlp_out.move_to(5.4 * RIGHT + 0.2 * UP)
        mlp_out_label = shape_label("(10, 6)", mlp_out)

        arrow3 = Arrow(clip_out.get_right(), mlp_frame.get_left(), buff=0.1)
        arrow4 = Arrow(mlp_frame.get_right(), mlp_out.get_left(), buff=0.1)

        self.play(
            FadeOut(enc_caption),
            FadeOut(cls_label), FadeOut(cls_rect),
            GrowArrow(arrow3),
            ShowCreation(mlp_frame), FadeIn(mlp_title),
        )
        step1 = Tex(R"(10, 5) \cdot (5, 6) \rightarrow (10, 6)", font_size=30)
        step2 = Tex(R"(10, 6) \cdot (6, 6) \rightarrow (10, 6)", font_size=30)
        for step in (step1, step2):
            step.next_to(mlp_frame, DOWN, buff=0.35)

        self.play(FadeIn(w1), FadeIn(w1_label), Write(step1))
        self.play(TransformFromCopy(clip_out, w1, lag_ratio=0.005, run_time=1.2))
        self.play(FadeIn(gelu_label), ShowCreation(axes), ShowCreation(gelu, run_time=1.5))
        self.play(
            FadeIn(w2), FadeIn(w2_label),
            FadeTransform(step1, step2),
        )
        self.play(GrowArrow(arrow4))
        self.play(
            LaggedStart(*(
                FadeIn(row, shift=0.4 * RIGHT)
                for row in mlp_out.rows()
            ), lag_ratio=0.1, run_time=1.5),
            FadeIn(mlp_out_label),
        )
        conn_caption = caption(
            "The connector projects vision embeddings into the same space as the word embeddings.\n"
            "LLaVA: 4096 dims. Toy: language_hidden_size = 6."
        )
        self.play(FadeOut(step2), FadeIn(conn_caption))
        self.play(FlashAround(mlp_out, color=VISION_COLOR))
        self.wait(2)


class TextEmbedding(InteractiveScene):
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
        vocab_label = label(
            "vocab_size\n32 in our toy\n32,000 for Llama 2", 22,
        ).next_to(vocab_brace, RIGHT, SMALL_BUFF)

        rows = [table.row(i) for i in PROMPT_ROWS]
        row_rects = VGroup(*(
            SurroundingRectangle(row, buff=0.01).set_stroke(RED, 2.5)
            for row in rows
        ))

        out = Grid(len(PROMPT), LANG_DIM, cell_size=0.32)
        out.move_to(4.6 * RIGHT + 0.3 * DOWN)
        out.tint_rows([TEXT_COLOR] * len(PROMPT), np.random.default_rng(7), low=0.4, high=1.0)
        out_label = shape_label("(3, 6)", out)

        self.play(FadeIn(title))
        self.play(LaggedStartMap(FadeIn, words, shift=0.2 * RIGHT, lag_ratio=0.2))
        self.wait()
        self.play(
            FadeIn(ids_header),
            LaggedStart(*(
                TransformFromCopy(word, box)
                for word, box in zip(words, ids)
            ), lag_ratio=0.2),
        )
        tok_caption = caption("A tokenizer maps every (sub)word to an integer id in the vocabulary.")
        self.play(FadeIn(tok_caption))
        self.wait()

        self.play(
            FadeOut(tok_caption),
            LaggedStartMap(FadeIn, table, lag_ratio=0.002, run_time=1.5),
            FadeIn(table_label),
        )
        self.play(GrowFromCenter(vocab_brace), FadeIn(vocab_label))
        lookup_caption = caption("The embedding matrix is a lookup table: id → one row of length hidden_size.")
        self.play(FadeIn(lookup_caption))

        pointers = VGroup(*(
            Arrow(box.get_right(), rect.get_left(), buff=0.08, stroke_width=2).set_color(GREY_B)
            for box, rect in zip(ids, row_rects)
        ))
        for pointer, rect in zip(pointers, row_rects):
            self.play(GrowArrow(pointer), ShowCreation(rect), run_time=0.8)
        self.wait()

        self.play(FadeIn(out_label))
        self.play(LaggedStart(*(
            TransformFromCopy(row, target, lag_ratio=0.02)
            for row, target in zip(rows, out.rows())
        ), lag_ratio=0.3, run_time=2.5))
        self.play(FlashAround(out, color=TEXT_COLOR))
        self.wait()

        rope_note = caption(
            "Note: no position embedding is added here, because Llama uses RoPE\n"
            "(positions are rotated into the queries/keys inside attention)."
        )
        self.play(FadeTransform(lookup_caption, rope_note))
        self.wait(2)


class ContextWindow(InteractiveScene):
    """Stack vision tokens (10, 6) and text tokens (3, 6) into X (13, 6)."""

    def construct(self):
        title = section_title("Step 4 · One sequence for the language model")

        vision = tinted_grid(N_PATCHES + 1, LANG_DIM, vision_rows(), seed=5, cell_size=0.25)
        text = Grid(len(PROMPT), LANG_DIM, cell_size=0.25)
        text.tint_rows([TEXT_COLOR] * len(PROMPT), np.random.default_rng(7), low=0.4, high=1.0)
        vision.move_to(5.0 * LEFT + 0.6 * UP)
        text.move_to(2.6 * LEFT + 0.6 * UP)
        vision_label = shape_label("vision tokens (10, 6)", vision, font_size=22, color=VISION_COLOR)
        text_label = shape_label("text tokens (3, 6)", text, font_size=22, color=TEXT_COLOR)

        self.play(FadeIn(title))
        self.play(FadeIn(vision), FadeIn(vision_label), FadeIn(text), FadeIn(text_label))
        self.wait()

        # Concatenate along the sequence axis
        target_v = vision.copy()
        target_t = text.copy()
        stacked = VGroup(target_v, target_t).arrange(DOWN, buff=0).move_to(3.2 * LEFT + 0.1 * DOWN)
        x_label = Tex(R"X \;\; (13, 6)", font_size=36).next_to(stacked, UP, buff=0.2)
        brace_v = Brace(target_v, LEFT, buff=0.1)
        brace_t = Brace(target_t, LEFT, buff=0.1)
        brace_v_label = label("vision", 22, VISION_COLOR).next_to(brace_v, LEFT, SMALL_BUFF)
        brace_t_label = label("language", 22, TEXT_COLOR).next_to(brace_t, LEFT, SMALL_BUFF)

        self.play(
            Transform(vision, target_v),
            Transform(text, target_t),
            FadeOut(vision_label), FadeOut(text_label),
            run_time=1.5,
        )
        self.play(
            Write(x_label),
            GrowFromCenter(brace_v), FadeIn(brace_v_label),
            GrowFromCenter(brace_t), FadeIn(brace_t_label),
        )
        seq_brace = Brace(stacked, RIGHT, buff=0.1)
        seq_label = label("sequence_length", 22).next_to(seq_brace, RIGHT, SMALL_BUFF)
        dim_brace = Brace(stacked, DOWN, buff=0.1)
        dim_label = label("hidden_dim (Llama 2: 4096, toy: 6)", 22).next_to(dim_brace, DOWN, SMALL_BUFF)
        self.play(
            GrowFromCenter(seq_brace), FadeIn(seq_label),
            GrowFromCenter(dim_brace), FadeIn(dim_label),
        )
        self.wait()

        # Everything in the context ends up as more rows of X
        pill_specs = [
            ("System prompt", GREY_C),
            ("Img 1", BLUE_D), ("PDF 1", GREEN_D),
            ("Tool 1", GOLD_E), ("Tool 2", GOLD_E),
            ("User prompt", GREY_C),
            ("Message history", MAROON_C),
            ("Structured Output", "#8B5A00"),
        ]
        pills = VGroup()
        for text_str, color in pill_specs:
            words = Text(text_str, font_size=22)
            pill = RoundedRectangle(
                width=words.get_width() + 0.4, height=0.45, corner_radius=0.2,
            ).set_fill(color, 1).set_stroke(width=0)
            words.move_to(pill)
            pills.add(VGroup(pill, words))
        rows_spec = [[0], [1, 2], [3, 4], [5], [6], [7]]
        pill_rows = VGroup(*(
            VGroup(*(pills[k] for k in ks)).arrange(RIGHT, buff=0.15)
            for ks in rows_spec
        )).arrange(DOWN, buff=0.18)
        panel = SurroundingRectangle(pill_rows, buff=0.3).set_stroke(GREY_B, 1.5)
        panel_title = label("CONTEXT", 22, GREY_B).next_to(panel, DOWN, buff=0.1)
        context = VGroup(panel, pill_rows, panel_title).move_to(4.2 * RIGHT + 0.3 * UP)

        self.play(
            ShowCreation(panel), FadeIn(panel_title),
            LaggedStartMap(FadeIn, pills, shift=0.2 * UP, lag_ratio=0.1, run_time=2),
        )
        ctx_caption = caption(
            "Everything we add — system prompt, images, documents, tools, history — becomes more rows of X.\n"
            "The context window caps the number of rows (Llama 2: 4096 tokens)."
        )
        self.play(FadeIn(ctx_caption))
        self.play(LaggedStart(*(
            FlashAround(pill, color=HIGHLIGHT) for pill in pills
        ), lag_ratio=0.15, run_time=2))
        self.wait(2)


class DecoderAndHead(InteractiveScene):
    """X → decoder blocks → contextualised H → H · Eᵀ = logits → softmax → next word."""

    def construct(self):
        rng = np.random.default_rng(11)
        title = section_title("Step 5 · Decoder blocks and the LM head")

        x = tinted_grid(13, LANG_DIM, context_row_colors(), seed=8, cell_size=0.2)
        x.move_to(5.8 * LEFT + 0.2 * DOWN)
        x_label = shape_label("X (13, 6)", x)

        block1 = block("DECODER\nBLOCK", 1.5, 3.2, font_size=24)
        block2 = block("DECODER\nBLOCK", 1.5, 3.2, font_size=24)
        block1.move_to(3.8 * LEFT + 0.2 * DOWN)
        block2.move_to(0.2 * LEFT + 0.2 * DOWN)
        x1 = contextualize(x, rng, 0.3).move_to(2.0 * LEFT + 0.2 * DOWN)
        x2 = contextualize(x1, rng, 0.35).move_to(2.0 * RIGHT + 0.2 * DOWN)
        x1_label = shape_label("X′ (13, 6)", x1)
        x2_label = shape_label("H (13, 6)", x2)
        blocks_brace = Brace(VGroup(block1, block2), UP, buff=0.7)
        blocks_label = label("12 decoder blocks (we only show 2)", 24).next_to(blocks_brace, UP, SMALL_BUFF)

        arrows = VGroup(
            Arrow(x.get_right(), block1.get_left(), buff=0.1),
            Arrow(block1.get_right(), x1.get_left(), buff=0.1),
            Arrow(x1.get_right(), block2.get_left(), buff=0.1),
            Arrow(block2.get_right(), x2.get_left(), buff=0.1),
        )

        self.play(FadeIn(title))
        self.play(FadeIn(x), FadeIn(x_label))
        self.play(
            GrowArrow(arrows[0]), FadeIn(block1),
            GrowFromCenter(blocks_brace), FadeIn(blocks_label),
        )
        block_caption = caption(
            "Each block = masked self-attention + feed-forward network.\n"
            "Shapes never change: (13, 6) in, (13, 6) out — but every row absorbs information from earlier rows."
        )
        self.play(FadeIn(block_caption))
        self.play(Indicate(block1, color=HIGHLIGHT, scale_factor=1.03))
        self.play(GrowArrow(arrows[1]), TransformFromCopy(x, x1, path_arc=-30 * DEGREES), FadeIn(x1_label))
        self.play(GrowArrow(arrows[2]), FadeIn(block2))
        self.play(Indicate(block2, color=HIGHLIGHT, scale_factor=1.03))
        self.play(GrowArrow(arrows[3]), TransformFromCopy(x1, x2, path_arc=-30 * DEGREES), FadeIn(x2_label))

        ctx_note = label(
            "Contextualised embeddings:\nthe rows now mix vision\nand language information",
            22, GREY_A,
        ).next_to(x2, RIGHT, buff=0.4)
        self.play(FadeIn(ctx_note, shift=0.2 * LEFT))
        self.wait(2)

        # LM head: H · Eᵀ = logits
        h = x2.copy()
        self.add(h)
        self.play(
            FadeOut(VGroup(x, x_label, block1, block2, x1, x1_label, x2, x2_label, arrows,
                           blocks_brace, blocks_label, ctx_note, block_caption)),
            FadeTransform(title, section_title("Step 6 · LM head → next-word probabilities")),
            h.animate.set_width(0.9).move_to(5.6 * LEFT + 1.2 * UP),
            run_time=1.5,
        )
        h_label = shape_label("H (13, 6)", h)

        e_t = tinted_grid(LANG_DIM, VOCAB, [GREY_B] * LANG_DIM, seed=6, cell_size=0.15, low=0.3, high=1.0)
        e_t.move_to(2.0 * LEFT + 1.2 * UP)
        e_t_label = shape_label("Eᵀ (6, 32)", e_t)
        dot = Tex(R"\cdot", font_size=60).move_to(VGroup(h, e_t).get_center())
        dot.set_x((h.get_right()[0] + e_t.get_left()[0]) / 2)

        logits = Grid(13, VOCAB, cell_size=0.15)
        logit_values = [softmax(rng.normal(0, 1.2, VOCAB)) * 6 for _ in range(12)]
        last_logits = toy_logits(rng, NEXT_WORD_INDEX)
        last_values = (last_logits - last_logits.min()) / (last_logits.max() - last_logits.min())
        logit_values.append(last_values)
        for i in range(13):
            for j in range(VOCAB):
                logits.cell(i, j).set_fill(heat_color(logit_values[i][j]), 0.9)
        logits.move_to(3.6 * RIGHT + 1.2 * UP)
        logits_label = shape_label("logits (13, 32)", logits)
        eq = Tex("=", font_size=48)
        eq.set_x((e_t.get_right()[0] + logits.get_left()[0]) / 2).set_y(logits.get_y())

        self.play(FadeIn(h_label))
        self.play(Write(dot), FadeIn(e_t), FadeIn(e_t_label))
        tie_caption = caption(
            "The LM head maps each row back onto the vocabulary — often reusing (tying) the embedding matrix, transposed.\n"
            "Each column of the result = a score for one word of the vocabulary."
        )
        self.play(FadeIn(tie_caption))
        self.play(
            Write(eq),
            LaggedStart(*(
                FadeIn(row, shift=0.1 * RIGHT) for row in logits.rows()
            ), lag_ratio=0.08, run_time=2),
            FadeIn(logits_label),
        )
        self.wait()

        # Only the last row matters for the next word
        last_rect = SurroundingRectangle(logits.row(-1), buff=0.02).set_stroke(HIGHLIGHT, 3)
        code = Text("last_token_logits = logits[-1, :]", font_size=24, font="Menlo", fill_color=HIGHLIGHT)
        code.next_to(logits, DOWN, buff=0.3)
        self.play(FadeOut(tie_caption), ShowCreation(last_rect), FadeIn(code, shift=0.1 * DOWN))
        self.wait()

        bars = make_bars(softmax(last_logits), bar_width=0.12, max_height=1.8)
        bars.move_to(1.0 * RIGHT + 2.3 * DOWN)
        bars.align_to(2.9 * DOWN, DOWN)
        softmax_label = Text("softmax(last_token_logits)", font_size=24, font="Menlo")
        softmax_label.next_to(bars, LEFT, buff=0.5).align_to(bars, DOWN).shift(0.6 * UP)
        softmax_sub = label("one bar per vocabulary word", 20, GREY_B).next_to(softmax_label, DOWN, aligned_edge=LEFT)
        baseline = Line(bars.get_corner(DL), bars.get_corner(DR)).shift(0.02 * DOWN).set_stroke(GREY_B, 1)

        self.play(
            TransformFromCopy(logits.row(-1), bars, lag_ratio=0.01, run_time=2),
            ShowCreation(baseline),
            FadeIn(softmax_label), FadeIn(softmax_sub),
        )
        peak = bars[NEXT_WORD_INDEX]
        self.play(peak.animate.set_fill(RED), FlashAround(peak, color=RED))
        next_word = Text('next word: "a"', font_size=32, fill_color=RED)
        next_word.next_to(peak, UP, buff=0.2).shift(1.2 * RIGHT)
        pointer = Arrow(next_word.get_left(), peak.get_top(), buff=0.1, stroke_width=2).set_color(RED)
        self.play(FadeIn(next_word, shift=0.2 * DOWN), GrowArrow(pointer))
        sample_caption = caption(
            "The next word is sampled from this distribution (greedy, top-k, top-p, temperature...)."
        )
        self.play(FadeIn(sample_caption))
        self.wait(2)


class AutoregressiveGeneration(InteractiveScene):
    """Append the predicted word to the context and repeat until <eos>."""

    def construct(self):
        rng = np.random.default_rng(21)
        title = section_title("Step 7 · Autoregressive generation")
        cell = 0.12

        context = tinted_grid(13, LANG_DIM, context_row_colors(), seed=8, cell_size=cell)
        context.move_to(5.0 * LEFT).to_edge(UP, buff=1.6)
        context_label = shape_label("context", context, font_size=22)
        rows_counter = Integer(13, font_size=26)
        rows_text = VGroup(rows_counter, label("tokens", 22)).arrange(RIGHT, buff=0.12)
        rows_text.next_to(context, LEFT, buff=0.25).align_to(context, UP).shift(0.4 * DOWN)

        vlm = block("Decoder ×12\n+ LM head", 2.4, 1.6, color=BLUE_B, font_size=26)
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

        self.play(FadeIn(title))
        self.play(FadeIn(context), FadeIn(context_label), FadeIn(rows_text))
        self.play(GrowArrow(in_arrow), FadeIn(vlm), GrowArrow(out_arrow), FadeIn(out_title))

        loop_caption = caption(
            "The chosen word is appended to the context, and the whole model runs again.\n"
            "This repeats until the model emits an end token or hits max_output_tokens."
        )
        self.play(FadeIn(loop_caption))

        last_row = context.row(-1)
        n_detailed = 3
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
                    run_time=1,
                )
                self.play(LaggedStartMap(GrowFromEdge, bars, edge=DOWN, lag_ratio=0.02, run_time=1))
                self.play(FadeIn(word_tag, shift=0.2 * UP))
                self.play(
                    FadeTransform(word_tag, glyphs),
                    FadeOut(bars),
                    FadeIn(new_row, shift=0.2 * DOWN),
                    ChangeDecimalToValue(rows_counter, rows_counter.get_value() + 1),
                    run_time=1.2,
                )
            else:
                self.play(
                    Indicate(vlm, color=HIGHLIGHT, scale_factor=1.03),
                    FadeIn(glyphs, shift=0.1 * UP),
                    FadeIn(new_row, shift=0.1 * DOWN),
                    ChangeDecimalToValue(rows_counter, rows_counter.get_value() + 1),
                    run_time=0.45,
                )

        eos = Text("<eos>", font_size=30, font="Menlo", fill_color=RED).next_to(lines[-1], RIGHT, buff=0.25)
        self.play(Indicate(vlm, color=HIGHLIGHT, scale_factor=1.03), FadeIn(eos, scale=1.3))
        self.play(FlashAround(lines, color=GEN_COLOR, run_time=2))
        self.wait(3)


class FullPipeline(InteractiveScene):
    """Zoomed-out recap of the whole VLM."""

    def construct(self):
        title = section_title("How a Vision-Language Model works")

        img = Grid(IMG_SIZE, IMG_SIZE, cell_size=0.09, stroke_width=0)
        colors = get_painting_colors()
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
            tinted_grid(N_PATCHES + 1, LANG_DIM, vision_rows(), seed=5, cell_size=0.13),
            Grid(len(PROMPT), LANG_DIM, cell_size=0.13).tint_rows(
                [TEXT_COLOR] * len(PROMPT), np.random.default_rng(7), 0.4, 1.0,
            ),
        ).arrange(DOWN, buff=0)
        x.move_to(0.3 * RIGHT + 0.2 * UP)
        x_label = label("X", 24).next_to(x, UP, buff=0.1)

        decoder = block("Decoder\n×12", 1.4, 1.6, color=BLUE_B, font_size=24)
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

        self.play(FadeIn(title))
        self.play(FadeIn(img), FadeIn(prompt))
        self.play(
            LaggedStart(GrowArrow(vis_path[0]), FadeIn(clip), GrowArrow(vis_path[1]), FadeIn(mlp), lag_ratio=0.4),
            LaggedStart(GrowArrow(txt_path[0]), FadeIn(embed), lag_ratio=0.4),
            FadeIn(vis_label), FadeIn(txt_label),
            run_time=2,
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
            run_time=2.5,
        )
        self.play(ShowCreation(loop), FadeIn(loop_label))
        self.wait()

        # Send a few pulses of "data" through the whole system
        all_paths = [*vis_path, *txt_path, *lm_path, loop]
        for _ in range(2):
            self.play(LaggedStart(*(
                ShowPassingFlash(path.copy().set_stroke(HIGHLIGHT, 6), time_width=0.5)
                for path in all_paths
            ), lag_ratio=0.15, run_time=3))

        summary = caption(
            "Images become tokens, text becomes tokens — and one language model predicts the next word, again and again."
        )
        self.play(Write(summary, run_time=2))
        self.wait(3)
