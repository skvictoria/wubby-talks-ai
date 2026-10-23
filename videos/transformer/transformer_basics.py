"""
Transformer: the basic principles

Built with 3b1b's manim (manimgl), following the structure of the hand-written
"Transformer Architecture" study notes in images/ (pages 2-14):

    tokens → embeddings → positional encoding → Q, K, V → scaled dot-product attention
    → multi-head attention → causal mask → transformer layer → encoder vs decoder
    → training (next-token prediction) → inference & decoding → KV cache

Every example number is computed here with numpy, so matrices on screen are
consistent with each other (a few hand-worked numbers in the notes were off).

Render one scene (low quality):
    manimgl videos/transformer/transformer_basics.py ScaledDotProductAttention -w -l
Render everything in 1080p:
    manimgl videos/transformer/transformer_basics.py -a -w --hd
"""
from __future__ import annotations

import numpy as np
from manimlib import *


# ---------------------------------------------------------------------------
# Example data (shared across scenes so the story is continuous)
# ---------------------------------------------------------------------------
TOKENS = ["I", "love", "AI"]

X = np.array([
    [1, 0, 1, 0],
    [0, 1, 1, 0],
    [1, 1, 0, 1],
])
W_Q = np.array([[1, 0], [0, 1], [1, 0], [0, 1]])
W_K = np.array([[1, 1], [0, 1], [1, 0], [0, 1]])
W_V = np.array([[0, 1], [1, 0], [0, 1], [1, 0]])
Q = X @ W_Q
K = X @ W_K
V = X @ W_V
D_K = Q.shape[1]

SCORES = Q @ K.T
SCALED = SCORES / np.sqrt(D_K)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


WEIGHTS = softmax(SCALED)
OUTPUT = WEIGHTS @ V

SENTENCE = ["I", "love", "machine", "learning"]
SENTENCE_IDS = [101, 2003, 3698, 4082]
EMB = np.round(np.random.default_rng(3).uniform(0, 0.9, (4, 4)), 2)


def positional_encoding(n_pos: int, d: int) -> np.ndarray:
    pe = np.zeros((n_pos, d))
    for pos in range(n_pos):
        for i in range(d // 2):
            angle = pos / 10000 ** (2 * i / d)
            pe[pos, 2 * i] = np.sin(angle)
            pe[pos, 2 * i + 1] = np.cos(angle)
    return pe


PE = positional_encoding(4, 4)


# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
Q_COLOR = YELLOW
K_COLOR = TEAL
V_COLOR = RED_B
EMB_COLOR = BLUE_C
POS_COLOR = GREEN_C
HEAT_COLOR = BLUE_D
HIGHLIGHT = YELLOW
MASK_COLOR = RED
HEAD_COLORS = [BLUE_C, GREEN_C, YELLOW_C, RED_C]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def label(text: str, font_size: int = 24, color=GREY_A, **kwargs) -> Text:
    return Text(text, font_size=font_size, fill_color=color, **kwargs)


def section_title(text: str) -> Text:
    return Text(text, font_size=40).to_edge(UP, buff=0.35)


def caption(text: str, font_size: int = 26) -> Text:
    return Text(text, font_size=font_size, fill_color=GREY_A).to_edge(DOWN, buff=0.35)


def block(text: str, width: float, height: float, color=WHITE, font_size=24, fill_opacity=0.15):
    rect = RoundedRectangle(width=width, height=height, corner_radius=0.12)
    rect.set_stroke(color, 2.5)
    rect.set_fill(color, fill_opacity)
    words = Text(text, font_size=font_size, fill_color=WHITE, alignment="CENTER")
    words.move_to(rect)
    return VGroup(rect, words)


def token_box(word: str, color=GREY_B, font_size=28, width=None):
    words = Text(word, font_size=font_size)
    rect = Rectangle(width=width or words.get_width() + 0.4, height=0.6)
    rect.set_stroke(color, 2)
    words.move_to(rect)
    return VGroup(rect, words)


def num_matrix(values, decimals: int = 0, font_size: int = 30, h_buff=0.45, v_buff=0.3, **kwargs):
    values = np.asarray(values, dtype=float)
    if decimals == 0:
        return IntegerMatrix(values, decimal_config=dict(font_size=font_size),
                             h_buff=h_buff, v_buff=v_buff, **kwargs)
    return DecimalMatrix(values, num_decimal_places=decimals,
                         decimal_config=dict(font_size=font_size),
                         h_buff=h_buff, v_buff=v_buff, **kwargs)


def row_labels(matrix: Matrix, labels, font_size=24, color=GREY_B, buff=0.2) -> VGroup:
    left = matrix.get_brackets()[0]
    return VGroup(*(
        label(text, font_size, color).next_to(left, LEFT, buff=buff).match_y(row)
        for text, row in zip(labels, matrix.get_rows())
    ))


def col_labels(matrix: Matrix, labels, font_size=22, color=GREY_B, buff=0.15) -> VGroup:
    return VGroup(*(
        label(text, font_size, color).next_to(matrix, UP, buff=buff).match_x(col)
        for text, col in zip(labels, matrix.get_columns())
    ))


def heat_squares(matrix: Matrix, values, color=HEAT_COLOR, max_opacity=0.85) -> VGroup:
    """Colored squares behind each entry, opacity proportional to the value."""
    values = np.asarray(values, dtype=float)
    entries = matrix.get_entries()
    w = max(e.get_width() for e in entries) + 0.25
    h = max(e.get_height() for e in entries) + 0.2
    squares = VGroup()
    for entry, value in zip(entries, values.flatten()):
        sq = Rectangle(width=w, height=h).move_to(entry)
        sq.set_stroke(width=0).set_fill(color, max_opacity * value)
        squares.add(sq)
    return squares


def shape_tag(text: str, mob: Mobject, direction=DOWN, **kwargs) -> Text:
    return label(text, 22, **kwargs).next_to(mob, direction, buff=0.15)


def fmt(x: float) -> str:
    return f"{x:.2f}"


# ---------------------------------------------------------------------------
# Scenes
# ---------------------------------------------------------------------------
class TransformerTitle(InteractiveScene):
    def construct(self):
        title = Text("Transformer", font_size=80)
        subtitle = label("the basic principles", 36, GREY_B)
        VGroup(title, subtitle).arrange(DOWN, buff=0.3).move_to(UP)

        chapters = [
            "Tokens & embeddings", "Positional encoding", "Queries, keys & values",
            "Scaled dot-product attention", "Multi-head attention", "Causal mask",
            "The transformer layer", "Encoder vs decoder", "Training",
            "Inference & decoding", "KV cache",
        ]
        items = VGroup(*(
            label(f"{i + 1:>2}. {name}", 24) for i, name in enumerate(chapters)
        ))
        col1 = items[:6].copy().arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        col2 = items[6:].copy().arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        roadmap = VGroup(col1, col2).arrange(RIGHT, buff=1.5, aligned_edge=UP)
        roadmap.to_edge(DOWN, buff=0.6)

        paper = label('"Attention Is All You Need" — Vaswani et al., 2017', 22, GREY_B)
        paper.next_to(subtitle, DOWN, buff=0.4)

        self.play(Write(title, run_time=1.5))
        self.play(FadeIn(subtitle, shift=0.2 * UP))
        self.play(FadeIn(paper))
        self.wait()
        self.play(
            VGroup(title, subtitle, paper).animate.to_edge(UP, buff=0.5),
            LaggedStartMap(FadeIn, VGroup(*col1, *col2), shift=0.2 * RIGHT, lag_ratio=0.08, run_time=2.5),
        )
        self.wait(2)


class WhyTransformer(InteractiveScene):
    """RNN processes tokens one by one; a transformer lets all tokens see each other at once."""

    def construct(self):
        title = section_title("Why transformers?")
        words = ["The", "cat", "sat", "on", "the", "mat"]

        # RNN row
        rnn_title = label("RNN: one token at a time", 28, RED_B).move_to(5.0 * LEFT + 2.4 * UP)
        rnn_title.align_to(6.5 * LEFT, LEFT)
        rnn_tokens = VGroup(*(token_box(w, width=1.0) for w in words)).arrange(RIGHT, buff=0.6)
        rnn_tokens.move_to(1.0 * UP)
        states = VGroup(*(
            Circle(radius=0.22).set_stroke(GREY_B, 2).next_to(tok, UP, buff=0.3)
            for tok in rnn_tokens
        ))
        chain = VGroup(*(
            Arrow(states[i].get_right(), states[i + 1].get_left(), buff=0.05, stroke_width=3)
            for i in range(len(states) - 1)
        ))
        ups = VGroup(*(
            Arrow(tok.get_top(), st.get_bottom(), buff=0.05, stroke_width=2)
            for tok, st in zip(rnn_tokens, states)
        ))
        rnn_steps = VGroup(label("steps:", 24), Integer(0, font_size=30)).arrange(RIGHT)
        rnn_steps.next_to(rnn_tokens, RIGHT, buff=0.5)

        self.play(FadeIn(title))
        self.play(FadeIn(rnn_title), LaggedStartMap(FadeIn, rnn_tokens, lag_ratio=0.1))
        self.play(FadeIn(states), FadeIn(ups), FadeIn(chain), FadeIn(rnn_steps))
        for i, state in enumerate(states):
            self.play(
                state.animate.set_fill(RED_B, 0.8),
                rnn_tokens[i][0].animate.set_stroke(RED_B),
                rnn_steps[1].animate.set_value(i + 1),
                run_time=0.4,
            )

        # Transformer row
        tf_title = label("Transformer: every token looks at every other token, in parallel", 28, BLUE_B)
        tf_title.move_to(1.0 * DOWN).align_to(6.5 * LEFT, LEFT)
        tf_tokens = rnn_tokens.copy().set_stroke(GREY_B).move_to(2.9 * DOWN)
        for tok in tf_tokens:
            tok[0].set_stroke(GREY_B, 2)
        arcs = VGroup()
        for i in range(len(words)):
            for j in range(i + 1, len(words)):
                arc = ArcBetweenPoints(tf_tokens[i].get_top(), tf_tokens[j].get_top(), angle=-PI / 3)
                arc.set_stroke(BLUE_B, 2, opacity=0.7)
                arcs.add(arc)
        tf_steps = VGroup(label("steps:", 24), Integer(1, font_size=30)).arrange(RIGHT)
        tf_steps.next_to(tf_tokens, RIGHT, buff=0.5)

        self.play(FadeIn(tf_title), FadeIn(tf_tokens))
        self.play(ShowCreation(arcs, lag_ratio=0, run_time=1.2), FadeIn(tf_steps))
        self.play(LaggedStart(*(tok[0].animate.set_stroke(BLUE_B) for tok in tf_tokens), lag_ratio=0, run_time=0.5))
        self.wait()
        note = caption("No recurrence, no convolution: self-attention captures long-range links and runs in parallel.")
        self.play(FadeIn(note))
        self.wait(2)


class TokensAndEmbeddings(InteractiveScene):
    """Text → tokens → ids → rows of the embedding table."""

    def construct(self):
        title = section_title("1 · Tokens & embeddings")
        sentence = Text("I love machine learning", font_size=44).move_to(2.3 * UP)

        boxes = VGroup(*(token_box(w, color=BLUE_B, width=2.1) for w in SENTENCE)).arrange(RIGHT, buff=0.35)
        boxes.move_to(1.0 * UP)
        ids = VGroup(*(token_box(str(i), color=GREY_B, font_size=26, width=1.2) for i in SENTENCE_IDS))
        for box, tok in zip(ids, boxes):
            box.next_to(tok, DOWN, buff=0.6)
        id_arrows = VGroup(*(Arrow(t.get_bottom(), i.get_top(), buff=0.08, stroke_width=2) for t, i in zip(boxes, ids)))

        self.play(FadeIn(title))
        self.play(Write(sentence))
        self.wait(0.5)
        self.play(LaggedStart(*(
            AnimationGroup(ReplacementTransform(sentence[w], box[1]), FadeIn(box[0]))
            for w, box in zip(SENTENCE, boxes)
        ), lag_ratio=0.15))
        self.remove(sentence)
        tok_note = caption("Tokenization splits text into units (words or sub-words, e.g. BPE / WordPiece)\nand maps each to an integer id from a fixed vocabulary.")
        self.play(FadeIn(tok_note))
        self.play(LaggedStart(*(
            AnimationGroup(GrowArrow(a), FadeIn(i, shift=0.2 * DOWN))
            for a, i in zip(id_arrows, ids)
        ), lag_ratio=0.2))
        self.wait()

        # Embedding lookup
        id_column = ids.copy().arrange(DOWN, buff=0.25).move_to(5.4 * LEFT + 0.6 * DOWN)
        word_tags = VGroup(*(label(w, 22, BLUE_B).next_to(box, LEFT, buff=0.2) for w, box in zip(SENTENCE, id_column)))
        lookup = block("Embedding\nlookup\n(V × d)", 2.2, 2.2, color=EMB_COLOR)
        lookup.move_to(2.4 * LEFT + 0.6 * DOWN)
        emb = num_matrix(EMB, 2, 28).move_to(2.6 * RIGHT + 0.6 * DOWN)
        emb_tag = shape_tag("token embeddings (4 × 4)", emb)
        a1 = Arrow(id_column.get_right(), lookup.get_left(), buff=0.15)
        a2 = Arrow(lookup.get_right(), emb.get_left(), buff=0.15)

        self.play(
            FadeOut(tok_note), FadeOut(id_arrows), FadeOut(boxes),
            Transform(ids, id_column),
        )
        self.play(FadeIn(word_tags), GrowArrow(a1), FadeIn(lookup))
        self.play(GrowArrow(a2), FadeIn(emb.get_brackets()))
        self.play(LaggedStart(*(
            FadeIn(row, shift=0.3 * RIGHT) for row in emb.get_rows()
        ), lag_ratio=0.25), FadeIn(emb_tag))

        emb_note = caption("Each id picks one row of a learned V × d table. The rows are trained so that\nsimilar tokens get similar vectors.  (BERT-base: V = 30,522, d = 768)")
        self.play(FadeIn(emb_note))
        self.wait(2)


class PositionalEncoding(InteractiveScene):
    """Attention is order-blind → add sinusoidal position vectors."""

    def construct(self):
        title = section_title("2 · Positional encoding")
        self.play(FadeIn(title))

        # --- Part 1: same set of vectors for different orders
        def bag(words, colors):
            boxes = VGroup(*(token_box(w, color=c, width=1.3) for w, c in zip(words, colors)))
            return boxes.arrange(RIGHT, buff=0.25)

        colors = {"dog": BLUE_C, "bites": GREY_B, "man": GREEN_C}
        s1 = bag(["dog", "bites", "man"], [colors[w] for w in ["dog", "bites", "man"]])
        s2 = bag(["man", "bites", "dog"], [colors[w] for w in ["man", "bites", "dog"]])
        VGroup(s1, s2).arrange(DOWN, buff=0.8).move_to(2.5 * LEFT + 0.5 * UP)
        set_view = VGroup(*(token_box(w, color=colors[w], width=1.3) for w in ["bites", "dog", "man"]))
        set_view.arrange(DOWN, buff=0.2).move_to(3.5 * RIGHT + 0.5 * UP)
        set_brace = Brace(set_view, LEFT)
        same = label("attention sees the same\nset of vectors for both", 24).next_to(set_view, DOWN, buff=0.4)

        self.play(FadeIn(s1), FadeIn(s2))
        order = ["bites", "dog", "man"]
        self.play(
            GrowFromCenter(set_brace),
            *(TransformFromCopy(box, set_view[order.index(w)], path_arc=-0.5)
              for box, w in zip(s1, ["dog", "bites", "man"])),
            *(TransformFromCopy(box, set_view[order.index(w)].copy(), path_arc=0.5)
              for box, w in zip(s2, ["man", "bites", "dog"])),
        )
        self.play(FadeIn(same))
        why = caption("Self-attention is permutation invariant: without extra information it cannot tell word order.")
        self.play(FadeIn(why))
        self.wait(2)
        self.clear()
        self.add(title)

        # --- Part 2: sinusoids
        formula = Tex(
            R"PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d}}\right) \qquad "
            R"PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d}}\right)",
            font_size=34,
        ).next_to(title, DOWN, buff=0.35)
        axes = Axes(
            x_range=(0, 6.3, 1), y_range=(-1.2, 1.2, 1), width=6.4, height=3.0,
            axis_config=dict(stroke_width=1.5, include_tip=False),
        ).move_to(3.0 * LEFT + 0.8 * DOWN)
        x_label = label("position", 20).next_to(axes.x_axis, DOWN, buff=0.15).align_to(axes, RIGHT)
        dims = [
            (lambda p: np.sin(p), "dim 0 · sin(pos)", BLUE_C),
            (lambda p: np.cos(p), "dim 1 · cos(pos)", GREEN_C),
            (lambda p: np.sin(p / 100), "dim 2 · sin(pos/100)", YELLOW_C),
            (lambda p: np.cos(p / 100), "dim 3 · cos(pos/100)", RED_C),
        ]
        graphs = VGroup(*(axes.get_graph(f, x_range=(0, 6.3)).set_stroke(c, 3) for f, _, c in dims))
        legend = VGroup(*(
            VGroup(Line(ORIGIN, 0.4 * RIGHT).set_stroke(c, 4), label(name, 20)).arrange(RIGHT, buff=0.15)
            for _, name, c in dims
        )).arrange(DOWN, aligned_edge=LEFT, buff=0.12).next_to(axes, UP, buff=0.2).align_to(axes, LEFT)

        table = num_matrix(PE, 2, 26, h_buff=0.4).move_to(3.9 * RIGHT + 0.8 * DOWN)
        t_rows = row_labels(table, [f"pos {p}" for p in range(4)], 20)
        t_cols = col_labels(table, ["d0", "d1", "d2", "d3"], 20)
        for col, (_, _, c) in zip(t_cols, dims):
            col.set_fill(c)

        self.play(Write(formula))
        self.play(ShowCreation(axes), FadeIn(x_label))
        self.play(LaggedStart(*(ShowCreation(g) for g in graphs), lag_ratio=0.3, run_time=2.5), FadeIn(legend))
        self.play(FadeIn(table.get_brackets()), FadeIn(t_rows), FadeIn(t_cols))

        for pos in range(4):
            line = DashedLine(axes.c2p(pos, -1.2), axes.c2p(pos, 1.2)).set_stroke(WHITE, 1.5)
            dots = VGroup(*(Dot(axes.i2gp(pos, g), radius=0.07).set_fill(g.get_stroke_color()) for g in graphs))
            self.play(ShowCreation(line), FadeIn(dots), run_time=0.5)
            self.play(LaggedStart(*(
                TransformFromCopy(dot, entry) for dot, entry in zip(dots, table.get_row(pos))
            ), lag_ratio=0.1, run_time=0.9))
            self.play(FadeOut(line), FadeOut(dots), run_time=0.3)
        pe_note = caption("Low dimensions oscillate fast, high dimensions slowly: every position gets a unique, smooth fingerprint.")
        self.play(FadeIn(pe_note))
        self.wait(2)
        self.clear()
        self.add(title)

        # --- Part 3: add to the token embeddings
        emb = num_matrix(EMB, 2, 26, h_buff=0.35)
        pe = num_matrix(PE, 2, 26, h_buff=0.35)
        total = num_matrix(EMB + PE, 2, 26, h_buff=0.35)
        plus = Tex("+", font_size=48)
        eq = Tex("=", font_size=48)
        eqn = VGroup(emb, plus, pe, eq, total).arrange(RIGHT, buff=0.3).move_to(0.3 * UP)
        emb_tag = shape_tag("token embedding", emb, color=EMB_COLOR)
        pe_tag = shape_tag("positional encoding", pe, color=POS_COLOR)
        total_tag = shape_tag("input to the transformer", total)
        words = row_labels(emb, SENTENCE, 20, BLUE_B)

        self.play(FadeIn(emb), FadeIn(emb_tag), FadeIn(words))
        self.play(Write(plus), FadeIn(pe), FadeIn(pe_tag))
        self.play(
            Write(eq), FadeIn(total.get_brackets()), FadeIn(total_tag),
            LaggedStart(*(
                TransformFromCopy(VGroup(a, b), c)
                for a, b, c in zip(emb.get_entries(), pe.get_entries(), total.get_entries())
            ), lag_ratio=0.03, run_time=2.5),
        )
        add_note = caption("Same shape (n × d_model), added element-wise. Variants: learned positions, relative positions, RoPE.")
        self.play(FadeIn(add_note))
        self.wait(2)


class QueriesKeysValues(InteractiveScene):
    """Q = X W_Q, K = X W_K, V = X W_V."""

    def construct(self):
        title = section_title("3 · Queries, keys & values")
        self.play(FadeIn(title))

        roles = VGroup(
            label("Query  → what am I looking for?", 28, Q_COLOR),
            label("Key    → what do I contain?", 28, K_COLOR),
            label("Value  → what do I pass along?", 28, V_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to(0.5 * UP)
        self.play(LaggedStartMap(FadeIn, roles, shift=0.2 * RIGHT, lag_ratio=0.4))
        self.wait(1.5)
        self.play(roles.animate.scale(0.6).to_corner(UR, buff=0.4).shift(0.6 * DOWN))

        x_mat = num_matrix(X, font_size=30).move_to(4.6 * LEFT + 0.6 * UP)
        x_rows = row_labels(x_mat, TOKENS, 24, BLUE_B)
        x_tag = shape_tag("X  (3 × 4)", x_mat)

        names = [("Q", W_Q, Q, Q_COLOR), ("K", W_K, K, K_COLOR), ("V", W_V, V, V_COLOR)]
        results = VGroup()

        self.play(FadeIn(x_mat), FadeIn(x_rows), FadeIn(x_tag))
        for k, (name, W, R, color) in enumerate(names):
            w_mat = num_matrix(W, font_size=30).move_to(1.6 * LEFT + 0.6 * UP)
            w_tag = shape_tag(f"W_{name}  (4 × 2)", w_mat, color=color)
            eq = Tex("=", font_size=44).move_to(0.1 * RIGHT + 0.6 * UP)
            r_mat = num_matrix(R, font_size=30).move_to(1.9 * RIGHT + 0.6 * UP)
            r_mat.get_entries().set_fill(color)
            r_tag = shape_tag(f"{name} = X W_{name}  (3 × 2)", r_mat, color=color)

            self.play(FadeIn(w_mat), FadeIn(w_tag), Write(eq), FadeIn(r_mat.get_brackets()), FadeIn(r_tag))
            if k == 0:
                # Spell out a single entry: row of X · column of W
                row_rect = SurroundingRectangle(x_mat.get_row(0), buff=0.1).set_stroke(HIGHLIGHT, 2)
                col_rect = SurroundingRectangle(w_mat.get_column(0), buff=0.1).set_stroke(HIGHLIGHT, 2)
                terms = " + ".join(f"{a}\\cdot{b}" for a, b in zip(X[0], W[:, 0]))
                expansion = Tex(f"{terms} = {R[0, 0]}", font_size=34).move_to(1.9 * DOWN)
                self.play(ShowCreation(row_rect), ShowCreation(col_rect))
                self.play(Write(expansion))
                self.play(TransformFromCopy(VGroup(x_mat.get_row(0), w_mat.get_column(0)), r_mat.get_row(0)[0]))
                self.wait()
                self.play(FadeOut(row_rect), FadeOut(col_rect), FadeOut(expansion))
                rest = [e for idx, e in enumerate(r_mat.get_entries()) if idx != 0]
                self.play(LaggedStart(*(FadeIn(e, scale=1.5) for e in rest), lag_ratio=0.15))
            else:
                self.play(LaggedStart(*(FadeIn(e, scale=1.5) for e in r_mat.get_entries()), lag_ratio=0.1))
            self.wait(0.5)

            small = VGroup(r_mat.copy(), label(name, 30, color))
            results.add(small)
            target = VGroup(r_mat.copy().scale(0.8), label(name, 30, color))
            target[1].next_to(target[0], UP, buff=0.15)
            target.move_to((-2.0 + 3.5 * k) * RIGHT + 2.4 * DOWN)
            self.play(
                Transform(VGroup(r_mat, r_tag), target),
                FadeOut(VGroup(w_mat, w_tag, eq)),
            )
        note = caption("Three learned projections of the same tokens — just matrix multiplications.", 24)
        self.play(FadeIn(note))
        self.wait(2)


class ScaledDotProductAttention(InteractiveScene):
    """softmax(QKᵀ/√d_k) V, step by step, with the numbers from the previous scene."""

    def construct(self):
        title = section_title("4 · Scaled dot-product attention")
        formula = Tex(
            R"\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V",
            font_size=40,
        ).next_to(title, DOWN, buff=0.3)
        self.play(FadeIn(title), Write(formula))

        def highlight(part):
            mob = formula[part] if isinstance(part, str) else part
            return SurroundingRectangle(mob, buff=0.06).set_stroke(HIGHLIGHT, 2)

        center = 0.6 * DOWN

        # Step 1: QKᵀ
        q = num_matrix(Q, font_size=30)
        q.get_entries().set_fill(Q_COLOR)
        kt = num_matrix(K.T, font_size=30)
        kt.get_entries().set_fill(K_COLOR)
        eq = Tex("=", font_size=44)
        s = num_matrix(SCORES, font_size=30)
        step1 = VGroup(q, kt, eq, s).arrange(RIGHT, buff=0.4)
        s.shift(0.6 * RIGHT)
        step1.move_to(center)
        q_rows = row_labels(q, TOKENS, 22, Q_COLOR)
        kt_cols = col_labels(kt, TOKENS, 22, K_COLOR)
        s_rows = row_labels(s, TOKENS, 22, Q_COLOR)
        s_cols = col_labels(s, TOKENS, 22, K_COLOR)
        rect = highlight(R"QK^\top")
        step_label = caption("Step 1 · Similarity: dot product of every query with every key")

        self.play(ShowCreation(rect), FadeIn(step_label))
        self.play(FadeIn(q), FadeIn(q_rows), FadeIn(kt), FadeIn(kt_cols))
        self.play(Write(eq), FadeIn(s.get_brackets()), FadeIn(s_rows), FadeIn(s_cols))
        for i in range(3):
            for j in range(3):
                anims = [TransformFromCopy(VGroup(q.get_row(i), kt.get_column(j)), s.get_rows()[i][j])]
                if i == 0 and j == 0:
                    r1 = SurroundingRectangle(q.get_row(0), buff=0.08).set_stroke(HIGHLIGHT, 2)
                    r2 = SurroundingRectangle(kt.get_column(0), buff=0.08).set_stroke(HIGHLIGHT, 2)
                    self.play(ShowCreation(r1), ShowCreation(r2))
                    self.play(*anims)
                    self.play(FadeOut(r1), FadeOut(r2))
                else:
                    self.play(*anims, run_time=0.35)
        self.wait()

        # Step 2: scale by √d_k
        s_group = VGroup(s, s_rows, s_cols)
        self.play(
            FadeOut(VGroup(q, kt, eq, q_rows, kt_cols)),
            s_group.animate.move_to(3.2 * LEFT + center[1] * UP),
        )
        scaled = num_matrix(SCALED, 2, 30).move_to(2.8 * RIGHT + center)
        sc_rows = row_labels(scaled, TOKENS, 22, Q_COLOR)
        sc_cols = col_labels(scaled, TOKENS, 22, K_COLOR)
        arrow = Arrow(s.get_right(), scaled.get_left(), buff=0.5)
        arrow_label = Tex(R"\div \sqrt{2}", font_size=34).next_to(arrow, UP, buff=0.1)
        self.play(
            Transform(rect, highlight(R"\sqrt{d_k}")),
            FadeTransform(step_label, step_label := caption(
                "Step 2 · Scale by √d_k (here √2 ≈ 1.41) so large dot products don't saturate the softmax")),
        )
        self.play(GrowArrow(arrow), Write(arrow_label))
        self.play(
            FadeIn(scaled.get_brackets()), FadeIn(sc_rows), FadeIn(sc_cols),
            TransformFromCopy(s.get_entries(), scaled.get_entries(), lag_ratio=0.05, run_time=1.5),
        )
        self.wait()

        # Step 3: softmax, row by row
        weights = num_matrix(WEIGHTS, 2, 30).move_to(3.3 * RIGHT + center)
        heat = heat_squares(weights, WEIGHTS)
        w_rows = row_labels(weights, TOKENS, 22, Q_COLOR)
        w_cols = col_labels(weights, TOKENS, 22, K_COLOR)
        self.play(
            FadeOut(VGroup(s_group, arrow, arrow_label)),
            VGroup(scaled, sc_rows, sc_cols).animate.move_to(3.4 * LEFT + center),
            Transform(rect, highlight(R"\text{softmax}")),
            FadeTransform(step_label, step_label := caption(
                "Step 3 · Softmax along each row → attention weights (each row sums to 1)")),
        )
        arrow = Arrow(scaled.get_right(), weights.get_left(), buff=0.4)
        arrow_label = label("softmax\n(row-wise)", 22).next_to(arrow, UP, buff=0.1)
        self.play(GrowArrow(arrow), FadeIn(arrow_label), FadeIn(weights.get_brackets()), FadeIn(w_rows), FadeIn(w_cols))
        for i in range(3):
            self.play(
                TransformFromCopy(scaled.get_row(i), weights.get_row(i)),
                FadeIn(heat[3 * i:3 * i + 3]),
                run_time=0.8,
            )
        sums = VGroup(*(
            label("= 1", 22, GREY_B).next_to(weights.get_brackets()[1], RIGHT, buff=0.2).match_y(row)
            for row in weights.get_rows()
        ))
        self.play(LaggedStartMap(FadeIn, sums, lag_ratio=0.2))
        self.wait()

        # Step 4: weighted sum of values
        weights_group = VGroup(heat, weights, w_rows, w_cols)
        self.play(
            FadeOut(VGroup(scaled, sc_rows, sc_cols, arrow, arrow_label, sums)),
            weights_group.animate.move_to(3.6 * LEFT + center),
            Transform(rect, highlight(formula["V"][-1])),
            FadeTransform(step_label, step_label := caption(
                "Step 4 · Multiply by V: each output row is a weighted average of the value vectors")),
        )
        v = num_matrix(V, font_size=30)
        v.get_entries().set_fill(V_COLOR)
        eq = Tex("=", font_size=44)
        out = num_matrix(OUTPUT, 2, 30)
        VGroup(v, eq, out).arrange(RIGHT, buff=0.4).next_to(weights_group, RIGHT, buff=0.5)
        out_tag = shape_tag("output (3 × 2)", out)
        v_tag = shape_tag("V", v, color=V_COLOR)
        self.play(FadeIn(v), FadeIn(v_tag))
        self.play(Write(eq), FadeIn(out.get_brackets()), FadeIn(out_tag))
        for i in range(3):
            self.play(TransformFromCopy(VGroup(weights.get_row(i), v), out.get_row(i)), run_time=0.8)
        self.wait(2)


class AttentionAsLines(InteractiveScene):
    """The weight matrix drawn as connections between tokens."""

    def construct(self):
        title = section_title("What the attention weights mean")
        top = VGroup(*(token_box(t, color=Q_COLOR, width=1.4) for t in TOKENS)).arrange(RIGHT, buff=1.6)
        bottom = VGroup(*(token_box(t, color=K_COLOR, width=1.4) for t in TOKENS)).arrange(RIGHT, buff=1.6)
        top.move_to(1.6 * UP)
        bottom.move_to(1.2 * DOWN)
        q_tag = label("queries", 22, Q_COLOR).next_to(top, LEFT, buff=0.5)
        k_tag = label("keys / values", 22, K_COLOR).next_to(bottom, LEFT, buff=0.5)

        self.play(FadeIn(title), FadeIn(top), FadeIn(bottom), FadeIn(q_tag), FadeIn(k_tag))

        for i, token in enumerate(TOKENS):
            lines = VGroup()
            numbers = VGroup()
            for j in range(3):
                w = WEIGHTS[i, j]
                line = Line(top[i].get_bottom(), bottom[j].get_top(), buff=0.05)
                line.set_stroke(HIGHLIGHT, 2 + 14 * w, opacity=0.3 + 0.7 * w)
                lines.add(line)
                numbers.add(label(fmt(w), 22, HIGHLIGHT).move_to(line.pfp(0.62)).shift(0.3 * RIGHT))
            terms = " + ".join(f"{WEIGHTS[i, j]:.2f}\\,v_{{\\text{{{TOKENS[j]}}}}}" for j in range(3))
            out_vec = ", ".join(f"{x:.2f}" for x in OUTPUT[i])
            expr = Tex(f"z_{{\\text{{{token}}}}} = {terms} = [{out_vec}]", font_size=32).move_to(2.6 * DOWN)

            self.play(top[i][0].animate.set_fill(Q_COLOR, 0.3), ShowCreation(lines, lag_ratio=0.2), FadeIn(numbers))
            self.play(Write(expr))
            self.wait(1.5)
            self.play(FadeOut(lines), FadeOut(numbers), FadeOut(expr), top[i][0].animate.set_fill(opacity=0))

        note = caption("Thicker line = more attention. Each token's new vector mixes in information from the tokens it attends to.")
        self.play(FadeIn(note))
        self.wait(2)


class MultiHeadAttention(InteractiveScene):
    """h heads in parallel → concat → W^O."""

    def construct(self):
        title = section_title("5 · Multi-head attention")
        self.play(FadeIn(title))
        rng = np.random.default_rng(5)
        n_heads = 4

        x = Rectangle(width=0.9, height=2.4).set_fill(EMB_COLOR, 0.5).set_stroke(EMB_COLOR, 2)
        x.move_to(5.6 * LEFT + 0.3 * DOWN)
        x_tag = label("X\n(n × d_model)", 20).next_to(x, DOWN, buff=0.15)

        heads = VGroup()
        for h in range(n_heads):
            frame = RoundedRectangle(width=1.8, height=0.95, corner_radius=0.08).set_stroke(HEAD_COLORS[h], 2)
            w = softmax(rng.normal(0, 1.5, (3, 3)))
            grid = VGroup(*(
                Square(0.22).set_stroke(width=0.5, color=GREY_D).set_fill(HEAD_COLORS[h], 0.1 + 0.85 * w[i, j])
                for i in range(3) for j in range(3)
            )).arrange_in_grid(3, 3, buff=0)
            name = label(f"head {h + 1}" if h < n_heads - 1 else "head h", 18)
            VGroup(name, grid).arrange(RIGHT, buff=0.2).move_to(frame)
            heads.add(VGroup(frame, grid, name))
        heads.arrange(DOWN, buff=0.18).move_to(2.6 * LEFT + 0.3 * DOWN)

        zs = VGroup(*(
            Rectangle(width=0.3, height=0.8).set_fill(c, 0.7).set_stroke(c, 1.5).match_y(head)
            for c, head in zip(HEAD_COLORS, heads)
        ))
        zs.set_x(-0.6)
        z_tags = VGroup(*(label(f"Z{i + 1}" if i < n_heads - 1 else "Zh", 18).next_to(z, RIGHT, buff=0.1) for i, z in enumerate(zs)))

        concat = VGroup(*(Rectangle(width=0.3, height=2.4).set_fill(c, 0.7).set_stroke(c, 1.5) for c in HEAD_COLORS))
        concat.arrange(RIGHT, buff=0).move_to(1.6 * RIGHT + 0.3 * DOWN)
        concat_tag = label("concat\n(n × h·d_k)", 20).next_to(concat, DOWN, buff=0.15)
        wo = block("W^O", 1.0, 1.2, color=GREY_B, font_size=26).move_to(3.6 * RIGHT + 0.3 * DOWN)
        out = Rectangle(width=0.9, height=2.4).set_fill(PURPLE_B, 0.5).set_stroke(PURPLE_B, 2).move_to(5.5 * RIGHT + 0.3 * DOWN)
        out_tag = label("output\n(n × d_model)", 20).next_to(out, DOWN, buff=0.15)

        split_arrows = VGroup(*(Arrow(x.get_right(), head.get_left(), buff=0.1, stroke_width=2) for head in heads))
        z_arrows = VGroup(*(Arrow(head.get_right(), z.get_left(), buff=0.1, stroke_width=2) for head, z in zip(heads, zs)))

        self.play(FadeIn(x), FadeIn(x_tag))
        self.play(LaggedStart(*(GrowArrow(a) for a in split_arrows), lag_ratio=0.1), LaggedStartMap(FadeIn, heads, lag_ratio=0.15))
        head_note = caption("Each head has its own W_Q, W_K, W_V and runs attention in parallel,\nso different heads can learn different relationships (syntax, coreference, nearby words...).")
        self.play(FadeIn(head_note))
        self.play(LaggedStart(*(GrowArrow(a) for a in z_arrows), lag_ratio=0.1), LaggedStartMap(FadeIn, zs, lag_ratio=0.1), FadeIn(z_tags))
        self.play(
            LaggedStart(*(TransformFromCopy(z, c) for z, c in zip(zs, concat)), lag_ratio=0.15, run_time=1.5),
            FadeIn(concat_tag),
        )
        self.play(GrowArrow(Arrow(concat.get_right(), wo.get_left(), buff=0.1)), FadeIn(wo))
        self.play(GrowArrow(Arrow(wo.get_right(), out.get_left(), buff=0.1)), FadeIn(out, shift=0.3 * RIGHT), FadeIn(out_tag))
        formula = Tex(R"\text{MultiHead}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)\,W^O", font_size=34)
        formula.next_to(title, DOWN, buff=0.3)
        self.play(Write(formula))
        self.wait(2)

        # BERT-base dimensions
        self.play(*(FadeOut(m) for m in self.mobjects if m is not title))
        bert = label("Example: BERT-base", 30).move_to(2.2 * UP)
        bar = VGroup(*(
            Rectangle(width=0.9, height=0.8).set_fill(interpolate_color(BLUE_D, GREEN_C, i / 11), 0.8).set_stroke(BLACK, 2)
            for i in range(12)
        )).arrange(RIGHT, buff=0).move_to(0.6 * UP)
        whole = Brace(bar, UP)
        whole_label = Tex(R"d_{model} = 768", font_size=34).next_to(whole, UP, buff=0.1)
        seg_labels = VGroup(*(Text("64", font_size=20).move_to(seg) for seg in bar))
        facts = VGroup(
            Tex(R"h = 12 \text{ heads}", font_size=34),
            Tex(R"d_k = d_v = d_{model} / h = 768 / 12 = 64", font_size=34),
            Tex(R"\text{concat}: (n \times 12 \cdot 64) = (n \times 768) \xrightarrow{\;W^O\;} (n \times 768)", font_size=34),
        ).arrange(DOWN, buff=0.3).move_to(1.6 * DOWN)

        self.play(FadeIn(bert))
        self.play(FadeIn(bar[0].copy().replace(bar, stretch=True)), GrowFromCenter(whole), Write(whole_label))
        self.play(LaggedStartMap(FadeIn, bar, lag_ratio=0.05), LaggedStartMap(FadeIn, seg_labels, lag_ratio=0.05))
        self.play(LaggedStartMap(FadeIn, facts, shift=0.2 * DOWN, lag_ratio=0.4, run_time=2))
        self.wait(2)


class CausalMask(InteractiveScene):
    """Decoders may not look at future tokens."""

    def construct(self):
        title = section_title("6 · Causal (look-ahead) mask")
        words = ["The", "cat", "sat", "on"]
        rng = np.random.default_rng(9)
        scores = np.round(rng.uniform(-1, 2, (4, 4)), 1)
        mask = np.tril(np.ones((4, 4)))
        masked = np.where(mask == 1, scores, -np.inf)
        weights = softmax(masked)

        s = num_matrix(scores, 1, 28).move_to(3.6 * LEFT + 0.4 * DOWN)
        s_rows = row_labels(s, words, 22, Q_COLOR)
        s_cols = col_labels(s, words, 22, K_COLOR)
        s_tag = shape_tag("scores  QKᵀ/√d_k", s)

        self.play(FadeIn(title))
        self.play(FadeIn(s), FadeIn(s_rows), FadeIn(s_cols), FadeIn(s_tag))
        problem = caption("When training a decoder to predict the next word, position 2 must not see the words after it.")
        self.play(FadeIn(problem))
        self.wait()

        mask_mat = num_matrix(mask, font_size=28).move_to(3.4 * RIGHT + 0.4 * DOWN)
        m_tag = shape_tag("mask: 1 = attend, 0 = blocked", mask_mat)
        for i in range(4):
            for j in range(4):
                if mask[i, j] == 0:
                    mask_mat.get_rows()[i][j].set_fill(MASK_COLOR)
        self.play(FadeIn(mask_mat), FadeIn(m_tag))
        self.wait()

        cells = [[s.get_rows()[i][j] for j in range(4)] for i in range(4)]
        for i in range(4):
            for j in range(4):
                if mask[i, j] == 0:
                    inf = Tex(R"-\infty", font_size=28).set_fill(MASK_COLOR).move_to(cells[i][j])
                    self.play(FadeTransform(cells[i][j], inf), run_time=0.25)
                    cells[i][j] = inf
        step_caption = caption("Blocked scores are set to −∞ before the softmax...")
        self.play(FadeTransform(problem, step_caption))
        self.wait()

        w = num_matrix(weights, 2, 28).move_to(mask_mat)
        heat = heat_squares(w, weights)
        w_tag = shape_tag("attention weights", w)
        for i in range(4):
            for j in range(4):
                if mask[i, j] == 0:
                    w.get_rows()[i][j].set_fill(GREY_D)
        self.play(FadeOut(mask_mat), FadeOut(m_tag))
        self.play(FadeIn(w.get_brackets()), FadeIn(w_tag))
        for i in range(4):
            self.play(
                TransformFromCopy(VGroup(*cells[i]), w.get_row(i)),
                FadeIn(heat[4 * i:4 * i + 4]),
                run_time=0.7,
            )
        end = caption("...so e^(−∞) = 0: each position attends only to itself and the past.")
        self.play(FadeTransform(step_caption, end))
        self.wait(2)


class TransformerLayer(InteractiveScene):
    """MHA → Add & Norm → FFN → Add & Norm, stacked N times."""

    def construct(self):
        title = section_title("7 · The transformer layer")
        self.play(FadeIn(title))

        y = 0.9
        x_in = label("X", 30).move_to(6.4 * LEFT + y * UP)
        mha = block("Multi-Head\nAttention", 1.9, 1.2, color=BLUE_C).move_to(4.3 * LEFT + y * UP)
        add1 = block("Add &\nNorm", 1.2, 1.2, color=YELLOW_C).move_to(2.2 * LEFT + y * UP)
        ffn = block("Feed\nForward", 1.7, 1.2, color=PINK).move_to(0.2 * RIGHT + y * UP)
        add2 = block("Add &\nNorm", 1.2, 1.2, color=YELLOW_C).move_to(2.4 * RIGHT + y * UP)
        x_out = label("X′", 30).move_to(4.2 * RIGHT + y * UP)
        chain = [x_in, mha, add1, ffn, add2, x_out]
        arrows = VGroup(*(Arrow(a.get_right(), b.get_left(), buff=0.12) for a, b in zip(chain, chain[1:])))

        def residual(start_x, target):
            p0 = np.array([start_x, y, 0])
            p1 = np.array([start_x, y - 1.1, 0])
            p2 = np.array([target.get_x(), y - 1.1, 0])
            path = VMobject().set_points_as_corners([p0, p1, p2])
            path.set_stroke(GREY_B, 2)
            tip = Arrow(p2, target.get_bottom(), buff=0.0, stroke_width=2)
            return VGroup(path, tip)

        res1 = residual(-5.6, add1)
        res2 = residual(-1.0, add2)
        res_label = label("residual connection", 20, GREY_B).next_to(res1, DOWN, buff=0.1)

        self.play(FadeIn(x_in))
        for arrow, mob in zip(arrows, chain[1:]):
            self.play(GrowArrow(arrow), FadeIn(mob), run_time=0.5)
        self.play(ShowCreation(res1), ShowCreation(res2), FadeIn(res_label))

        formulas = VGroup(
            Tex(R"Z_1 = \text{LayerNorm}(X + \text{MultiHead}(X))", font_size=32),
            Tex(R"X' = \text{LayerNorm}(Z_1 + \text{FFN}(Z_1))", font_size=32),
        ).arrange(DOWN, buff=0.2, aligned_edge=LEFT).move_to(1.4 * DOWN)
        self.play(Write(formulas[0]))
        self.play(Write(formulas[1]))
        layer_note = caption("Residuals keep the original signal flowing; LayerNorm keeps activations stable.\n(Original transformer normalizes after the add; most modern LLMs normalize before each sub-layer.)", 22)
        self.play(FadeIn(layer_note))

        # Data flowing through
        flow_path = VMobject().set_points_as_corners([x_in.get_right(), x_out.get_left()])
        for _ in range(2):
            self.play(
                ShowPassingFlash(flow_path.copy().set_stroke(HIGHLIGHT, 6), time_width=0.4),
                ShowPassingFlash(res1[0].copy().set_stroke(HIGHLIGHT, 5), time_width=0.6),
                ShowPassingFlash(res2[0].copy().set_stroke(HIGHLIGHT, 5), time_width=0.6),
                run_time=1.5,
            )
        self.wait()

        # FFN zoom-in
        self.play(FadeOut(VGroup(formulas, layer_note)))
        d_model = Rectangle(width=0.5, height=1.2).set_fill(BLUE_C, 0.6).set_stroke(BLUE_C, 2)
        d_ff = Rectangle(width=0.5, height=2.4).set_fill(PINK, 0.6).set_stroke(PINK, 2)
        d_out = d_model.copy()
        relu_axes = Axes(x_range=(-2, 2, 1), y_range=(-0.5, 2, 1), width=1.2, height=0.9,
                         axis_config=dict(stroke_width=1, include_tip=False, tick_size=0.03))
        relu = relu_axes.get_graph(lambda t: max(t, 0)).set_stroke(YELLOW, 3)
        relu_group = VGroup(relu_axes, relu)
        ffn_row = VGroup(d_model, d_ff, relu_group, d_out).arrange(RIGHT, buff=1.0).move_to(2.0 * DOWN)
        tags = VGroup(
            label("768", 22).next_to(d_model, DOWN, buff=0.1),
            label("3072", 22).next_to(d_ff, DOWN, buff=0.1),
            label("ReLU", 22, YELLOW).next_to(relu_group, DOWN, buff=0.1),
            label("768", 22).next_to(d_out, DOWN, buff=0.1),
        )
        ffn_arrows = VGroup(
            Arrow(d_model.get_right(), d_ff.get_left(), buff=0.1),
            Arrow(d_ff.get_right(), relu_group.get_left(), buff=0.1),
            Arrow(relu_group.get_right(), d_out.get_left(), buff=0.1),
        )
        w1 = Tex("W_1", font_size=28).next_to(ffn_arrows[0], UP, buff=0.05)
        w2 = Tex("W_2", font_size=28).next_to(ffn_arrows[2], UP, buff=0.05)
        zoom_lines = VGroup(
            DashedLine(ffn.get_corner(DL), ffn_row.get_corner(UL) + 0.2 * UP),
            DashedLine(ffn.get_corner(DR), ffn_row.get_corner(UR) + 0.2 * UP),
        ).set_stroke(GREY_C, 1)
        ffn_formula = Tex(R"\text{FFN}(x) = W_2\,\text{ReLU}(W_1 x + b_1) + b_2", font_size=30)
        ffn_formula.next_to(ffn_row, RIGHT, buff=0.6)
        ffn_note = label("expand to d_ff = 4 · d_model,\nthen project back —\nsame weights at every position", 20)
        ffn_note.next_to(ffn_row, LEFT, buff=0.5)

        self.play(ShowCreation(zoom_lines), FadeIn(d_model), FadeIn(tags[0]))
        self.play(GrowArrow(ffn_arrows[0]), FadeIn(w1), TransformFromCopy(d_model, d_ff), FadeIn(tags[1]))
        self.play(GrowArrow(ffn_arrows[1]), ShowCreation(relu_axes), ShowCreation(relu), FadeIn(tags[2]))
        self.play(GrowArrow(ffn_arrows[2]), FadeIn(w2), TransformFromCopy(d_ff, d_out), FadeIn(tags[3]))
        self.play(FadeIn(ffn_note))
        self.wait(2)

        # Stack N times
        layer = VGroup(*chain[1:-1], *arrows[1:-1], res1, res2, res_label)
        self.play(FadeOut(VGroup(zoom_lines, ffn_row, tags, ffn_arrows, w1, w2, ffn_note)))
        frame = SurroundingRectangle(layer, buff=0.2).set_stroke(GREY_B, 2)
        stack = VGroup(*(frame.copy().set_fill(BLACK, 1).shift(0.18 * i * (UP + RIGHT)) for i in range(3, 0, -1)))
        stack.set_stroke(GREY_C, 1.5)
        n_label = Tex(R"\times N", font_size=48).next_to(stack, UP, buff=0.15).align_to(stack, RIGHT)
        self.add(stack, layer)
        self.play(FadeIn(stack, lag_ratio=0.3), ShowCreation(frame), Write(n_label))
        n_note = caption("The same layer design is stacked N times (BERT-base 12, GPT-3 96), each with its own weights.\nShapes never change: (n × d_model) in, (n × d_model) out.")
        self.play(FadeIn(n_note))
        self.wait(2)


class EncoderVsDecoder(InteractiveScene):
    def construct(self):
        title = section_title("8 · Encoder vs decoder")
        self.play(FadeIn(title))

        def tower(names, colors, x):
            boxes = VGroup(*(block(n, 3.0, 0.5, color=c, font_size=20) for n, c in zip(names, colors)))
            boxes.arrange(UP, buff=0.12).move_to(x * RIGHT + 0.2 * DOWN)
            frame = SurroundingRectangle(boxes, buff=0.2).set_stroke(GREY_B, 1.5)
            n = Tex(R"\times N", font_size=34).next_to(frame, LEFT, buff=0.15)
            return VGroup(frame, boxes, n)

        enc = tower(
            ["Self-Attention", "Add & Norm", "Feed Forward", "Add & Norm"],
            [BLUE_C, YELLOW_C, PINK, YELLOW_C], -3.6,
        )
        dec = tower(
            ["Masked Self-Attention", "Add & Norm", "Cross-Attention", "Add & Norm", "Feed Forward", "Add & Norm"],
            [BLUE_C, YELLOW_C, TEAL, YELLOW_C, PINK, YELLOW_C], 3.0,
        )
        enc_title = label("Encoder", 30, BLUE_B).next_to(enc[0], UP, buff=0.2)
        dec_title = label("Decoder", 30, GREEN_B).next_to(dec[0], UP, buff=0.2)
        enc_in = label('"I love AI"', 24, GREY_A).next_to(enc[0], DOWN, buff=0.35)
        dec_in = label('"<s> Ich liebe"  (shifted right)', 22, GREY_A).next_to(dec[0], DOWN, buff=0.35)
        head = block("Linear + Softmax", 2.6, 0.5, color=GREY_B, font_size=20).next_to(dec_title, UP, buff=0.15)
        dec_out = label('→ next word: "KI"', 22, GREEN_B).next_to(head, RIGHT, buff=0.2)

        cross = dec[1][2]
        bridge = VGroup(
            Line(enc[0].get_right(), np.array([0, enc[0].get_right()[1], 0])),
            Arrow(np.array([0, enc[0].get_right()[1], 0]), cross.get_left(), buff=0.05),
        ).set_stroke(TEAL, 3)
        bridge[1].set_color(TEAL)
        bridge_label = label("K, V from encoder\nQ from decoder", 20, TEAL).next_to(bridge[0], DOWN, buff=0.1)

        self.play(FadeIn(enc), FadeIn(enc_title), FadeIn(enc_in))
        self.play(FadeIn(dec), FadeIn(dec_title), FadeIn(dec_in))
        self.play(ShowCreation(bridge), FadeIn(bridge_label))
        self.play(FadeIn(head), FadeIn(dec_out))
        note = caption("Encoder: reads the whole input (bidirectional) → contextual embeddings.\nDecoder: generates one token at a time (masked), consulting the encoder via cross-attention.")
        self.play(FadeIn(note))
        self.wait(2)

        families = [
            ("Encoder-only: BERT, RoBERTa → understanding (classification, search)", None, BLUE_B),
            ("Decoder-only: GPT, Llama → text generation (no cross-attention)", None, GREEN_B),
            ("Encoder–decoder: original Transformer, T5 → translation, summarization", None, WHITE),
        ]
        def dimmer(*mobs):
            return VGroup(*(
                SurroundingRectangle(m, buff=0.08).set_stroke(width=0).set_fill(BLACK, 0.8)
                for m in mobs
            ))

        dims = [
            dimmer(VGroup(dec, dec_title, dec_in, head, dec_out), VGroup(bridge, bridge_label)),
            dimmer(VGroup(enc, enc_title, enc_in), VGroup(bridge, bridge_label), cross),
            VGroup(),
        ]
        current, current_dim = note, VGroup()
        for (text, _, color), dim in zip(families, dims):
            new_caption = caption(text).set_fill(color)
            self.play(FadeOut(current_dim), FadeIn(dim), FadeTransform(current, new_caption))
            current, current_dim = new_caption, dim
            self.wait(1.5)
        self.wait()


class TrainingObjective(InteractiveScene):
    """Next-token prediction with cross-entropy loss."""

    def construct(self):
        title = section_title("9 · Training: predict the next token")
        words = ["The", "cat", "sat", "on", "the", "mat"]
        probs = [0.20, 0.45, 0.60, 0.70, 0.55]
        rng = np.random.default_rng(4)

        inputs = VGroup(*(token_box(w, color=BLUE_B, width=1.3) for w in words[:-1])).arrange(RIGHT, buff=0.75)
        inputs.move_to(2.3 * UP + 0.6 * RIGHT)
        targets = VGroup(*(token_box(w, color=GREEN_B, width=1.3) for w in words[1:]))
        for t, i in zip(targets, inputs):
            t.next_to(i, DOWN, buff=2.4)
        in_tag = label("input", 22, BLUE_B).next_to(inputs, LEFT, buff=0.4)
        tgt_tag = label("target\n(shifted by one)", 22, GREEN_B).next_to(targets, LEFT, buff=0.4)

        self.play(FadeIn(title))
        self.play(LaggedStartMap(FadeIn, inputs, lag_ratio=0.1), FadeIn(in_tag))
        self.play(LaggedStart(*(TransformFromCopy(inputs[i + 1], targets[i]) for i in range(4)), lag_ratio=0.1),
                  FadeIn(targets[4]), FadeIn(tgt_tag))

        charts = VGroup()
        p_labels = VGroup()
        loss_labels = VGroup()
        for i, p in enumerate(probs):
            others = rng.dirichlet(np.ones(4)) * (1 - p)
            dist = np.insert(others, 1, p)
            bars = VGroup(*(Rectangle(width=0.18, height=max(1.3 * v, 0.02)) for v in dist))
            bars.arrange(RIGHT, buff=0.04, aligned_edge=DOWN).set_stroke(width=0).set_fill(GREY_B, 1)
            bars[1].set_fill(GREEN_B)
            bars.next_to(inputs[i], DOWN, buff=0.35).align_to(inputs[i].get_bottom() + 1.85 * DOWN, DOWN)
            charts.add(bars)
            p_labels.add(Tex(f"p = {p:.2f}", font_size=26).next_to(targets[i], DOWN, buff=0.2))
            loss_labels.add(Tex(f"-\\log p = {-np.log(p):.2f}", font_size=26).next_to(p_labels[-1], DOWN, buff=0.15))

        for i in range(5):
            self.play(FadeIn(charts[i], lag_ratio=0.1), run_time=0.6)
            self.play(FadeIn(p_labels[i]), FadeIn(loss_labels[i]), run_time=0.5)

        loss_formula = Tex(
            R"\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N} \log P(x_{i+1} \mid x_1, \dots, x_i)"
            f" = {np.mean(-np.log(probs)):.2f}",
            font_size=34,
        ).to_edge(DOWN, buff=0.9)
        self.play(Write(loss_formula))
        note = caption("Cross-entropy rewards high probability on the true next token. Backprop + Adam then nudge every weight.", 22)
        self.play(FadeIn(note))
        self.play(LaggedStart(*(Indicate(c[1], color=GREEN_B) for c in charts), lag_ratio=0.1))
        self.wait(2)


class InferenceDecoding(InteractiveScene):
    """Logits → probabilities → greedy / top-k / top-p → append & repeat."""

    def construct(self):
        title = section_title("10 · Inference: choosing the next token")
        candidates = ["sat", "is", "was", "ran", "slept", "jumped", "the", "on"]
        probs = np.array([0.38, 0.22, 0.15, 0.09, 0.07, 0.04, 0.03, 0.02])

        prompt = VGroup(*(token_box(w, color=BLUE_B, width=1.1) for w in ["The", "cat"])).arrange(RIGHT, buff=0.15)
        prompt.move_to(4.8 * LEFT + 1.8 * UP)
        model = block("Transformer\n(N layers)", 2.2, 1.2, color=BLUE_C).move_to(4.8 * LEFT + 0.0 * UP)
        softmax_tex = Tex(R"P(w_i) = \frac{e^{\,\text{logit}_i}}{\sum_j e^{\,\text{logit}_j}}", font_size=30)
        softmax_tex.next_to(model, DOWN, buff=0.5)
        a1 = Arrow(prompt.get_bottom(), model.get_top(), buff=0.1)

        rows = VGroup()
        for w, p in zip(candidates, probs):
            name = label(w, 24, WHITE)
            bar = Rectangle(width=max(8 * p, 0.03), height=0.32).set_stroke(width=0).set_fill(GREY_B, 1)
            value = label(f"{p:.2f}", 20, GREY_B)
            rows.add(VGroup(name, bar, value))
        for row in rows:
            row[0].set_width(row[0].get_width())
        rows.arrange(DOWN, buff=0.14, aligned_edge=LEFT).move_to(1.6 * RIGHT + 0.3 * DOWN)
        for row in rows:
            row[0].align_to(rows, LEFT)
            row[1].next_to(rows.get_left() + 1.3 * RIGHT, RIGHT, buff=0).match_y(row[0])
            row[2].next_to(row[1], RIGHT, buff=0.15)
        a2 = Arrow(model.get_right(), rows.get_left(), buff=0.3)

        self.play(FadeIn(title), FadeIn(prompt))
        self.play(GrowArrow(a1), FadeIn(model))
        self.play(GrowArrow(a2), Write(softmax_tex))
        self.play(LaggedStart(*(
            AnimationGroup(FadeIn(r[0]), GrowFromEdge(r[1], LEFT), FadeIn(r[2])) for r in rows
        ), lag_ratio=0.08, run_time=2))
        self.wait()

        def reset():
            anims = []
            for r in rows:
                anims += [r[0].animate.set_opacity(1), r[1].animate.set_fill(GREY_B, 1), r[2].animate.set_opacity(1)]
            return anims

        # Greedy
        strategy = caption("Greedy: always take the most likely token  →  w = argmax P(w)")
        self.play(FadeIn(strategy), rows[0][1].animate.set_fill(GREEN_C))
        self.play(FlashAround(rows[0], color=GREEN_C))
        self.wait()

        # Top-k
        k = 3
        new = caption(f"Top-k (k = {k}): keep the {k} best, renormalize, then sample")
        renorm = probs[:k] / probs[:k].sum()
        renorm_labels = VGroup(*(
            label(f"→ {p:.2f}", 20, GREEN_B).next_to(rows[i][2], RIGHT, buff=0.2) for i, p in enumerate(renorm)
        ))
        self.play(*reset(), FadeTransform(strategy, new))
        strategy = new
        self.play(
            *(rows[i].animate.set_opacity(0.2) for i in range(k, len(rows))),
            *(rows[i][1].animate.set_fill(GREEN_C) for i in range(k)),
        )
        self.play(LaggedStartMap(FadeIn, renorm_labels, lag_ratio=0.2))
        self.wait()

        # Top-p
        p_thresh = 0.8
        cum = np.cumsum(probs)
        cutoff = int(np.searchsorted(cum, p_thresh) + 1)
        new = caption(f"Top-p (p = {p_thresh}): keep the smallest set whose probabilities add up to ≥ {p_thresh}")
        cum_labels = VGroup(*(
            label(f"Σ {cum[i]:.2f}", 20, YELLOW).next_to(rows[i][2], RIGHT, buff=0.2) for i in range(cutoff)
        ))
        self.play(*reset(), FadeOut(renorm_labels), FadeTransform(strategy, new))
        strategy = new
        for i in range(cutoff):
            self.play(rows[i][1].animate.set_fill(YELLOW_D), FadeIn(cum_labels[i]), run_time=0.4)
        self.play(*(rows[i].animate.set_opacity(0.2) for i in range(cutoff, len(rows))))
        self.wait()

        # Append and repeat
        new = caption("The chosen token is appended to the prompt and the model runs again —\nuntil <eos>, a max length, or a stop sequence.")
        chosen = token_box("sat", color=GREEN_B, width=1.1).next_to(prompt, RIGHT, buff=0.15)
        self.play(*reset(), FadeOut(cum_labels), FadeTransform(strategy, new))
        self.play(rows[0][1].animate.set_fill(GREEN_C))
        self.play(TransformFromCopy(rows[0][0], chosen[1]), FadeIn(chosen[0]))
        loop = CurvedArrow(rows.get_top() + 0.2 * UP, chosen.get_right() + 0.1 * RIGHT, angle=PI / 3).set_color(GREEN_B)
        self.play(ShowCreation(loop))
        self.wait(2)


class KVCache(InteractiveScene):
    """Reuse past keys and values instead of recomputing them every step."""

    def construct(self):
        title = section_title("11 · KV cache")
        n = 6
        cell = 0.42

        def make_panel(name, x):
            grid = VGroup(*(
                Square(cell).set_stroke(GREY_D, 1).set_fill(BLACK, 0)
                for _ in range(n * n)
            )).arrange_in_grid(n, n, buff=0.04)
            grid.move_to(x * RIGHT + 0.2 * DOWN)
            heading = label(name, 28).next_to(grid, UP, buff=0.6)
            steps = VGroup(*(label(f"step {t + 1}", 18, GREY_B).next_to(grid[t * n], LEFT, buff=0.15) for t in range(n)))
            toks = VGroup(*(label(f"t{j + 1}", 18, GREY_B).next_to(grid[j], UP, buff=0.1) for j in range(n)))
            counter = VGroup(label("K,V computed:", 22), Integer(0, font_size=28)).arrange(RIGHT)
            counter.next_to(grid, DOWN, buff=0.3)
            return VGroup(grid, heading, steps, toks, counter)

        left = make_panel("Without KV cache", -3.4)
        right = make_panel("With KV cache", 3.4)
        legend = VGroup(
            VGroup(Square(0.25).set_fill(YELLOW, 0.9).set_stroke(width=0), label("compute K, V", 20)).arrange(RIGHT),
            VGroup(Square(0.25).set_fill(BLUE_D, 0.9).set_stroke(width=0), label("read from cache", 20)).arrange(RIGHT),
        ).arrange(RIGHT, buff=0.6).next_to(title, DOWN, buff=0.2)

        self.play(FadeIn(title), FadeIn(left), FadeIn(right), FadeIn(legend))
        total_left = 0
        for t in range(n):
            row_l = [left[0][t * n + j] for j in range(t + 1)]
            row_r = [right[0][t * n + j] for j in range(t + 1)]
            total_left += t + 1
            self.play(
                *(sq.animate.set_fill(YELLOW, 0.9) for sq in row_l),
                *(sq.animate.set_fill(BLUE_D, 0.9) for sq in row_r[:-1]),
                row_r[-1].animate.set_fill(YELLOW, 0.9),
                left[4][1].animate.set_value(total_left),
                right[4][1].animate.set_value(t + 1),
                run_time=0.7,
            )
        self.wait()
        note = caption(
            "Past tokens' K and V never change, so compute them once and store them.\n"
            "Each step then only projects the new token: work per step stays small, memory grows linearly with length."
        )
        self.play(FadeIn(note))
        self.play(FlashAround(left[4], color=YELLOW), FlashAround(right[4], color=GREEN))
        self.wait(2)
