"""
IntenDiff — "Intent Makes the Difference: Intention Diffusion for Action Anticipation" (WACV 2027)

Short manimgl clips for a 4-minute oral talk. One scene per slide; each clip ends on a
still frame so the speaker can keep talking over it.

    IntenDiffTitle          title, authors
    TwoUncertainties        partial video → future; prior stochastic samples drift to other intentions
    SubIntentionHierarchy   G → sub-intentions I_0..I_T → actions, Eq. (1)
    IntentionDiffusion      G → noise → reverse chain with CATT(I, G) → S sub-intention trajectories, Eq. (3)(4)
    VLMAlignment            frames → VLM anchors μ_ℓ, time-wise contrastive alignment, Eq. (5)(8)
    IntentionSpace          S_G, anchor, residuals, tangent vs normal, γ-anchoring, Eq. (2)(6)(7)(9)
    ActionDiffusion         tokens → MLP → m̄_ℓ → causal attention → denoise future actions, Eq. (10)(11)
    SampleComparison        prior samples drift vs IntenDiff samples stay "making coffee" (Fig. 1c)
    MainResults             mean MoC over the 8 (α, β) settings, six benchmarks (Table 3)
    AblationLadder          component ablation (Table 4d) + label-free vs human labels (Table 5)
    IntenDiffRecap          whole pipeline

Frames in assets/ are cropped from Figure 1 of the paper.

Render one scene (low quality):
    manimgl videos/intendiff/intendiff_wacv.py IntentionSpace -w -l
Render everything in 1080p:
    manimgl videos/intendiff/intendiff_wacv.py -a -w --hd
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from manimlib import *

ASSETS = Path(__file__).resolve().parent / "assets"

# ---------------------------------------------------------------------------
# Palette (follows the paper's figures)
# ---------------------------------------------------------------------------
COFFEE = "#F48FB1"        # "making coffee" (pink in Fig. 1)
COFFEE_DEEP = "#EC6A9C"
COFFEE_LIGHT = "#F9D3E0"
PANCAKE = "#64B5F6"       # "making a pancake" (blue)
DISHES = "#FFD54F"        # "cleaning dishes" (yellow)
SUB = "#EF5350"           # sub-intentions (red)
SUB_DARK = "#3A1414"
G_COLOR = GREY_B          # global intention (grey)
VLM_COLOR = "#4F8EF7"     # VLM / language space (blue)
MANIFOLD = "#81C784"      # S_G
NORMAL = ORANGE           # off-manifold drift
NOISE_LO, NOISE_HI = "#202020", "#BDBDBD"
OBS_U = "#4DD0E1"         # observation-level uncertainty (cyan)
INT_U = "#FF8A65"         # intention-level uncertainty (warm orange)
TEXT_DARK = "#202020"

RNG = np.random.default_rng(7)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def label(text: str, font_size: int = 24, color=GREY_A, **kwargs) -> Text:
    return Text(text, font_size=font_size, fill_color=color, **kwargs)


def section_title(text: str) -> Text:
    return Text(text, font_size=40).to_edge(UP, buff=0.35)


def caption(text: str, font_size: int = 26, color=GREY_A) -> Text:
    return Text(text, font_size=font_size, fill_color=color).to_edge(DOWN, buff=0.35)


def block(text: str, width: float, height: float, color=WHITE, font_size=24, fill_opacity=0.15):
    rect = RoundedRectangle(width=width, height=height, corner_radius=0.12)
    rect.set_stroke(color, 2.5)
    rect.set_fill(color, fill_opacity)
    words = Text(text, font_size=font_size, fill_color=WHITE, alignment="CENTER")
    words.move_to(rect)
    return VGroup(rect, words)


def frame_img(i: int, height: float = 1.3) -> ImageMobject:
    img = ImageMobject(str(ASSETS / f"frame{i}.png"))
    img.set_height(height)
    return img


OBS_KEYS = (0, 1, 3)   # hands clasped, holding the cup, tearing the packet


def key_img(i: int, height: float = 1.3) -> ImageMobject:
    """Key frame i (0-3) of the intro clip, saved by make_clip.py from the generated video:
    hands clasped, holding the cup, reaching for the packet, tearing it. Falls back to Fig. 1."""
    path = ASSETS / "clip_keys" / f"key{i}.jpg"
    if not path.exists():
        return frame_img(min(i, 2), height)
    return ImageMobject(str(path)).set_height(height)


class VideoImage(ImageMobject):
    """An image that plays a frame sequence: swaps its texture each frame (textures are cached).
    Plays frames[first:end] in a loop, starting at frame `start`, once it is in the scene."""

    def __init__(self, paths, height: float, first: int = 0, end: int | None = None,
                 start: int | None = None, fps: int = 24, **kwargs):
        self.paths = [str(p) for p in paths]
        self.first = first
        self.end = len(self.paths) if end is None else end
        self.k = first if start is None else start
        self.fps = fps
        self.clock = (self.k - first) / fps
        super().__init__(self.paths[self.k], height=height, **kwargs)
        self.add_updater(lambda m, dt: m.tick(dt))

    def show_frame(self, k: int):
        if k == self.k:
            return
        self.k = k
        self.texture_paths = {"Texture": self.paths[k]}
        self.shader_wrapper = None
        for mob in (self, *self.get_ancestors()):
            mob._data_has_changed = True

    def tick(self, dt: float):
        self.clock += dt
        n = self.end - self.first
        self.show_frame(self.first + int(self.clock * self.fps) % n)


CLIP_FRAMES = sorted((ASSETS / "clip").glob("*.jpg"))
# (first, end, start) frame of the intro clip shown in each observed slot: the three slots loop
# consecutive stretches of the clip, starting on the still they replace (key frames 0, 1 and 3)
CLIP_SLOTS = [(0, 35, 1), (35, 78, 35), (80, 120, 119)]


def video_slot(slot: int, height: float = 1.3):
    """Observed slot 0-2 as a looping video (falls back to the still key frame)."""
    if len(CLIP_FRAMES) < 120:
        return key_img(OBS_KEYS[slot], height)
    first, end, start = CLIP_SLOTS[slot]
    return VideoImage(CLIP_FRAMES, height, first, end, start)


def segment_bar(segments, unit: float, height: float = 0.5, font_size: int = 18):
    """segments: list of (text, length_in_units, fill_color)."""
    group = VGroup()
    for text, length, color in segments:
        rect = Rectangle(width=length * unit, height=height)
        rect.set_fill(color, 1.0).set_stroke(BLACK, 1.5)
        words = Text(text, font_size=font_size, fill_color=TEXT_DARK)
        if words.get_width() > rect.get_width() - 0.1:
            words.set_width(rect.get_width() - 0.1)
        words.move_to(rect)
        group.add(VGroup(rect, words))
    group.arrange(RIGHT, buff=0)
    return group


def cmap(value: float, lo, hi):
    return interpolate_color(lo, hi, float(np.clip(value, 0, 1)))


def vec(values, lo, hi, cell: float = 0.22) -> VGroup:
    """A column vector drawn as stacked coloured squares."""
    col = VGroup(*(
        Square(cell).set_fill(cmap(v, lo, hi), 1).set_stroke(BLACK, 1)
        for v in values
    ))
    col.arrange(DOWN, buff=0)
    return col


def recolor(col: VGroup, values, lo, hi):
    return [sq.animate.set_fill(cmap(v, lo, hi), 1) for sq, v in zip(col, values)]


def math(tex: str, font_size: int = 36, **kwargs) -> Tex:
    return Tex(tex, font_size=font_size, **kwargs)


def tex_block(prefix: str, tex: str, width: float, height: float, color=WHITE, font_size=28, fill_opacity=0.12):
    """Rounded box holding a short text label followed by a TeX formula."""
    rect = RoundedRectangle(width=width, height=height, corner_radius=0.12)
    rect.set_stroke(color, 2.5).set_fill(color, fill_opacity)
    words = VGroup(Text(prefix, font_size=font_size - 4), math(tex, font_size)).arrange(RIGHT, buff=0.3)
    words.move_to(rect)
    return VGroup(rect, words)


# ---------------------------------------------------------------------------
# Shared toy data: one global intention, a time-evolving sub-intention sequence
# ---------------------------------------------------------------------------
D = 6                    # toy embedding size (cells per vector)
N_STEPS = 8              # ℓ = 0..T, toy T = 7
G_VALS = RNG.uniform(0.15, 0.95, D)
_drift = np.array([np.sin(0.7 * l + np.arange(D)) for l in range(N_STEPS)])
SUB_VALS = [np.clip(0.55 * G_VALS + 0.3 + 0.25 * _drift[l], 0, 1) for l in range(N_STEPS)]
NOISE_VALS = [RNG.uniform(0, 1, D) for _ in range(N_STEPS)]


# ===========================================================================
# 1. Title
# ===========================================================================
class IntenDiffTitle(InteractiveScene):
    def construct(self):
        title = Text("Intent Makes the Difference", font_size=64)
        sub = Text("Intention Diffusion for Action Anticipation", font_size=36, fill_color=GREY_A)
        name = Text("IntenDiff", font_size=40, fill_color=SUB)
        authors = Text("Seulgi Kim  ·  Mohit Prabhushankar  ·  Ghassan AlRegib", font_size=28)
        aff = Text("Georgia Institute of Technology      WACV 2027", font_size=24, fill_color=GREY_B)
        stack = VGroup(title, sub, name, authors, aff).arrange(DOWN, buff=0.35)
        name.shift(0.1 * DOWN)
        authors.shift(0.35 * DOWN)
        aff.shift(0.35 * DOWN)
        stack.move_to(0.6 * UP)

        # motif: sub-intentions evolving over time, anchored around the global intention G
        y = 2.75 * DOWN
        g_line = DashedLine(5 * LEFT + y, 5 * RIGHT + y, dash_length=0.1).set_stroke(G_COLOR, 2)
        g_tag = math("G", 26).set_color(G_COLOR).next_to(g_line, LEFT, buff=0.2)
        xs = np.linspace(-4.5, 4.5, 13)
        pts = [np.array([x, y[1] + 0.35 * np.sin(0.8 * x + 0.6), 0]) for x in xs]
        traj = VMobject().set_points_smoothly(pts).set_stroke(SUB, 2.5, opacity=0.7)
        dots = VGroup(*(
            Dot(p, radius=0.08, fill_color=interpolate_color(SUB_DARK, SUB, 0.45 + 0.55 * i / 12))
            for i, p in enumerate(pts)
        ))

        self.play(Write(title), run_time=1.5)
        self.play(FadeIn(sub, shift=0.2 * UP))
        self.play(FadeIn(name, scale=1.2))
        self.play(FadeIn(authors), FadeIn(aff))
        self.play(ShowCreation(g_line), FadeIn(g_tag))
        self.play(ShowCreation(traj), LaggedStartMap(GrowFromCenter, dots, lag_ratio=0.1), run_time=2)
        self.wait(2)


def gtd_board():
    """The closing layout of TwoUncertainties (shared so SubIntentionHierarchy starts from it):
    a video timeline (observed F | future A), the "making coffee" chip, and three GTD samples whose
    action sequences span the observation and the future."""
    from types import SimpleNamespace
    b = SimpleNamespace()
    fh = 1.4
    b.frames = Group(*(video_slot(i, fh) for i in range(3))).arrange(RIGHT, buff=0.06)
    b.unit = unit = (b.frames.get_width() + 0.06) / 6          # 6 units observed, 2 units future
    b.x_left = x_left = -6.6
    b.frames.move_to(np.array([x_left, 1.55, 0]), aligned_edge=LEFT)
    b.x_now = x_now = x_left + 6 * unit
    b.future = Rectangle(width=2 * unit - 0.06, height=fh).set_fill(GREY_E, 1).set_stroke(width=0)
    b.future.move_to(np.array([x_now + unit, 1.55, 0]))
    b.q = Text("?", font_size=56).move_to(b.future)
    b.obs_brace = Brace(b.frames, UP, buff=0.08)
    b.obs_lab = label("partial observation  F", 20).next_to(b.obs_brace, UP, buff=0.08)
    b.fut_lab = label("future  A", 20).next_to(b.future, UP, buff=0.3)
    b.divider = DashedLine(np.array([x_now, 2.5, 0]), np.array([x_now, -2.65, 0]), dash_length=0.08)
    b.divider.set_stroke(WHITE, 2)
    b.now_lab = label("now", 18, GREY_B).next_to(b.divider, UP, buff=0.06)

    words = Text("making coffee", font_size=28, fill_color=TEXT_DARK)
    chip = RoundedRectangle(width=words.get_width() + 0.5, height=0.65, corner_radius=0.12)
    chip.set_fill(COFFEE, 1).set_stroke(width=0)
    b.chip = VGroup(chip, words.move_to(chip)).move_to(np.array([4.4, 1.55, 0]))

    samples_spec = [
        [("Get a cup", 2, COFFEE_LIGHT), ("Get coffee", 3, COFFEE_LIGHT), ("Add water", 3, COFFEE)],
        [("Get coffee", 2, COFFEE_LIGHT), ("Add flour", 2, PANCAKE), ("Load dishwasher", 4, DISHES)],
        [("Get a cup", 2.5, COFFEE_LIGHT), ("Mix pancake ingredients", 5.5, PANCAKE)],
    ]
    off_goal = [[], [1, 2], [1]]  # actions that have nothing to do with making coffee
    bar_ys = [0.1, -1.0, -2.1]
    b.samples = []
    for i, segs in enumerate(samples_spec):
        s = SimpleNamespace()
        s.bar = segment_bar(segs, unit, 0.46, 17)
        s.bar.move_to(np.array([x_left, bar_ys[i], 0]), aligned_edge=LEFT)
        s.label = label(f"Sample {i + 1}", 18, GREY_B).next_to(s.bar, UP, buff=0.08).align_to(s.bar, LEFT)
        s.flags = {}
        for j in off_goal[i]:
            box = SurroundingRectangle(s.bar[j], buff=0.0).set_stroke(SUB, 5)
            tag = label("✗ not coffee", 17, SUB).next_to(s.bar[j], DOWN, buff=0.06)
            tag.add_background_rectangle(BLACK, opacity=1, buff=0.04)
            s.flags[j] = (box, tag)
        s.ok = not off_goal[i]
        s.mark = (label("✓", 30, GREEN_B) if s.ok else label("✗", 30, SUB)).next_to(s.bar, RIGHT, buff=0.25)
        b.samples.append(s)
    return b


# ===========================================================================
# 2. The problem: two uncertainties, prior samples drift
# ===========================================================================
class TwoUncertainties(InteractiveScene):
    @staticmethod
    def timeline(fh: float, font_size: int, div_below: float):
        """Observed frames F, the hidden future frame, a divider at 'now', and their labels."""
        frames = Group(*(video_slot(i, fh) for i in range(3))).arrange(RIGHT, buff=0.06)
        future = frame_img(3, fh).set_opacity(0.15)
        row = Group(frames, future).arrange(RIGHT, buff=0.06)
        q = Text("?", font_size=int(font_size * 3.2), fill_color=WHITE)
        divider = DashedLine(UP, DOWN, dash_length=0.08).set_stroke(WHITE, 2)
        obs_brace = Brace(frames, UP, buff=0.08)
        obs_lab = label("partial observation  F", font_size)
        fut_lab = label("future actions  A", font_size)

        def place():
            q.move_to(future)
            divider.become(DashedLine(future.get_corner(UL) + 0.1 * UP + 0.03 * LEFT,
                                      future.get_corner(DL) + div_below * DOWN + 0.03 * LEFT,
                                      dash_length=0.08).set_stroke(WHITE, 2))
            obs_brace.match_width(frames, stretch=True).next_to(frames, UP, buff=0.08)
            obs_lab.next_to(obs_brace, UP, buff=0.08)
            fut_lab.next_to(future, UP, buff=0.32)

        return row, frames, future, q, divider, obs_brace, obs_lab, fut_lab, place

    def construct(self):
        # --- a partial video plays, pauses at "now", and its frames become the observation F
        fh = 1.95
        row, frames, future, q, divider, obs_brace, obs_lab, fut_lab, place = self.timeline(fh, 26, 0.15)
        row.move_to(0.1 * DOWN)
        place()

        big_h = 4.3
        center = 0.45 * UP
        # synthesised clip from the Fig. 1 frames (see make_clip.py); its last frame is frame2 in full
        clip_files = sorted((ASSETS / "clip").glob("*.jpg"))
        clip_imgs = [ImageMobject(str(f)).set_height(big_h).move_to(center) for f in clip_files]
        n_clip = len(clip_imgs)
        clip_seconds = n_clip / 24
        screen = Rectangle(width=clip_imgs[0].get_width(), height=big_h).move_to(center)
        screen.set_stroke(GREY_C, 2)
        track_y = screen.get_bottom()[1] - 0.35
        x0, x1 = screen.get_left()[0], screen.get_right()[0]
        track = Line(np.array([x0, track_y, 0]), np.array([x1, track_y, 0])).set_stroke(GREY_D, 6)
        t = ValueTracker(0.0)  # position in the whole video; we stop at 0.75 ("now")
        player = Group(clip_imgs[0])

        def show_frame(m):
            k = min(int(t.get_value() / 0.75 * n_clip), n_clip - 1)
            if m.submobjects[0] is not clip_imgs[k]:
                m.set_submobjects([clip_imgs[k]])

        played = always_redraw(lambda: Line(
            np.array([x0, track_y, 0]), np.array([x0 + (x1 - x0) * max(t.get_value(), 1e-3), track_y, 0])
        ).set_stroke(SUB, 6))
        head = always_redraw(lambda: Dot(np.array([x0 + (x1 - x0) * t.get_value(), track_y, 0]),
                                         radius=0.09, fill_color=WHITE))
        play_icon = Triangle(fill_color=WHITE, fill_opacity=1, stroke_width=0).rotate(-PI / 2)
        play_icon.set_height(0.28).move_to(np.array([x0 - 0.4, track_y, 0]))
        pause_icon = VGroup(*(Rectangle(width=0.08, height=0.28).set_fill(WHITE, 1).set_stroke(width=0)
                              for _ in range(2))).arrange(RIGHT, buff=0.08).move_to(play_icon)

        self.play(FadeIn(player), ShowCreation(screen), FadeIn(track), FadeIn(play_icon), run_time=0.6)
        self.add(played, head)
        player.add_updater(show_frame)
        self.play(t.animate.set_value(0.75), rate_func=linear, run_time=clip_seconds)
        for m in (player, played, head):
            m.clear_updaters()
        # paused at "now": the rest of the video is the future
        now_mark = Line(UP, DOWN).set_height(0.4).move_to(head.get_center()).set_stroke(WHITE, 2)
        rest = Text("?", font_size=30).next_to(
            np.array([x0 + (x1 - x0) * 0.875, track_y, 0]), UP, buff=0.12)
        # the clip may come from a video generator with another aspect ratio: settle on the real frame 3
        last = key_img(OBS_KEYS[2], big_h).move_to(center)
        self.play(FadeTransform(play_icon, pause_icon), FadeIn(now_mark), FadeIn(rest), FadeIn(last))
        self.remove(player)
        self.wait(0.4)

        # the three key frames of what we saw slide into a timeline
        earlier = [key_img(i, big_h).move_to(center).set_opacity(0) for i in range(2)]
        self.add(*earlier, last)
        chrome = VGroup(screen, track, played, head, pause_icon, now_mark, rest)
        self.play(
            *(earlier[i].animate.set_height(fh).move_to(frames[i]).set_opacity(1) for i in range(2)),
            last.animate.set_height(fh).move_to(frames[2]),
            FadeOut(chrome),
            run_time=1.4,
        )
        self.remove(player, last, *earlier, chrome)
        self.add(frames)
        self.play(GrowFromCenter(obs_brace), FadeIn(obs_lab))
        self.play(FadeIn(future), Write(q), FadeIn(fut_lab), ShowCreation(divider))
        self.wait(0.6)

        intro = Group(row, q, divider, obs_brace, obs_lab, fut_lab)
        self.play(FadeOut(intro))

        # --- two kinds of uncertainty, side by side, each with its own example
        heads = VGroup()
        panels = []
        for x, num, name, question, color in [
            (-3.55, "①", "observation-level uncertainty", "\"What am I seeing?\"", OBS_U),
            (3.55, "②", "intention-level uncertainty", "\"Why is the person doing this?\"", INT_U),
        ]:
            h = Text(f"{num}  {name}", font_size=30, fill_color=color).move_to(np.array([x, 3.2, 0]))
            qq = Text(question, font_size=24, fill_color=WHITE, slant=ITALIC).next_to(h, DOWN, buff=0.2)
            heads.add(VGroup(h, qq))
            panels.append(x)
        mid_line = DashedLine(2.7 * UP, 1.15 * DOWN, dash_length=0.1).set_stroke(GREY_D, 2)

        img_h = 2.3
        y_img = 0.3

        # ① the evidence itself is unclear: noisy frame, several readings of it
        img1 = video_slot(2, img_h).move_to(np.array([panels[0] - 1.6, y_img, 0]))
        nx, ny = 22, 17
        px = img1.get_width() / nx
        py = img1.get_height() / ny
        noise = VGroup(*(
            Rectangle(width=px, height=py).set_stroke(width=0).set_fill(GREY_B, RNG.uniform(0, 0.8))
            .move_to(img1.get_corner(UL) + np.array([(i + 0.5) * px, -(j + 0.5) * py, 0]))
            for j in range(ny) for i in range(nx)
        ))
        readings = VGroup(*(
            Text(s, font_size=22, fill_color=GREY_A) for s in ["coffee packet?", "snack bag?", "sugar pouch?"]
        )).arrange(DOWN, buff=0.45, aligned_edge=LEFT)
        readings.move_to(np.array([panels[0] + 1.85, y_img, 0]))
        r_arrows = VGroup(*(
            Arrow(img1.get_right(), r.get_left(), buff=0.12, thickness=1.5).set_color(OBS_U)
            for r in readings
        ))

        # ② the evidence is clear, but the goal behind it is hidden
        img2 = video_slot(2, img_h).move_to(np.array([panels[1] - 1.6, y_img, 0]))
        chips = VGroup()
        for s, c in [("making coffee", COFFEE), ("cleaning dishes", DISHES), ("making a pancake", PANCAKE)]:
            words = Text(s, font_size=20, fill_color=TEXT_DARK)
            box = RoundedRectangle(width=words.get_width() + 0.35, height=0.5, corner_radius=0.1)
            box.set_fill(c, 1).set_stroke(width=0)
            chips.add(VGroup(box, words.move_to(box)))
        chips.arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to(np.array([panels[1] + 1.85, y_img, 0]))
        c_arrows = VGroup(*(
            Arrow(img2.get_right(), ch.get_left(), buff=0.12, thickness=1.5).set_color(INT_U)
            for ch in chips
        ))

        contrast = VGroup(
            Text("①  uncertainty in the frames", font_size=26, fill_color=OBS_U),
            Text("vs", font_size=26, fill_color=GREY_B),
            Text("②  uncertainty beyond the frames", font_size=26, fill_color=INT_U),
        ).arrange(RIGHT, buff=0.4).move_to(1.65 * DOWN)

        self.play(FadeIn(heads[0], shift=0.2 * DOWN))
        self.play(FadeIn(img1), FadeIn(noise, lag_ratio=0.002), run_time=1.2)
        for _ in range(3):
            self.play(*(sq.animate.set_fill(opacity=RNG.uniform(0, 0.8)) for sq in noise), run_time=0.3)
        self.play(LaggedStartMap(GrowArrow, r_arrows, lag_ratio=0.2),
                  LaggedStartMap(FadeIn, readings, shift=0.2 * RIGHT, lag_ratio=0.2))
        self.wait(0.8)

        self.play(ShowCreation(mid_line), FadeIn(heads[1], shift=0.2 * DOWN))
        self.play(FadeIn(img2))
        self.play(LaggedStartMap(GrowArrow, c_arrows, lag_ratio=0.2),
                  LaggedStartMap(FadeIn, chips, shift=0.2 * RIGHT, lag_ratio=0.2))
        self.wait(0.5)
        self.play(Write(contrast), run_time=1.5)
        self.wait(2)

        # --- prior stochastic diffusion (Fig. 1c), one sample at a time: each mixes steps from different goals
        panel_mobs = Group(heads, mid_line, img1, noise, readings, r_arrows,
                           img2, chips, c_arrows, contrast)
        self.play(FadeOut(panel_mobs))

        # one timeline: observed frames, then the unseen future; each GTD sample spans both
        b = gtd_board()
        self.play(FadeIn(b.frames), GrowFromCenter(b.obs_brace), FadeIn(b.obs_lab))
        self.play(FadeIn(b.future), FadeIn(b.q), FadeIn(b.fut_lab), ShowCreation(b.divider), FadeIn(b.now_lab))

        # what the observation tells us: this person is making coffee
        self.play(FadeIn(b.chip, shift=0.2 * LEFT))
        self.wait(1.0)

        for smp in b.samples:
            self.play(FadeIn(smp.label), run_time=0.4)
            for j, seg in enumerate(smp.bar):
                self.play(GrowFromEdge(seg, LEFT), run_time=0.45)
                if j in smp.flags:
                    box, tag = smp.flags[j]
                    self.play(ShowCreation(box), FadeIn(tag, shift=0.1 * UP), run_time=0.45)
            self.play(FadeIn(smp.mark, scale=1.3), run_time=0.4)
            self.wait(1.0)

        self.wait(3)


HIER_DX = 2.9   # SubIntentionHierarchy moves the timeline this far right


def hierarchy_parts(b):
    """The SubIntentionHierarchy diagram (top to bottom: F -> G -> sub-intentions -> A, then Eq. 1),
    positioned for the gtd_board `b` after its timeline is moved HIER_DX to the right (and before the
    final 0.75 UP shift). Shared so IntentionDiffusion can start from the same picture."""
    from types import SimpleNamespace
    h = SimpleNamespace()
    dx = HIER_DX * RIGHT
    x_now = b.x_now + HIER_DX
    h.divider = DashedLine(np.array([x_now, 2.45, 0]), np.array([x_now, 0.8, 0]), dash_length=0.08)
    h.divider.set_stroke(WHITE, 2)
    frames_box = Rectangle(width=b.frames.get_width(), height=b.frames.get_height()).move_to(b.frames.get_center() + dx)
    frame_x = [f.get_x() + HIER_DX for f in b.frames]
    future_x = [b.future.get_x() + HIER_DX - 0.45, b.future.get_x() + HIER_DX + 0.45]
    h.f_tag = math(r"\mathbf{F}", 28).next_to(frames_box, LEFT, buff=0.2)

    # F -> G
    h.g_box = block("G : \"making coffee\"", 3.6, 0.55, COFFEE, 24, 0.2)
    h.g_box.move_to(np.array([np.mean(frame_x), -0.05, 0]))
    h.g_tag = label("global intention", 20, COFFEE).next_to(h.g_box, LEFT, buff=0.25)
    h.f_brace = Brace(frames_box, DOWN, buff=0.06).set_color(COFFEE)
    h.infer = Arrow(h.f_brace.get_bottom(), h.g_box.get_top(), buff=0.04, thickness=3).set_color(COFFEE)

    # G -> sub-intentions
    node_y = -1.0
    phrases = ["possibly preparing\nto make coffee", "possibly will use\na coffee maker", "appears to be\nabout to pour it"]
    h.nodes, h.node_labels, h.texts = VGroup(), VGroup(), VGroup()
    for i, (x, p) in enumerate(zip(frame_x, phrases)):
        node = Circle(radius=0.26).set_fill(interpolate_color(SUB_DARK, SUB, 0.55 + 0.2 * i), 1).set_stroke(SUB, 2)
        node.move_to(np.array([x, node_y, 0]))
        h.nodes.add(node)
        h.node_labels.add(math(f"I_{i}", 26).move_to(node))
        h.texts.add(Text(p, font_size=16, fill_color=SUB, slant=ITALIC).next_to(node, DOWN, buff=0.1))
    h.fut_nodes = VGroup(*(
        DashedVMobject(Circle(radius=0.26).set_stroke(SUB, 2), num_dashes=14).move_to(np.array([x, node_y, 0]))
        for x in future_x
    ))
    h.fut_labels = VGroup(math(r"\cdots", 26).move_to(h.fut_nodes[0]), math("I_T", 26).move_to(h.fut_nodes[1]))
    h.g_links = VGroup(*(
        Arrow(h.g_box.get_bottom(), n.get_top(), buff=0.06, thickness=2).set_color(GREY_C)
        for n in [*h.nodes, *h.fut_nodes]
    ))
    h.sub_tag = label("sub-intentions", 20, SUB).next_to(h.nodes, LEFT, buff=0.35)

    # sub-intentions -> A
    segs = [("Get a cup", 2, COFFEE_LIGHT), ("Get coffee", 3, COFFEE_LIGHT), ("Add water", 3, COFFEE)]
    h.bar = segment_bar(segs, b.unit, 0.46, 17)
    h.bar.move_to(np.array([b.x_left + HIER_DX, -2.35, 0]), aligned_edge=LEFT)
    h.a_tag = math(r"A", 28).next_to(h.bar, LEFT, buff=0.2)
    h.a_links = VGroup(*(
        Arrow(n.get_bottom(), np.array([n.get_x(), h.bar.get_top()[1], 0]), buff=0.06, thickness=2).set_color(SUB)
        for n in h.fut_nodes
    ))
    words = Text("making coffee", font_size=20, fill_color=TEXT_DARK)
    chip = RoundedRectangle(width=words.get_width() + 0.35, height=0.5, corner_radius=0.1)
    chip.set_fill(COFFEE, 1).set_stroke(width=0)
    h.chip = VGroup(chip, words.move_to(chip))
    h.to_chip = Arrow(LEFT, RIGHT, thickness=1.5).set_color(COFFEE)
    h.to_chip.put_start_and_end_on(h.bar.get_right() + 0.15 * RIGHT, h.bar.get_right() + 0.85 * RIGHT)
    h.chip.next_to(h.to_chip, RIGHT, buff=0.1)

    # Eq. (1), in its final place
    lhs = math(r"p(A_{t+1:T}\mid \mathbf{F}, G)\;=\;\int", 34)
    f1 = math(r"p(A_{t+1:T}\mid \mathbf{F}, I_{0:T})", 34).set_color(COFFEE)
    f2 = math(r"p(I_{0:T}\mid \mathbf{F}, G)", 34).set_color(SUB)
    dI = math(r"dI_{0:T}", 34)
    h.eq = VGroup(lhs, f1, f2, dI).arrange(RIGHT, buff=0.15).move_to(2.75 * DOWN)
    h.b1 = Brace(f1, DOWN, buff=0.08).set_color(COFFEE)
    h.b2 = Brace(f2, DOWN, buff=0.08).set_color(SUB)
    h.t1 = label("Action Diffusion", 22, COFFEE).next_to(h.b1, DOWN, buff=0.08)
    h.t2 = label("Intention Diffusion", 22, SUB).next_to(h.b2, DOWN, buff=0.08)
    return h


def hierarchy_diagram(b, h):
    return Group(b.frames, b.future, h.divider, b.now_lab, h.f_tag, h.f_brace, h.infer, h.g_box, h.g_tag,
                 h.g_links, h.sub_tag, h.nodes, h.node_labels, h.texts, h.fut_nodes, h.fut_labels,
                 h.bar, h.a_tag, h.a_links, h.to_chip, h.chip)


# ===========================================================================
# 3. Sub-intentions: the hierarchy and Eq. (1)
# ===========================================================================
class SubIntentionHierarchy(InteractiveScene):
    def construct(self):
        # --- start exactly where TwoUncertainties ends
        b = gtd_board()
        h = hierarchy_parts(b)
        sample_mobs = VGroup()
        for smp in b.samples:
            sample_mobs.add(smp.bar, smp.label, smp.mark)
            for box, tag in smp.flags.values():
                sample_mobs.add(box, tag)
        self.add(b.frames, b.future, b.q, b.obs_brace, b.obs_lab, b.fut_lab, b.divider, b.now_lab, b.chip, sample_mobs)
        self.wait(0.5)

        why = Text("Why don't we model the intention?", font_size=36, t2c={"the intention": SUB})
        why.to_edge(UP, buff=0.3)
        boxes = VGroup(*(box for smp in b.samples for box, _ in smp.flags.values()))
        self.play(FadeIn(why, shift=0.2 * DOWN))
        self.play(LaggedStart(*(Indicate(bx, color=SUB, scale_factor=1.05) for bx in boxes), lag_ratio=0.2))
        self.wait(0.8)

        # --- top to bottom: frames F (the input) -> global intention G -> sub-intentions per frame -> actions
        dx = HIER_DX * RIGHT
        title = section_title("Intentions evolve over time: sub-intentions")
        self.play(
            FadeOut(sample_mobs), FadeOut(b.obs_brace), FadeOut(b.obs_lab), FadeOut(b.fut_lab), FadeOut(b.q),
            FadeTransform(why, title),
            run_time=1.0,
        )
        self.play(
            b.frames.animate.shift(dx), b.future.animate.shift(dx),
            Transform(b.divider, h.divider), b.now_lab.animate.shift(dx).set_y(2.6),
            FadeIn(h.f_tag),
            run_time=1.2,
        )
        self.remove(b.divider)
        self.add(h.divider)

        # 1) from the frames we infer the global intention
        self.play(GrowFromCenter(h.f_brace))
        self.play(GrowArrow(h.infer), FadeTransform(b.chip, h.g_box), FadeIn(h.g_tag), run_time=1.2)

        # 2) under G, one sub-intention per time step
        self.play(LaggedStartMap(GrowArrow, h.g_links, lag_ratio=0.1), FadeIn(h.sub_tag), run_time=2.0)
        self.wait(2.0)
        for i in range(3):
            # slow: the narration reads each sub-intention aloud
            self.play(GrowFromCenter(h.nodes[i]), Write(h.node_labels[i]), FadeIn(h.texts[i], shift=0.1 * DOWN), run_time=1.2)
            self.wait(1.1)
        self.play(ShowCreation(h.fut_nodes), FadeIn(h.fut_labels))

        # 3) actions predicted from the sub-intentions stay with the goal
        self.play(LaggedStartMap(GrowArrow, h.a_links), FadeIn(h.a_tag),
                  LaggedStart(*(GrowFromEdge(s, LEFT) for s in h.bar), lag_ratio=0.6), run_time=1.5)
        self.play(GrowArrow(h.to_chip), FadeIn(h.chip, shift=0.2 * RIGHT))
        self.wait()

        # --- Eq. (1): make room at the bottom
        self.play(FadeOut(title), hierarchy_diagram(b, h).animate.shift(0.75 * UP), run_time=1.0)
        self.play(Write(h.eq), run_time=2)
        self.play(GrowFromCenter(h.b2), FadeIn(h.t2), run_time=1.5)
        self.wait(1.5)
        self.play(GrowFromCenter(h.b1), FadeIn(h.t1), run_time=1.5)
        self.wait(4)


# ===========================================================================
# 4. Intention Diffusion
# ===========================================================================
class IntentionDiffusion(InteractiveScene):
    def construct(self):
        # --- start exactly where SubIntentionHierarchy ends
        b = gtd_board()
        h = hierarchy_parts(b)
        b.frames.shift(HIER_DX * RIGHT)
        b.future.shift(HIER_DX * RIGHT)
        b.now_lab.shift(HIER_DX * RIGHT).set_y(2.6)
        diagram = hierarchy_diagram(b, h).shift(0.75 * UP)
        eq_all = VGroup(h.eq, h.b1, h.b2, h.t1, h.t2)
        self.add(diagram, eq_all)
        self.wait(0.5)

        # the right-hand factor of Eq. (1) is this stage ...
        f2_box = SurroundingRectangle(VGroup(h.eq[2], h.b2, h.t2), buff=0.1).set_stroke(SUB, 3)
        others = VGroup(h.eq[0], h.eq[1], h.eq[3], h.b1, h.t1)
        self.play(ShowCreation(f2_box), others.animate.set_opacity(0.3))
        # ... and in the picture it is the step G -> sub-intentions
        stage = Group(h.g_box, h.g_tag, h.g_links, h.sub_tag, h.nodes, h.node_labels, h.texts, h.fut_nodes, h.fut_labels)
        rest = Group(*(m for m in diagram if m not in stage))
        stage_box = SurroundingRectangle(Group(h.g_box, h.g_tag, h.nodes, h.texts, h.fut_nodes), buff=0.15)
        stage_box.set_stroke(SUB, 3)
        self.play(rest.animate.set_opacity(0.2), ShowCreation(stage_box), run_time=1.2)
        self.wait(1.2)

        # --- zoom into the stage: the factor becomes the title, G goes to CLIP, the I's become vectors
        title = VGroup(
            Text("Intention Diffusion", font_size=40, fill_color=SUB),
            math(r"p(I_{0:T}\mid \mathbf{F}, G)", 38).set_color(SUB),
        ).arrange(RIGHT, buff=0.4).to_edge(UP, buff=0.35)

        g_small = block("G : \"making coffee\"", 2.7, 0.55, COFFEE, 20, 0.2)
        clip = block("CLIP", 1.6, 0.7, G_COLOR, 24)
        g_vec = vec(G_VALS, "#2a2a2a", "#E0E0E0", 0.26)
        g_lab = math("G", 32).next_to(g_vec, UP, buff=0.12)
        left = VGroup(g_small, clip, VGroup(g_lab, g_vec)).arrange(DOWN, buff=0.4)
        left.move_to(5.25 * LEFT + 0.35 * UP)
        arr1 = Arrow(g_small.get_bottom(), clip.get_top(), buff=0.06, thickness=2)
        arr2 = Arrow(clip.get_bottom(), g_lab.get_top(), buff=0.06, thickness=2)

        cols = VGroup(*(vec(SUB_VALS[i], SUB_DARK, SUB, 0.26) for i in range(N_STEPS)))
        cols.arrange(RIGHT, buff=0.42).move_to(1.1 * RIGHT + 0.05 * UP)
        ell = VGroup(*(math(rf"\ell={i}" if i < N_STEPS - 1 else r"\ell=T", 20).next_to(c, DOWN, buff=0.15)
                       for i, c in enumerate(cols)))
        seq_lab = math(r"I^{(\tau)}_{0:T}", 34).next_to(cols, RIGHT, buff=0.3)

        self.play(
            TransformFromCopy(h.eq[2], title[1]), FadeIn(title[0]),
            FadeOut(rest), FadeOut(eq_all), FadeOut(f2_box), FadeOut(stage_box),
            FadeOut(VGroup(h.g_tag, h.g_links, h.sub_tag, h.texts)),
            Transform(h.g_box, g_small),
            FadeTransform(VGroup(h.nodes, h.node_labels, h.fut_nodes, h.fut_labels), cols),
            run_time=1.6,
        )
        self.play(FadeIn(ell), FadeIn(seq_lab))

        # global intention G from CLIP
        self.play(GrowArrow(arr1), FadeIn(clip))
        self.play(GrowArrow(arr2), FadeIn(g_lab), FadeIn(g_vec, shift=0.2 * DOWN))
        self.wait(3.0)  # narration: "we have no sub-intention labels, so ..."

        tau = ValueTracker(0)
        tau_num = Integer(0, font_size=30)
        tau_lab = VGroup(math(r"\tau =", 30), tau_num).arrange(RIGHT, buff=0.12)
        tau_lab.next_to(cols, DOWN, buff=0.75)
        tau_num.add_updater(lambda m: m.set_value(int(round(tau.get_value()))))

        # no sub-intention labels: the forward process starts from the clean global intention G
        targets = [vec(G_VALS, "#2a2a2a", "#E0E0E0", 0.26).move_to(c) for c in cols]
        self.play(LaggedStart(*(TransformFromCopy(g_vec, t) for t in targets), lag_ratio=0.12),
                  LaggedStart(*(FadeOut(c, scale=0.8) for c in cols), lag_ratio=0.12),
                  FadeIn(tau_lab), run_time=2.0)
        for c in cols:
            for sq, v in zip(c, G_VALS):
                sq.set_fill(cmap(v, "#2a2a2a", "#E0E0E0"), 1)
        self.remove(*targets)
        self.add(cols)

        # forward: noise up to τ = T_d
        t_d = 50
        fwd_note = label("forward: add Gaussian noise", 22, GREY_B).next_to(cols, UP, buff=0.35)
        self.play(FadeIn(fwd_note))
        self.play(
            *(a for c, n in zip(cols, NOISE_VALS) for a in recolor(c, n, NOISE_LO, NOISE_HI)),
            tau.animate.set_value(t_d), run_time=2,
        )
        tau_end = math(r"I^{(T_d)}\sim\mathcal{N}(0,\mathbf{I})", 26).next_to(tau_lab, RIGHT, buff=0.5)
        self.play(FadeIn(tau_end))
        self.wait(0.5)

        # reverse: denoiser conditioned on G via causal attention
        den = tex_block("denoiser", r"p_\theta\big(I^{(\tau-1)}\mid I^{(\tau)},\mathbf{F},\mathrm{CATT}(I^{(\tau)},G)\big)", 7.8, 0.8, SUB, 28)
        den.next_to(cols, UP, buff=0.35)
        g_in = Arrow(g_vec.get_right(), den.get_left(), buff=0.12, thickness=2.5).set_color(G_COLOR)
        self.play(FadeOut(fwd_note), FadeIn(den), GrowArrow(g_in), FadeOut(tau_end))

        n_show = 5
        for k in range(1, n_show + 1):
            a = k / n_show
            ab = a ** 1.5
            frame_vals = [ab * s + (1 - ab) * n for s, n in zip(SUB_VALS, NOISE_VALS)]
            anims = []
            for c, v in zip(cols, frame_vals):
                for sq, x, xn in zip(c, v, [ab] * D):
                    anims.append(sq.animate.set_fill(
                        interpolate_color(cmap(x, NOISE_LO, NOISE_HI), cmap(x, SUB_DARK, SUB), ab), 1))
            self.play(*anims, tau.animate.set_value(round(t_d * (1 - a))),
                      Indicate(den[0], scale_factor=1.02, color=SUB), run_time=0.9)
        done = math(r"I^{(0)}_{0:T}", 34).set_color(SUB).move_to(seq_lab)
        self.play(Transform(seq_lab, done))

        # S stochastic samples
        ghosts = intention_ghosts(cols)
        s_lab = math(r"\{I^{(0,s)}_{0:T}\}_{s=1}^{S}", 28).set_color(SUB)
        s_lab.next_to(cols, DOWN, buff=0.75).shift(3 * RIGHT)
        self.play(*(FadeIn(g, shift=0.13 * (UP + RIGHT)) for g in ghosts[::-1]), FadeIn(s_lab))
        self.wait(2.0)  # narration: "we repeat this S times"
        for g in ghosts:
            self.bring_to_back(g)

        loss = math(r"\mathcal{L}_{\mathrm{global}}=\frac{1}{T}\sum_{\ell=0}^{T}\Big(1-\cos\big(I^{(\tau)}_{\ell},\,G\big)\Big)", 32)
        loss.to_edge(DOWN, buff=0.3)
        self.play(Write(loss))
        self.wait(3)


# ===========================================================================
# 5. VLM alignment
# ===========================================================================
class VLMAlignment(InteractiveScene):
    def construct(self):
        title = section_title("Grounding sub-intentions in language")
        self.play(FadeIn(title))

        n = 4
        fh = 0.95
        frames = Group(*(key_img(i, fh) for i in range(n))).arrange(RIGHT, buff=0.45)
        frames.move_to(2.15 * UP + 3.0 * LEFT)
        vlm = block("VLM  (Qwen-VL, DoRA fine-tuned)", frames.get_width(), 0.6, VLM_COLOR, 22, 0.15)
        vlm.next_to(frames, DOWN, buff=0.35)
        f_arrows = VGroup(*(Arrow(f.get_bottom(), np.array([f.get_x(), vlm.get_top()[1], 0]), buff=0.03, thickness=2) for f in frames))

        mu_vals = [np.clip(0.3 + 0.6 * RNG.uniform(0, 1, 5), 0, 1) for _ in range(n)]
        mus = VGroup(*(vec(v, "#0d1b3a", VLM_COLOR, 0.2) for v in mu_vals))
        for m, f in zip(mus, frames):
            m.match_x(f)
        mus.next_to(vlm, DOWN, buff=0.4)
        mu_arrows = VGroup(*(Arrow(np.array([m.get_x(), vlm.get_bottom()[1], 0]), m.get_top(), buff=0.03, thickness=2) for m in mus))
        mu_tags = VGroup(*(math(rf"\mu_{i}", 26).set_color(VLM_COLOR).next_to(m, RIGHT, buff=0.1) for i, m in enumerate(mus)))
        mu_def = math(r"\mu_\ell=\frac{g_T(T_\ell)}{\lVert g_T(T_\ell)\rVert}", 30).set_color(VLM_COLOR)
        mu_def.next_to(vlm, RIGHT, buff=0.6).shift(0.2 * DOWN)
        mu_note = label("VLM anchor at time ℓ\n(last hidden state, projected)", 18, GREY_B).next_to(mu_def, DOWN, buff=0.15)

        self.play(LaggedStartMap(FadeIn, frames, lag_ratio=0.15))
        self.play(LaggedStartMap(GrowArrow, f_arrows, lag_ratio=0.1), FadeIn(vlm))
        self.play(LaggedStartMap(GrowArrow, mu_arrows, lag_ratio=0.1),
                  LaggedStartMap(FadeIn, mus, lag_ratio=0.1), FadeIn(mu_tags))
        self.play(Write(mu_def), FadeIn(mu_note))

        # sub-intentions from Intention Diffusion
        i_vals = [np.clip(v + RNG.normal(0, 0.12, 5), 0, 1) for v in mu_vals]
        ihats = VGroup(*(vec(v, SUB_DARK, SUB, 0.2) for v in i_vals))
        for ih, m in zip(ihats, mus):
            ih.match_x(m)
        ihats.next_to(mus, DOWN, buff=0.75)
        i_tags = VGroup(*(math(rf"\hat I_{i}", 26).set_color(SUB).next_to(h, RIGHT, buff=0.1) for i, h in enumerate(ihats)))
        src = label("from Intention Diffusion", 18, SUB).next_to(ihats, DOWN, buff=0.15)
        i_def = math(r"\hat I_\ell=\frac{g_I(I^{(0)}_\ell)}{\lVert g_I(I^{(0)}_\ell)\rVert}", 30).set_color(SUB)
        i_def.next_to(mu_def, DOWN, buff=1.0).align_to(mu_def, LEFT)
        self.play(LaggedStartMap(FadeIn, ihats, shift=0.2 * UP, lag_ratio=0.1), FadeIn(i_tags), FadeIn(src),
                  Write(i_def))
        self.wait(0.5)

        # time-wise contrastive similarity matrix
        left_part = Group(frames, f_arrows, vlm, mu_arrows)
        self.play(FadeOut(left_part), FadeOut(mu_note), FadeOut(src),
                  VGroup(mu_def, i_def).animate.arrange(RIGHT, buff=0.8).move_to(np.array([-1.3, 1.9, 0]), aligned_edge=LEFT))
        cell = 0.7
        grid = VGroup(*(
            Square(cell).set_stroke(GREY_D, 1).set_fill(GREY_E, 1) for _ in range(n * n)
        )).arrange_in_grid(n, n, buff=0)
        grid.move_to(4.3 * LEFT + 0.3 * DOWN)
        col_heads = VGroup(*(math(rf"\mu_{u}", 28).set_color(VLM_COLOR).next_to(grid[u], UP, buff=0.15) for u in range(n)))
        row_heads = VGroup(*(math(rf"\hat I_{l}", 28).set_color(SUB).next_to(grid[l * n], LEFT, buff=0.15) for l in range(n)))
        self.play(
            *(ReplacementTransform(VGroup(m, t), h) for m, t, h in zip(mus, mu_tags, col_heads)),
            *(ReplacementTransform(VGroup(i, t), h) for i, t, h in zip(ihats, i_tags, row_heads)),
            FadeIn(grid), run_time=1.5,
        )
        sims = np.array([[0.95 if l == u else 0.1 + 0.15 * RNG.uniform() for u in range(n)] for l in range(n)])
        self.play(*(
            grid[l * n + u].animate.set_fill(interpolate_color(GREY_E, YELLOW, sims[l, u]), 1)
            for l in range(n) for u in range(n)
        ), run_time=1.2)
        diag = VGroup(*(grid[l * n + l] for l in range(n)))
        pull = label("same time ℓ: pull together", 20, YELLOW).next_to(grid, DOWN, buff=0.25).align_to(grid, LEFT)
        push = label("other times: push apart", 20, GREY_B).next_to(pull, DOWN, buff=0.1).align_to(pull, LEFT)
        self.play(LaggedStart(*(FlashAround(d, color=YELLOW) for d in diag), lag_ratio=0.2), FadeIn(pull))
        self.play(FadeIn(push))

        l_vlm = math(
            r"\mathcal{L}_{\mathrm{vlm}}=-\frac{1}{T}\sum_{\ell=0}^{T}\log"
            r"\frac{\exp(\cos(\hat I_\ell,\mu_\ell)/\kappa)}{\sum_{u=0}^{T}\exp(\cos(\hat I_\ell,\mu_u)/\kappa)}", 30)
        l_vlm.move_to(np.array([-1.3, 0.1, 0]), aligned_edge=LEFT)
        self.play(Write(l_vlm), run_time=1.5)

        l_int = math(r"\mathcal{L}_{\mathrm{intent}}=\lambda_{\mathrm{global}}\mathcal{L}_{\mathrm{global}}+\lambda_{\mathrm{vlm}}\mathcal{L}_{\mathrm{vlm}}", 30)
        l_int.next_to(l_vlm, DOWN, buff=0.6).align_to(l_vlm, LEFT).shift(0.12 * RIGHT)
        box = SurroundingRectangle(l_int, buff=0.12).set_stroke(SUB, 2)
        self.play(FadeIn(l_int), ShowCreation(box))

        decoded = Text("decoded (visualization only):  \"…possibly preparing to make coffee\"",
                       font_size=20, fill_color=GREY_A, slant=ITALIC).to_edge(DOWN, buff=0.3)
        self.play(FadeIn(decoded, shift=0.1 * UP))
        self.wait(3)


def intention_diffusion_final():
    """The closing picture of IntentionDiffusion, rebuilt statically (same layout and colours)."""
    from types import SimpleNamespace
    d = SimpleNamespace()
    d.title = VGroup(
        Text("Intention Diffusion", font_size=40, fill_color=SUB),
        math(r"p(I_{0:T}\mid \mathbf{F}, G)", 38).set_color(SUB),
    ).arrange(RIGHT, buff=0.4).to_edge(UP, buff=0.35)
    d.g_small = block("G : \"making coffee\"", 2.7, 0.55, COFFEE, 20, 0.2)
    d.clip = block("CLIP", 1.6, 0.7, G_COLOR, 24)
    d.g_vec = vec(G_VALS, "#2a2a2a", "#E0E0E0", 0.26)
    d.g_lab = math("G", 32).next_to(d.g_vec, UP, buff=0.12)
    left = VGroup(d.g_small, d.clip, VGroup(d.g_lab, d.g_vec)).arrange(DOWN, buff=0.4)
    left.move_to(5.25 * LEFT + 0.35 * UP)
    d.arr1 = Arrow(d.g_small.get_bottom(), d.clip.get_top(), buff=0.06, thickness=2)
    d.arr2 = Arrow(d.clip.get_bottom(), d.g_lab.get_top(), buff=0.06, thickness=2)
    d.cols = VGroup(*(vec(SUB_VALS[i], SUB_DARK, SUB, 0.26) for i in range(N_STEPS)))
    d.cols.arrange(RIGHT, buff=0.42).move_to(1.1 * RIGHT + 0.05 * UP)
    d.ell = VGroup(*(math(rf"\ell={i}" if i < N_STEPS - 1 else r"\ell=T", 20).next_to(c, DOWN, buff=0.15)
                     for i, c in enumerate(d.cols)))
    d.seq_lab = math(r"I^{(0)}_{0:T}", 34).set_color(SUB).move_to(math(r"I^{(\tau)}_{0:T}", 34).next_to(d.cols, RIGHT, buff=0.3))
    d.tau_lab = VGroup(math(r"\tau =", 30), Integer(0, font_size=30)).arrange(RIGHT, buff=0.12)
    d.tau_lab.next_to(d.cols, DOWN, buff=0.75)
    d.den = tex_block("denoiser", r"p_\theta\big(I^{(\tau-1)}\mid I^{(\tau)},\mathbf{F},\mathrm{CATT}(I^{(\tau)},G)\big)", 7.8, 0.8, SUB, 28)
    d.den.next_to(d.cols, UP, buff=0.35)
    d.g_in = Arrow(d.g_vec.get_right(), d.den.get_left(), buff=0.12, thickness=2.5).set_color(G_COLOR)
    d.ghosts = intention_ghosts(d.cols)
    d.s_lab = math(r"\{I^{(0,s)}_{0:T}\}_{s=1}^{S}", 28).set_color(SUB)
    d.s_lab.next_to(d.cols, DOWN, buff=0.75).shift(3 * RIGHT)
    d.loss = math(r"\mathcal{L}_{\mathrm{global}}=\frac{1}{T}\sum_{\ell=0}^{T}\Big(1-\cos\big(I^{(\tau)}_{\ell},\,G\big)\Big)", 32)
    d.loss.to_edge(DOWN, buff=0.3)
    return d


def intention_ghosts(cols):
    """Two faded extra samples behind the final sub-intention sequence (fixed seed)."""
    rng = np.random.default_rng(5)
    ghosts = VGroup()
    for s in range(1, 3):
        g = cols.copy()
        for c, base in zip(g, SUB_VALS):
            jitter = np.clip(base + rng.normal(0, 0.18, D), 0, 1)
            for sq, x in zip(c, jitter):
                sq.set_fill(cmap(x, SUB_DARK, SUB), 1)
        g.shift(s * 0.13 * (UP + RIGHT)).set_opacity(0.55 - 0.15 * s)
        ghosts.add(g)
    return ghosts


class VLMAlignmentLinked(InteractiveScene):
    """Alternative VLMAlignment that continues from the last frame of IntentionDiffusion."""

    def construct(self):
        # --- start exactly where IntentionDiffusion ends
        d = intention_diffusion_final()
        self.add(d.ghosts, d.title, d.g_small, d.clip, d.g_vec, d.g_lab, d.arr1, d.arr2, d.cols, d.ell,
                 d.seq_lab, d.tau_lab, d.den, d.g_in, d.s_lab, d.loss)
        self.wait(0.5)

        # layout of the alignment picture
        n = 4
        fh = 0.95
        frames = Group(*(key_img(i, fh) for i in range(n))).arrange(RIGHT, buff=0.45)
        frames.move_to(2.15 * UP + 3.0 * LEFT)
        vlm = block("VLM  (Qwen-VL, DoRA fine-tuned)", frames.get_width(), 0.6, VLM_COLOR, 22, 0.15)
        vlm.next_to(frames, DOWN, buff=0.35)
        f_arrows = VGroup(*(Arrow(f.get_bottom(), np.array([f.get_x(), vlm.get_top()[1], 0]), buff=0.03, thickness=2) for f in frames))
        rng = np.random.default_rng(9)
        mu_vals = [np.clip(0.3 + 0.6 * rng.uniform(0, 1, 5), 0, 1) for _ in range(n)]
        mus = VGroup(*(vec(v, "#0d1b3a", VLM_COLOR, 0.2) for v in mu_vals))
        for m, f in zip(mus, frames):
            m.match_x(f)
        mus.next_to(vlm, DOWN, buff=0.4)
        mu_arrows = VGroup(*(Arrow(np.array([m.get_x(), vlm.get_bottom()[1], 0]), m.get_top(), buff=0.03, thickness=2) for m in mus))
        mu_tags = VGroup(*(math(rf"\mu_{i}", 26).set_color(VLM_COLOR).next_to(m, RIGHT, buff=0.1) for i, m in enumerate(mus)))
        mu_def = math(r"\mu_\ell=\frac{g_T(T_\ell)}{\lVert g_T(T_\ell)\rVert}", 30).set_color(VLM_COLOR)
        mu_def.next_to(vlm, RIGHT, buff=0.6).shift(0.2 * DOWN)

        i_vals = [np.clip(v + rng.normal(0, 0.12, 5), 0, 1) for v in mu_vals]
        ihats = VGroup(*(vec(v, SUB_DARK, SUB, 0.2) for v in i_vals))
        for ih, m in zip(ihats, mus):
            ih.match_x(m)
        ihats.next_to(mus, DOWN, buff=0.75)
        i_tags = VGroup(*(math(rf"\hat I_{i}", 26).set_color(SUB).next_to(h, RIGHT, buff=0.1) for i, h in enumerate(ihats)))
        i_def = math(r"\hat I_\ell=\frac{g_I(I^{(0)}_\ell)}{\lVert g_I(I^{(0)}_\ell)\rVert}", 30).set_color(SUB)
        i_def.next_to(mu_def, DOWN, buff=1.0).align_to(mu_def, LEFT)

        # --- the sampled sub-intentions are only vectors: what do they mean?
        title = section_title("Grounding sub-intentions in language")
        loss_small = d.loss.copy().scale(0.6).to_corner(DR, buff=0.3)
        self.play(
            FadeOut(VGroup(d.ghosts, d.g_small, d.clip, d.g_vec, d.g_lab, d.arr1, d.arr2, d.ell, d.tau_lab,
                           d.den, d.g_in, d.s_lab)),
            FadeTransform(d.title, title),
            Transform(d.loss, loss_small),
            run_time=1.2,
        )
        # the sub-intention vectors move down and become the per-step embeddings Î_ℓ
        self.play(
            FadeTransform(d.cols, ihats), FadeTransform(d.seq_lab, i_tags),
            run_time=1.4,
        )
        self.play(Write(i_def))
        self.wait(0.3)

        # each time step's frame goes through the VLM to a language anchor μ_ℓ
        self.play(LaggedStartMap(FadeIn, frames, lag_ratio=0.15))
        self.play(LaggedStartMap(GrowArrow, f_arrows, lag_ratio=0.1), FadeIn(vlm))
        self.play(LaggedStartMap(GrowArrow, mu_arrows, lag_ratio=0.1),
                  LaggedStartMap(FadeIn, mus, lag_ratio=0.1), FadeIn(mu_tags))
        self.play(Write(mu_def))
        self.wait(0.5)

        # time-wise contrastive similarity matrix
        left_part = Group(frames, f_arrows, vlm, mu_arrows)
        self.play(FadeOut(left_part),
                  VGroup(mu_def, i_def).animate.arrange(RIGHT, buff=0.8).move_to(np.array([-1.3, 1.9, 0]), aligned_edge=LEFT))
        cell = 0.7
        grid = VGroup(*(
            Square(cell).set_stroke(GREY_D, 1).set_fill(GREY_E, 1) for _ in range(n * n)
        )).arrange_in_grid(n, n, buff=0)
        grid.move_to(4.3 * LEFT + 0.3 * DOWN)
        col_heads = VGroup(*(math(rf"\mu_{u}", 28).set_color(VLM_COLOR).next_to(grid[u], UP, buff=0.15) for u in range(n)))
        row_heads = VGroup(*(math(rf"\hat I_{l}", 28).set_color(SUB).next_to(grid[l * n], LEFT, buff=0.15) for l in range(n)))
        self.play(
            *(ReplacementTransform(VGroup(m, t), hd) for m, t, hd in zip(mus, mu_tags, col_heads)),
            *(ReplacementTransform(VGroup(i, t), hd) for i, t, hd in zip(ihats, i_tags, row_heads)),
            FadeIn(grid), run_time=1.5,
        )
        sims = np.array([[0.95 if l == u else 0.1 + 0.15 * rng.uniform() for u in range(n)] for l in range(n)])
        self.play(*(
            grid[l * n + u].animate.set_fill(interpolate_color(GREY_E, YELLOW, sims[l, u]), 1)
            for l in range(n) for u in range(n)
        ), run_time=1.2)
        diag = VGroup(*(grid[l * n + l] for l in range(n)))
        self.play(LaggedStart(*(FlashAround(dg, color=YELLOW) for dg in diag), lag_ratio=0.2))

        l_vlm = math(
            r"\mathcal{L}_{\mathrm{vlm}}=-\frac{1}{T}\sum_{\ell=0}^{T}\log"
            r"\frac{\exp(\cos(\hat I_\ell,\mu_\ell)/\kappa)}{\sum_{u=0}^{T}\exp(\cos(\hat I_\ell,\mu_u)/\kappa)}", 30)
        l_vlm.move_to(np.array([-1.3, 0.1, 0]), aligned_edge=LEFT)
        self.play(Write(l_vlm), run_time=1.5)

        # L_global (from Intention Diffusion) and L_vlm together
        l_int = math(r"\mathcal{L}_{\mathrm{intent}}=\lambda_{\mathrm{global}}\mathcal{L}_{\mathrm{global}}+\lambda_{\mathrm{vlm}}\mathcal{L}_{\mathrm{vlm}}", 30)
        l_int.next_to(l_vlm, DOWN, buff=0.6).align_to(l_vlm, LEFT).shift(0.12 * RIGHT)
        box = SurroundingRectangle(l_int, buff=0.12).set_stroke(SUB, 2)
        self.play(ReplacementTransform(d.loss, l_int), ShowCreation(box), run_time=1.5)
        self.wait(3)


# ===========================================================================
# 6. The geometry: S_G, intention-level uncertainty, γ-anchoring
# ===========================================================================
class IntentionSpace(InteractiveScene):
    def construct(self):
        title = section_title("Intention-level uncertainty, geometrically")
        self.play(FadeIn(title))

        x0, y0 = -3.5, -0.6
        k = 0.09

        def surf(t: float) -> np.ndarray:
            return np.array([x0 + t, y0 - k * t * t, 0.0])

        ts = np.linspace(-3.4, 3.4, 60)
        band_top = [surf(t) + 0.32 * UP for t in ts]
        band_bot = [surf(t) + 0.32 * DOWN for t in ts[::-1]]
        band = Polygon(*band_top, *band_bot).set_fill(MANIFOLD, 0.14).set_stroke(width=0)
        curve = VMobject().set_points_smoothly([surf(t) for t in ts]).set_stroke(MANIFOLD, 4)
        sg_lab = math(r"\mathcal{S}_G", 36).set_color(MANIFOLD).next_to(surf(3.4), UP, buff=0.25)
        sg_note = label("intention-consistent space\n(\"making coffee\")", 18, MANIFOLD).next_to(sg_lab, DOWN, buff=0.55).shift(0.3 * RIGHT)

        mu = surf(0)
        mu_dot = Dot(mu, radius=0.1, fill_color=VLM_COLOR)
        mu_lab = math(r"\mu_\ell", 30).set_color(VLM_COLOR).next_to(mu_dot, DOWN, buff=0.15)

        self.play(FadeIn(band), ShowCreation(curve), Write(sg_lab), FadeIn(sg_note))
        self.play(GrowFromCenter(mu_dot), Write(mu_lab))

        # samples Î_ℓ^(s): four on S_G, two drifting off it
        offs = [(-2.1, None), (-1.0, None), (1.2, None), (2.3, None), (1.5, 1.75), (-1.6, -1.55)]
        pts = []
        for dx, dy in offs:
            if dy is None:
                p = surf(dx) + RNG.normal(0, 0.06) * UP
            else:
                p = mu + np.array([dx, dy, 0])
            pts.append(p)
        pts = np.array(pts)
        on = [0, 1, 2, 3]
        off = [4, 5]

        samples = VGroup(*(Dot(p, radius=0.085, fill_color=SUB) for p in pts))
        s_lab = math(r"\hat I^{(s)}_\ell", 28).set_color(SUB).next_to(samples[2], UP, buff=0.12)
        resid = VGroup(*(
            Arrow(mu, p, buff=0.08, thickness=1.6).set_color(interpolate_color(SUB, WHITE, 0.3)) for p in pts
        ))
        r_lab = math(r"r^{(s)}_\ell=\hat I^{(s)}_\ell-\mu_\ell", 28).move_to(np.array([0.9, 2.3, 0]), aligned_edge=LEFT)
        self.play(LaggedStartMap(GrowFromCenter, samples, lag_ratio=0.12), FadeIn(s_lab))
        self.play(LaggedStartMap(GrowArrow, resid, lag_ratio=0.1), Write(r_lab))

        # tangent subspace Π_ℓ, and the split of one drifting residual
        tangent = DashedLine(mu + 3.6 * LEFT, mu + 3.6 * RIGHT, dash_length=0.12).set_stroke(GREY_A, 2)
        t_lab = math(r"\Pi_\ell", 28).next_to(tangent.get_end(), UP, buff=0.1)
        self.play(ShowCreation(tangent), FadeIn(t_lab))

        p = pts[4]
        tan_part = Arrow(mu, np.array([p[0], mu[1], 0]), buff=0, thickness=3).set_color(MANIFOLD)
        nor_part = Arrow(np.array([p[0], mu[1], 0]), p, buff=0, thickness=3).set_color(NORMAL)
        tan_note = label("tangential:\nconsistent variation", 18, MANIFOLD).next_to(tan_part, UP, buff=0.15).shift(0.1 * LEFT)
        nor_note = label("normal: drift\noff the intention", 18, NORMAL).next_to(nor_part, RIGHT, buff=0.15)
        self.play(resid[4].animate.set_opacity(0.25), GrowArrow(tan_part), FadeIn(tan_note), FadeOut(s_lab))
        self.play(GrowArrow(nor_part), FadeIn(nor_note))

        eq2 = math(r"\mathcal{U}_\ell=\mathbb{E}_s\Big[\big\lVert\Pi_\ell\Pi_\ell^{\top}r^{(s)}_\ell\big\rVert_2^2\Big]", 32)
        eq2.next_to(r_lab, DOWN, buff=0.4).align_to(r_lab, LEFT)
        eq2_note = label("intention-level uncertainty:\nspread along S_G", 18, GREY_B).next_to(eq2, DOWN, buff=0.12).align_to(eq2, LEFT)
        self.play(Write(eq2), FadeIn(eq2_note))
        self.wait()

        # γ-anchored conditioning tokens
        self.play(FadeOut(VGroup(tan_part, nor_part, tan_note, nor_note, eq2_note)),
                  resid[4].animate.set_opacity(1))
        gamma = ValueTracker(0.0)

        def token_pos(i):
            g = gamma.get_value()
            return mu + (1 - g) * (pts[i] - mu)

        tokens = VGroup(*(
            always_redraw(lambda i=i: Dot(token_pos(i), radius=0.085, fill_color=SUB))
            for i in range(len(pts))
        ))
        new_resid = VGroup(*(
            always_redraw(lambda i=i: Arrow(mu, token_pos(i), buff=0.08, thickness=1.6)
                          .set_color(interpolate_color(SUB, WHITE, 0.3)))
            for i in range(len(pts))
        ))
        ghosts = samples.copy().set_fill(opacity=0.3)
        self.add(ghosts)
        self.remove(samples, resid)
        self.add(new_resid, tokens)

        eq6 = math(r"m^{(s)}_\ell=\gamma\,\mu_\ell+(1-\gamma)\,\hat I^{(s)}_\ell", 32)
        eq6.next_to(eq2, DOWN, buff=0.55).align_to(eq2, LEFT)
        g_row = VGroup(math(r"\gamma=", 30), DecimalNumber(0, num_decimal_places=2, font_size=30))
        g_row.arrange(RIGHT, buff=0.1).next_to(eq6, DOWN, buff=0.3).align_to(eq6, LEFT)
        g_row[1].add_updater(lambda m: m.set_value(gamma.get_value()))
        g_note = label("(learnable anchoring strength)", 18, GREY_B).next_to(g_row, RIGHT, buff=0.25)
        eq7 = math(r"\mathcal{U}^m_\ell=(1-\gamma)^2\,\mathcal{U}_\ell", 32)
        eq7.next_to(g_row, DOWN, buff=0.35).align_to(eq6, LEFT)
        m_lab = math(r"m^{(s)}_\ell", 28).set_color(SUB)
        m_lab.add_updater(lambda m: m.next_to(token_pos(3), UP, buff=0.15))

        self.play(Write(eq6), FadeIn(g_row), FadeIn(g_note), FadeIn(m_lab))
        self.play(gamma.animate.set_value(0.45), run_time=3)
        self.play(Write(eq7))
        self.wait()

        # the normal component of each token → down-weighted later
        def normal_arrow(i):
            q = token_pos(i)
            return Arrow(np.array([q[0], surf(q[0] - x0)[1], 0]), q, buff=0, thickness=2.5).set_color(NORMAL)

        norms = VGroup(*(normal_arrow(i) for i in off))
        eq9 = math(r"(m^{(s)}_\ell-\mu_\ell)_\perp=(1-\gamma)\big(r^{(s)}_\ell-\Pi_\ell\Pi_\ell^\top r^{(s)}_\ell\big)", 28)
        eq9.set_color(NORMAL).to_edge(DOWN, buff=0.35).shift(2.3 * RIGHT)
        eq9_note = label("off-S_G drift  →  lower attention weight in Action Diffusion", 20, NORMAL)
        eq9_note.next_to(eq9, UP, buff=0.15).align_to(eq9, RIGHT)
        self.play(LaggedStartMap(GrowArrow, norms), FadeIn(eq9_note), Write(eq9))
        self.wait(3)


def vlm_linked_final():
    """The closing picture of VLMAlignmentLinked, rebuilt statically (same rng draws, same layout)."""
    from types import SimpleNamespace
    v = SimpleNamespace()
    n = 4
    rng = np.random.default_rng(9)
    [rng.uniform(0, 1, 5) for _ in range(n)]       # mu_vals
    [rng.normal(0, 0.12, 5) for _ in range(n)]     # i_vals
    v.title = section_title("Grounding sub-intentions in language")
    v.mu_def = math(r"\mu_\ell=\frac{g_T(T_\ell)}{\lVert g_T(T_\ell)\rVert}", 30).set_color(VLM_COLOR)
    v.i_def = math(r"\hat I_\ell=\frac{g_I(I^{(0)}_\ell)}{\lVert g_I(I^{(0)}_\ell)\rVert}", 30).set_color(SUB)
    VGroup(v.mu_def, v.i_def).arrange(RIGHT, buff=0.8).move_to(np.array([-1.3, 1.9, 0]), aligned_edge=LEFT)
    cell = 0.7
    v.grid = VGroup(*(
        Square(cell).set_stroke(GREY_D, 1).set_fill(GREY_E, 1) for _ in range(n * n)
    )).arrange_in_grid(n, n, buff=0)
    v.grid.move_to(4.3 * LEFT + 0.3 * DOWN)
    v.col_heads = VGroup(*(math(rf"\mu_{u}", 28).set_color(VLM_COLOR).next_to(v.grid[u], UP, buff=0.15) for u in range(n)))
    v.row_heads = VGroup(*(math(rf"\hat I_{l}", 28).set_color(SUB).next_to(v.grid[l * n], LEFT, buff=0.15) for l in range(n)))
    sims = np.array([[0.95 if l == u else 0.1 + 0.15 * rng.uniform() for u in range(n)] for l in range(n)])
    for l in range(n):
        for u in range(n):
            v.grid[l * n + u].set_fill(interpolate_color(GREY_E, YELLOW, sims[l, u]), 1)
    v.l_vlm = math(
        r"\mathcal{L}_{\mathrm{vlm}}=-\frac{1}{T}\sum_{\ell=0}^{T}\log"
        r"\frac{\exp(\cos(\hat I_\ell,\mu_\ell)/\kappa)}{\sum_{u=0}^{T}\exp(\cos(\hat I_\ell,\mu_u)/\kappa)}", 30)
    v.l_vlm.move_to(np.array([-1.3, 0.1, 0]), aligned_edge=LEFT)
    v.l_int = math(r"\mathcal{L}_{\mathrm{intent}}=\lambda_{\mathrm{global}}\mathcal{L}_{\mathrm{global}}+\lambda_{\mathrm{vlm}}\mathcal{L}_{\mathrm{vlm}}", 30)
    v.l_int.next_to(v.l_vlm, DOWN, buff=0.6).align_to(v.l_vlm, LEFT).shift(0.12 * RIGHT)
    v.box = SurroundingRectangle(v.l_int, buff=0.12).set_stroke(SUB, 2)
    return v


def space_geom():
    """Static geometry shared by IntentionSpaceLinked and ActionDiffusionLinked."""
    from types import SimpleNamespace
    g = SimpleNamespace()
    x0, y0, k = -3.5, -0.6, 0.09

    def surf(t: float) -> np.ndarray:
        return np.array([x0 + t, y0 - k * t * t, 0.0])

    g.x0, g.surf = x0, surf
    ts = np.linspace(-3.4, 3.4, 60)
    band_top = [surf(t) + 0.32 * UP for t in ts]
    band_bot = [surf(t) + 0.32 * DOWN for t in ts[::-1]]
    g.band = Polygon(*band_top, *band_bot).set_fill(MANIFOLD, 0.14).set_stroke(width=0)
    g.curve = VMobject().set_points_smoothly([surf(t) for t in ts]).set_stroke(MANIFOLD, 4)
    g.sg_lab = math(r"\mathcal{S}_G", 36).set_color(MANIFOLD).next_to(surf(3.4), UP, buff=0.25)
    g.sg_note = label("intention-consistent space\n(\"making coffee\")", 18, MANIFOLD).next_to(g.sg_lab, DOWN, buff=0.55).shift(0.3 * RIGHT)

    g.mu = surf(0)
    g.mu_dot = Dot(g.mu, radius=0.1, fill_color=VLM_COLOR)
    g.mu_lab = math(r"\mu_\ell", 30).set_color(VLM_COLOR).next_to(g.mu_dot, DOWN, buff=0.15)

    # samples Î_ℓ^(s): four on S_G, two drifting off it
    rng = np.random.default_rng(13)
    offs = [(-2.1, None), (-1.0, None), (1.2, None), (2.3, None), (1.5, 1.75), (-1.6, -1.55)]
    pts = []
    for dx, dy in offs:
        if dy is None:
            pts.append(surf(dx) + rng.normal(0, 0.06) * UP)
        else:
            pts.append(g.mu + np.array([dx, dy, 0]))
    g.pts = np.array(pts)
    g.on, g.off = [0, 1, 2, 3], [4, 5]

    g.r_lab = math(r"r^{(s)}_\ell=\hat I^{(s)}_\ell-\mu_\ell", 28).move_to(np.array([0.9, 2.3, 0]), aligned_edge=LEFT)
    g.tangent = DashedLine(g.mu + 3.6 * LEFT, g.mu + 3.6 * RIGHT, dash_length=0.12).set_stroke(GREY_A, 2)
    g.t_lab = math(r"\Pi_\ell", 28).next_to(g.tangent.get_end(), UP, buff=0.1)

    g.eq2 = math(r"\mathcal{U}_\ell=\mathbb{E}_s\Big[\big\lVert\Pi_\ell\Pi_\ell^{\top}r^{(s)}_\ell\big\rVert_2^2\Big]", 32)
    g.eq2.next_to(g.r_lab, DOWN, buff=0.4).align_to(g.r_lab, LEFT)
    g.eq2_note = label("intention-level uncertainty", 28, GREY_A).next_to(g.eq2, DOWN, buff=0.15).align_to(g.eq2, LEFT)
    g.eq6 = math(r"m^{(s)}_\ell=\gamma\,\mu_\ell+(1-\gamma)\,\hat I^{(s)}_\ell", 32)
    g.eq6.next_to(g.eq2_note, DOWN, buff=0.4).align_to(g.eq2, LEFT)
    g.g_row = VGroup(math(r"\gamma=", 30), DecimalNumber(0, num_decimal_places=2, font_size=30))
    g.g_row.arrange(RIGHT, buff=0.1).next_to(g.eq6, DOWN, buff=0.3).align_to(g.eq6, LEFT)
    g.eq7 = math(r"\mathbb{E}_s\Big[\big\lVert\Pi_\ell\Pi_\ell^{\top}(m^{(s)}_\ell-\mu_\ell)\big\rVert_2^2\Big]=(1-\gamma)^2\,\mathcal{U}_\ell", 32)
    g.eq7.next_to(g.g_row, DOWN, buff=0.35).align_to(g.eq6, LEFT)
    g.eq9 = math(r"(m^{(s)}_\ell-\mu_\ell)_\perp=(1-\gamma)\big(r^{(s)}_\ell-\Pi_\ell\Pi_\ell^\top r^{(s)}_\ell\big)", 28)
    g.eq9.set_color(NORMAL).to_edge(DOWN, buff=0.35).shift(2.3 * RIGHT)
    return g


SPACE_GAMMA = 1.0


def space_link(g):
    """Arrows into Eq. 7: U_ℓ -> its U_ℓ term, γ (token anchoring) -> its (1-γ)² term; plus a short phrase."""
    u_term = g.eq7.select_parts(r"\mathcal{U}_\ell")[-1]
    g_term = g.eq7.select_parts(r"(1-\gamma)^2")[0]

    def arc(start, end, angle, color):
        a = ArcBetweenPoints(start, end, angle=angle).set_stroke(color, 3)
        a.add_tip(width=0.16, length=0.16)
        a.tip.set_fill(color, 1).set_stroke(width=0)
        return a

    a1 = arc(np.array([g.eq2.get_right()[0] + 0.15, g.eq2.get_y(), 0]),
             u_term.get_right() + 0.18 * RIGHT, -PI * 0.8, GREY_A)
    a2 = arc(g.g_row.get_right() + 0.12 * RIGHT,
             g_term.get_top() + 0.1 * UP, -PI * 0.2, SUB)
    phrase = label("uncertainty carried by the tokens", 24, GREY_A)
    phrase.next_to(g.eq7, DOWN, buff=0.18).align_to(g.eq7, LEFT)
    return VGroup(a1, a2), phrase


def space_token(g, i, gamma):
    return g.mu + (1 - gamma) * (g.pts[i] - g.mu)


def space_resid(g, q):
    v = q - g.mu
    L = np.linalg.norm(v)
    color = interpolate_color(SUB, WHITE, 0.3)
    if L < 0.3:  # token (almost) on the anchor: keep a valid but invisible arrow
        d = v / L if L > 1e-6 else RIGHT
        return Arrow(g.mu, g.mu + 0.3 * d, buff=0, thickness=1.6).set_color(color).set_opacity(0)
    return Arrow(g.mu, q, buff=0.08, thickness=1.6).set_color(color)


def space_normal(g, q):
    return Arrow(np.array([q[0], g.surf(q[0] - g.x0)[1], 0]), q, buff=0, thickness=2.5).set_color(NORMAL)


def intention_space_final():
    """The closing picture of IntentionSpaceLinked, rebuilt statically."""
    g = space_geom()
    g.title = section_title("Intention-level uncertainty")
    g.ghosts = VGroup(*(Dot(p, radius=0.085, fill_color=SUB) for p in g.pts)).set_fill(opacity=0.3)
    qs = [space_token(g, i, SPACE_GAMMA) for i in range(len(g.pts))]
    g.tokens = VGroup(*(Dot(q, radius=0.085, fill_color=SUB) for q in qs))
    g.resid = VGroup(*(space_resid(g, q) for q in qs))
    g.m_lab = math(r"m^{(s)}_\ell", 28).set_color(SUB).next_to(qs[3], UP, buff=0.15)
    g.g_row[1].set_value(SPACE_GAMMA)
    g.link_arrows, g.link_phrase = space_link(g)
    g.everything = VGroup(
        g.eq7, g.link_arrows, g.link_phrase,
        g.title, g.band, g.curve, g.sg_lab, g.sg_note, g.tangent, g.t_lab, g.ghosts, g.resid,
        g.mu_dot, g.mu_lab, g.tokens, g.m_lab,
        g.r_lab, g.eq2, g.eq2_note, g.eq6, g.g_row,
    )
    return g


class IntentionSpaceLinked(InteractiveScene):
    """Alternative IntentionSpace that continues from the last frame of VLMAlignmentLinked."""

    def construct(self):
        # --- start exactly where VLMAlignmentLinked ends
        v = vlm_linked_final()
        self.add(v.title, v.mu_def, v.i_def, v.grid, v.col_heads, v.row_heads, v.l_vlm, v.l_int, v.box)
        self.wait(0.5)

        # one diagonal cell: the sub-intention Î_ℓ is pulled toward its own anchor μ_ℓ
        ell_i = 1
        cell = v.grid[ell_i * 4 + ell_i]
        cell_box = SurroundingRectangle(cell, buff=0.02).set_stroke(WHITE, 4)
        self.play(ShowCreation(cell_box),
                  v.col_heads[ell_i].animate.scale(1.3), v.row_heads[ell_i].animate.scale(1.3))
        self.wait(0.6)

        title = section_title("Intention-level uncertainty")
        keep = VGroup(v.col_heads[ell_i], v.row_heads[ell_i])
        drop = VGroup(v.mu_def, v.i_def, v.grid, v.l_vlm, v.l_int, v.box, cell_box,
                      *(m for m in [*v.col_heads, *v.row_heads] if m not in keep))
        self.play(FadeOut(drop), FadeTransform(v.title, title), run_time=1.0)

        g = space_geom()
        band, curve, mu, pts = g.band, g.curve, g.mu, g.pts
        self.play(ReplacementTransform(v.col_heads[ell_i], g.mu_lab), GrowFromCenter(g.mu_dot), run_time=1.2)
        self.play(FadeIn(band), ShowCreation(curve), Write(g.sg_lab), FadeIn(g.sg_note))

        samples = VGroup(*(Dot(p, radius=0.085, fill_color=SUB) for p in pts))
        s_lab = math(r"\hat I^{(s)}_\ell", 28).set_color(SUB).next_to(samples[2], UP, buff=0.12)
        resid = VGroup(*(space_resid(g, p) for p in pts))
        self.play(LaggedStart(*(TransformFromCopy(v.row_heads[ell_i], dot) for dot in samples), lag_ratio=0.12),
                  ReplacementTransform(v.row_heads[ell_i], s_lab), run_time=1.6)
        self.play(LaggedStartMap(GrowArrow, resid, lag_ratio=0.1), Write(g.r_lab))

        # tangent subspace Π_ℓ, and the split of one drifting residual
        self.play(ShowCreation(g.tangent), FadeIn(g.t_lab))
        self.wait(3.0)  # narration: the intention-consistent space

        p = pts[4]
        foot = np.array([p[0], mu[1], 0])
        tan_part = Arrow(mu, foot, buff=0, thickness=3).set_color(MANIFOLD)
        nor_part = Arrow(foot, p, buff=0, thickness=3).set_color(NORMAL)
        # right-angle mark between Π_ℓ and the normal part
        sq = 0.24
        right_angle = VMobject().set_points_as_corners(
            [foot + sq * LEFT, foot + sq * (LEFT + UP), foot + sq * UP]
        ).set_stroke(WHITE, 3)
        flash_resid = VGroup(*(resid[i] for i in g.on))
        self.play(resid[4].animate.set_opacity(0.25), GrowArrow(tan_part), FadeOut(s_lab), run_time=1.0)
        # tangential = consistent variation: S_G and the on-manifold residuals blink once
        self.play(
            band.animate(rate_func=there_and_back).set_fill(MANIFOLD, 0.5),
            curve.animate(rate_func=there_and_back).set_stroke(WHITE, 8),
            flash_resid.animate(rate_func=there_and_back).set_color(WHITE).set_stroke(width=6),
            run_time=0.8,
        )
        self.wait(2.0)  # narration: tangential = consistent variation
        self.play(GrowArrow(nor_part))
        self.play(ShowCreation(right_angle), run_time=0.6)
        self.wait(2.0)  # narration: normal = intention drift

        self.play(Write(g.eq2), FadeIn(g.eq2_note))
        self.wait(2.0)  # narration: intention-level uncertainty

        # γ-anchored conditioning tokens
        self.play(FadeOut(VGroup(tan_part, nor_part, right_angle)), resid[4].animate.set_opacity(1))
        gamma = ValueTracker(0.0)
        tokens = VGroup(*(
            always_redraw(lambda i=i: Dot(space_token(g, i, gamma.get_value()), radius=0.085, fill_color=SUB))
            for i in range(len(pts))
        ))
        new_resid = VGroup(*(
            always_redraw(lambda i=i: space_resid(g, space_token(g, i, gamma.get_value())))
            for i in range(len(pts))
        ))
        ghosts = samples.copy().set_fill(opacity=0.3)
        self.add(ghosts)
        self.remove(samples, resid)
        self.add(new_resid, tokens)

        g.g_row[1].add_updater(lambda m: m.set_value(gamma.get_value()))
        m_lab = math(r"m^{(s)}_\ell", 28).set_color(SUB)
        m_lab.add_updater(lambda m: m.next_to(space_token(g, 3, gamma.get_value()), UP, buff=0.15))

        self.play(Write(g.eq6), FadeIn(g.g_row), FadeIn(m_lab))
        self.play(gamma.animate.set_value(SPACE_GAMMA), run_time=5)
        self.wait(1)

        # how this connects back: the tokens' uncertainty is the anchored U_ℓ
        link_arrows, link_phrase = space_link(g)
        self.play(Write(g.eq7), LaggedStartMap(ShowCreation, link_arrows, lag_ratio=0.3), run_time=1.2)
        self.play(FadeIn(link_phrase, shift=0.1 * UP), run_time=0.5)
        self.wait(1.5)


# ===========================================================================
# 7. Action Diffusion with uncertainty-aware conditioning
# ===========================================================================
class ActionDiffusion(InteractiveScene):
    def construct(self):
        title = section_title("② Action Diffusion with uncertainty-aware conditioning")
        title[:1].set_color(COFFEE)
        self.play(FadeIn(title))

        n = 10           # time steps ℓ
        n_obs = 6
        cell = 0.62
        x_left = -3.8

        # tokens m_ℓ^(s): S per time step
        S = 3
        stacks = VGroup()
        for l in range(n):
            st = VGroup(*(
                Square(0.17).set_fill(interpolate_color(SUB_DARK, SUB, RNG.uniform(0.45, 1)), 1).set_stroke(BLACK, 1)
                for _ in range(S)
            )).arrange(DOWN, buff=0.03)
            stacks.add(st)
        stacks.arrange(RIGHT, buff=cell - 0.17).move_to(np.array([x_left + (n - 1) * cell / 2, 1.75, 0]))
        stacks_lab = math(r"\{m^{(s)}_\ell\}_{s=1}^{S}", 26).set_color(SUB).next_to(stacks, LEFT, buff=0.35)

        mbar = VGroup(*(Square(0.26).set_fill(SUB, 0.9).set_stroke(BLACK, 1) for _ in range(n)))
        for mb, st in zip(mbar, stacks):
            mb.match_x(st)
        mbar.set_y(0.72)
        mlp_arrows = VGroup(*(Arrow(st.get_bottom(), mb.get_top(), buff=0.05, thickness=1.5) for st, mb in zip(stacks, mbar)))
        mlp_lab = label("MLP", 18, GREY_B).next_to(mlp_arrows, LEFT, buff=0.35)
        mbar_lab = math(r"\bar m_\ell", 28).set_color(SUB).next_to(mbar, LEFT, buff=0.35)

        self.play(LaggedStartMap(FadeIn, stacks, lag_ratio=0.05), FadeIn(stacks_lab))
        self.play(LaggedStartMap(GrowArrow, mlp_arrows, lag_ratio=0.04), FadeIn(mlp_lab),
                  LaggedStartMap(FadeIn, mbar, lag_ratio=0.04), FadeIn(mbar_lab))

        # action timeline: observed + noisy future
        timeline = VGroup(*(Rectangle(width=cell, height=0.5).set_stroke(width=0) for _ in range(n))).arrange(RIGHT, buff=0)
        timeline.move_to(np.array([x_left + (n - 1) * cell / 2, -1.6, 0]))
        obs_colors = [COFFEE_LIGHT] * 3 + [COFFEE_LIGHT] * 3
        for r, c in zip(timeline[:n_obs], obs_colors):
            r.set_fill(c, 1)
        noise = [RNG.uniform(0, 1) for _ in range(n - n_obs)]
        for r, v in zip(timeline[n_obs:], noise):
            r.set_fill(cmap(v, NOISE_LO, NOISE_HI), 1)
        obs_txt = VGroup(
            Text("Get a cup", font_size=18, fill_color=TEXT_DARK).move_to(timeline[:3]),
            Text("Get coffee", font_size=18, fill_color=TEXT_DARK).move_to(timeline[3:6]),
            Line(timeline[3].get_corner(UL), timeline[3].get_corner(DL)).set_stroke(BLACK, 2),
        )
        split = Line(timeline[n_obs].get_corner(UL) + 0.15 * UP, timeline[n_obs].get_corner(DL) + 0.15 * DOWN).set_stroke(WHITE, 4)
        f_lab = math(r"\mathbf{F}", 28).next_to(timeline[:n_obs], DOWN, buff=0.15)
        a_lab = math(r"A^{(\tau)}_{t+1:T}", 28).next_to(timeline[n_obs:], DOWN, buff=0.15)

        den = tex_block("reverse denoiser", r"D_\phi", timeline.get_width(), 0.6, COFFEE, 28)
        den.move_to(np.array([timeline.get_x(), -0.45, 0]))
        catt = VGroup(*(
            Arrow(mb.get_bottom(), np.array([mb.get_x(), den.get_top()[1], 0]), buff=0.05, thickness=1.5)
            for mb in mbar
        ))
        catt_lab = label("causal attention", 18, GREY_B).next_to(catt, LEFT, buff=0.2)
        den_arrow = Arrow(den.get_bottom(), timeline.get_top(), buff=0.05, thickness=2)

        self.play(FadeIn(timeline), FadeIn(obs_txt), ShowCreation(split), FadeIn(f_lab), FadeIn(a_lab))
        self.play(FadeIn(den), LaggedStartMap(GrowArrow, catt, lag_ratio=0.04), FadeIn(catt_lab), GrowArrow(den_arrow))

        # attention weights per time step: drifting steps get less
        drift_steps = [3, 8]
        att = np.array([0.8, 0.85, 0.9, 0.3, 0.88, 0.82, 0.78, 0.85, 0.35, 0.8])
        bars = VGroup()
        for l, (a, st) in enumerate(zip(att, stacks)):
            color = NORMAL if l in drift_steps else MANIFOLD
            bar = Rectangle(width=0.22, height=0.8 * a).set_fill(color, 0.9).set_stroke(width=0)
            bar.next_to(st, UP, buff=0.12).align_to(stacks.get_top() + 0.12 * UP, DOWN)
            bars.add(bar)
        att_lab = label("attention weight", 18, GREY_B).next_to(bars, LEFT, buff=0.35)
        right_note = VGroup(
            label("steps whose sub-intentions\ndrift off S_G", 20, NORMAL),
            label("→ receive lower weight", 20, NORMAL),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).next_to(stacks, RIGHT, buff=0.5).shift(0.2 * UP)
        self.play(LaggedStartMap(GrowFromEdge, bars, edge=DOWN, lag_ratio=0.05), FadeIn(att_lab))
        self.play(*(Indicate(stacks[l], color=NORMAL) for l in drift_steps), FadeIn(right_note))

        # denoise the future
        tau = ValueTracker(50)
        tau_num = Integer(50, font_size=28)
        tau_num.add_updater(lambda m: m.set_value(int(round(tau.get_value()))))
        tau_row = VGroup(math(r"\tau =", 28), tau_num).arrange(RIGHT, buff=0.1).next_to(den, RIGHT, buff=0.4)
        self.play(FadeIn(tau_row))
        final = [COFFEE_LIGHT] + [COFFEE] * 3
        for k in range(1, 5):
            a = k / 4
            self.play(
                *(r.animate.set_fill(interpolate_color(cmap(v, NOISE_LO, NOISE_HI), c, a), 1)
                  for r, v, c in zip(timeline[n_obs:], noise, final)),
                tau.animate.set_value(round(50 * (1 - a))),
                Indicate(den[0], scale_factor=1.02, color=COFFEE), run_time=0.8,
            )
        fut_txt = VGroup(
            Text("Get\ncoffee", font_size=14, fill_color=TEXT_DARK).move_to(timeline[n_obs]),
            Text("Add water", font_size=18, fill_color=TEXT_DARK).move_to(timeline[n_obs + 1:]),
            Line(timeline[n_obs + 1].get_corner(UL), timeline[n_obs + 1].get_corner(DL)).set_stroke(BLACK, 2),
        )
        a0 = math(r"\hat A^{(0)}_{t+1:T}", 28).move_to(a_lab)
        self.play(FadeIn(fut_txt), Transform(a_lab, a0))

        eq10 = math(r"\mathcal{L}_{\mathrm{act}}=\mathbb{E}_{\tau,\epsilon}\Big[\big\lVert A^{(0)}_{t+1:T}-D_\phi\big(A^{(\tau)}_{t+1:T},\mathbf{F},\mathrm{CATT}(\bar m_\ell),\tau\big)\big\rVert_2^2\Big]", 28)
        eq11 = math(r"\mathcal{L}=\mathcal{L}_{\mathrm{intent}}+\lambda_{\mathrm{act}}\,\mathcal{L}_{\mathrm{act}}", 30)
        eqs = VGroup(eq10, eq11).arrange(RIGHT, buff=0.8).to_edge(DOWN, buff=0.35)
        box = SurroundingRectangle(eq11, buff=0.1).set_stroke(COFFEE, 2)
        self.play(Write(eq10), run_time=1.5)
        self.play(FadeIn(eq11), ShowCreation(box))
        self.wait(3)


class ActionDiffusionLinked(InteractiveScene):
    """Alternative ActionDiffusion that continues from the last frame of IntentionSpaceLinked."""

    def construct(self):
        # --- start exactly where IntentionSpaceLinked ends
        s = intention_space_final()
        self.add(s.everything)
        self.wait(0.2)

        title = VGroup(
            Text("Action Diffusion", font_size=40, fill_color=COFFEE),
            math(r"p(A\mid \mathbf{F}, I)", 38).set_color(COFFEE),
        ).arrange(RIGHT, buff=0.4).to_edge(UP, buff=0.35)

        n = 10           # time steps ℓ
        n_obs = 6
        cell = 0.62
        x_left = -3.8
        ell = 3          # the time step we just looked at (one with drifting samples)
        drift_steps = [ell, 8]

        # tokens m_ℓ^(s): S per time step (column ℓ=3 is built from the tokens on screen)
        S = len(s.pts)
        rng = np.random.default_rng(21)
        stacks = VGroup()
        for l in range(n):
            st = VGroup(*(
                Square(0.13).set_fill(interpolate_color(SUB_DARK, SUB, rng.uniform(0.45, 1)), 1).set_stroke(BLACK, 1)
                for _ in range(S)
            )).arrange(DOWN, buff=0.025)
            stacks.add(st)
        stacks.arrange(RIGHT, buff=cell - 0.13).move_to(np.array([x_left + (n - 1) * cell / 2, 1.6, 0]))
        for sqr in stacks[ell]:
            sqr.set_fill(SUB, 1)
        stacks_lab = math(r"\{m^{(s)}_\ell\}_{s=1}^{S}", 26).set_color(SUB).next_to(stacks, LEFT, buff=0.35)

        # attention weight per time step: steps whose tokens drift off S_G get less
        att = np.array([0.8, 0.85, 0.9, 0.3, 0.88, 0.82, 0.78, 0.85, 0.35, 0.8])
        bars = VGroup()
        for l, (a, st) in enumerate(zip(att, stacks)):
            color = NORMAL if l in drift_steps else MANIFOLD
            bar = Rectangle(width=0.22, height=0.8 * a).set_fill(color, 0.9).set_stroke(width=0)
            bar.match_x(st).align_to(stacks.get_top() + 0.12 * UP, DOWN)
            bars.add(bar)
        att_lab = label("attention weight", 18, GREY_B).next_to(bars, LEFT, buff=0.35)

        # where do the colours come from? normal drift (orange) vs staying on S_G (green)
        drift_ghosts = VGroup(*(s.ghosts[i] for i in s.off))
        norms = VGroup(*(space_normal(s, s.pts[i]) for i in s.off))
        self.play(drift_ghosts.animate.set_fill(opacity=1),
                  LaggedStartMap(GrowArrow, norms, lag_ratio=0.3), run_time=0.7)
        self.wait(0.2)

        drop = VGroup(s.band, s.sg_lab, s.sg_note, s.tangent, s.t_lab,
                      *(s.ghosts[i] for i in s.on), s.resid,
                      s.mu_dot, s.mu_lab, s.r_lab, s.eq2, s.eq2_note, s.eq6, s.g_row,
                      s.eq7, s.link_arrows, s.link_phrase)
        geo = VGroup(s.curve, norms, drift_ghosts)
        self.play(FadeOut(drop), FadeTransform(s.title, title), run_time=0.8)
        self.play(
            geo.animate.shift(1.3 * DOWN),
            *(ReplacementTransform(s.tokens[i], stacks[ell][i]) for i in range(S)),
            ReplacementTransform(s.m_lab, stacks_lab),
            run_time=1.5,
        )
        others = [l for l in range(n) if l != ell]
        self.play(LaggedStart(*(FadeIn(stacks[l]) for l in others), lag_ratio=0.05))

        # orange bars come out of the normal arrows, green bars out of S_G
        green = [l for l in range(n) if l not in drift_steps]
        self.play(
            s.curve.animate(rate_func=there_and_back).set_stroke(WHITE, 8),
            LaggedStart(*(GrowFromPoint(bars[l], s.curve.get_top()) for l in green), lag_ratio=0.06),
            *(TransformFromCopy(norms, bars[l]) for l in drift_steps),
            FadeIn(att_lab),
            run_time=1.8,
        )
        self.play(FadeOut(VGroup(s.curve, norms, drift_ghosts)))
        self.play(*(Indicate(VGroup(stacks[l], bars[l]), color=NORMAL) for l in drift_steps))

        # tokens → MLP → one condition per step
        mbar = VGroup(*(Square(0.26).set_fill(SUB, 0.9).set_stroke(BLACK, 1) for _ in range(n)))
        for mb, st in zip(mbar, stacks):
            mb.match_x(st)
        mbar.set_y(0.62)
        mlp_arrows = VGroup(*(Arrow(st.get_bottom(), mb.get_top(), buff=0.05, thickness=1.5) for st, mb in zip(stacks, mbar)))
        mlp_lab = label("MLP", 18, GREY_B).next_to(mlp_arrows, LEFT, buff=0.35)
        mbar_lab = math(r"\bar m_\ell", 28).set_color(SUB).next_to(mbar, LEFT, buff=0.35)
        self.play(LaggedStartMap(GrowArrow, mlp_arrows, lag_ratio=0.04), FadeIn(mlp_lab),
                  LaggedStartMap(FadeIn, mbar, lag_ratio=0.04), FadeIn(mbar_lab))

        # action timeline: observed + noisy future
        timeline = VGroup(*(Rectangle(width=cell, height=0.5).set_stroke(width=0) for _ in range(n))).arrange(RIGHT, buff=0)
        timeline.move_to(np.array([x_left + (n - 1) * cell / 2, -1.6, 0]))
        for r in timeline[:n_obs]:
            r.set_fill(COFFEE_LIGHT, 1)
        noise = [rng.uniform(0, 1) for _ in range(n - n_obs)]
        for r, v in zip(timeline[n_obs:], noise):
            r.set_fill(cmap(v, NOISE_LO, NOISE_HI), 1)
        obs_txt = VGroup(
            Text("Get a cup", font_size=18, fill_color=TEXT_DARK).move_to(timeline[:3]),
            Text("Get coffee", font_size=18, fill_color=TEXT_DARK).move_to(timeline[3:6]),
            Line(timeline[3].get_corner(UL), timeline[3].get_corner(DL)).set_stroke(BLACK, 2),
        )
        split = Line(timeline[n_obs].get_corner(UL) + 0.15 * UP, timeline[n_obs].get_corner(DL) + 0.15 * DOWN).set_stroke(WHITE, 4)
        f_lab = math(r"\mathbf{F}", 28).next_to(timeline[:n_obs], DOWN, buff=0.15)
        a_lab = math(r"A^{(\tau)}_{t+1:T}", 28).next_to(timeline[n_obs:], DOWN, buff=0.15)

        den = tex_block("reverse denoiser", r"D_\phi", timeline.get_width(), 0.6, COFFEE, 28)
        den.move_to(np.array([timeline.get_x(), -0.5, 0]))
        # arrow width / colour = attention weight: on-S_G steps feed D_φ strongly, drifting steps weakly
        catt = VGroup(*(
            Arrow(mb.get_bottom(), np.array([mb.get_x(), den.get_top()[1], 0]), buff=0.05,
                  thickness=0.6 + 6.0 * (w - 0.25))
            .set_color(NORMAL if l in drift_steps else MANIFOLD)
            .set_opacity(0.45 if l in drift_steps else 1.0)
            for l, (mb, w) in enumerate(zip(mbar, att))
        ))
        catt_lab = label("causal attention", 18, GREY_B).next_to(catt, LEFT, buff=0.2)
        den_arrow = Arrow(den.get_bottom(), timeline.get_top(), buff=0.05, thickness=2)

        self.play(FadeIn(timeline), FadeIn(obs_txt), ShowCreation(split), FadeIn(f_lab), FadeIn(a_lab))
        self.play(FadeIn(den), LaggedStartMap(GrowArrow, catt, lag_ratio=0.04), FadeIn(catt_lab), GrowArrow(den_arrow))
        # what flows into the denoiser: thick for on-S_G steps, thin for drifting ones
        flows = VGroup(*(
            Line(mb.get_bottom() + 0.05 * DOWN, np.array([mb.get_x(), den.get_top()[1], 0]))
            .set_stroke(WHITE if l not in drift_steps else NORMAL, width=2 + 14 * (w - 0.25))
            for l, (mb, w) in enumerate(zip(mbar, att))
        ))
        for _ in range(2):
            self.play(*(ShowPassingFlash(f, time_width=0.6) for f in flows), run_time=0.9)

        # denoise the future: A^(τ) and the conditions go into D_φ, a cleaner A comes out, repeat
        fut = timeline[n_obs:]
        final = [COFFEE_LIGHT] + [COFFEE] * 3
        px_rows, px_cols = 2, 3
        pixels = VGroup()
        for r, c in zip(fut, final):
            w, h = r.get_width() / px_cols, r.get_height() / px_rows
            for iy in range(px_rows):
                for ix in range(px_cols):
                    px = Rectangle(width=w, height=h).set_stroke(width=0)
                    px.move_to(r.get_corner(UL) + np.array([(ix + 0.5) * w, -(iy + 0.5) * h, 0]))
                    px.set_fill(cmap(rng.uniform(0, 1), NOISE_LO, NOISE_HI), 1)
                    px.target_color = c
                    pixels.add(px)
        fut_txt = VGroup(
            Text("Get\ncoffee", font_size=14, fill_color=TEXT_DARK).move_to(fut[0]),
            Text("Add water", font_size=18, fill_color=TEXT_DARK).move_to(fut[1:]),
            Line(fut[1].get_corner(UL), fut[1].get_corner(DL)).set_stroke(BLACK, 2),
        ).set_opacity(0)

        x_r = timeline.get_right()[0] + 0.12
        loop = Arrow(np.array([x_r, timeline.get_y(), 0]), np.array([x_r, den.get_y(), 0]),
                     path_arc=-PI * 0.9, buff=0, thickness=2.5).set_color(GREY_B)
        loop_flash = loop.copy().set_color(WHITE)
        out_arrow = Arrow(np.array([fut.get_x(), den.get_bottom()[1], 0]), fut.get_top(), buff=0.05, thickness=2.5)

        tau = ValueTracker(50)
        tau_num = Integer(50, font_size=30)
        tau_num.add_updater(lambda m: m.set_value(int(round(tau.get_value()))))
        tau_row = VGroup(math(r"\tau =", 30), tau_num).arrange(RIGHT, buff=0.1)
        tau_row.next_to(loop, RIGHT, buff=0.3)

        self.add(pixels, fut_txt)
        self.play(FadeOut(den_arrow), GrowArrow(out_arrow), ShowCreation(loop), FadeIn(tau_row))
        n_steps = 5
        for k in range(1, n_steps + 1):
            a = k / n_steps
            amp = 1 - a
            # inputs: the noisy future (loop) and the intention conditions (flows)
            self.play(ShowPassingFlash(loop_flash.copy(), time_width=0.8),
                      *(ShowPassingFlash(f, time_width=0.6) for f in flows),
                      run_time=0.55)
            # output: one denoising step
            self.play(
                Indicate(den[0], scale_factor=1.03, color=COFFEE),
                ShowPassingFlash(out_arrow.copy().set_color(COFFEE), time_width=0.8),
                *(px.animate.set_fill(interpolate_color(px.target_color,
                                                        cmap(rng.uniform(0, 1), NOISE_LO, NOISE_HI), amp), 1)
                  for px in pixels),
                fut_txt.animate.set_opacity(a ** 1.5),
                tau.animate.set_value(round(50 * (1 - a))),
                run_time=0.65,
            )
        a0 = math(r"\hat A^{(0)}_{t+1:T}", 28).move_to(a_lab)
        self.play(Transform(a_lab, a0), Flash(fut.get_center(), color=COFFEE, flash_radius=1.4))

        eq10 = math(r"\mathcal{L}_{\mathrm{act}}=\mathbb{E}_{\tau,\epsilon}\Big[\big\lVert A^{(0)}_{t+1:T}-D_\phi\big(A^{(\tau)}_{t+1:T},\mathbf{F},\mathrm{CATT}(\bar m_\ell),\tau\big)\big\rVert_2^2\Big]", 28)
        eq11 = math(r"\mathcal{L}=\mathcal{L}_{\mathrm{intent}}+\lambda_{\mathrm{act}}\,\mathcal{L}_{\mathrm{act}}", 30)
        eqs = VGroup(eq10, eq11).arrange(RIGHT, buff=0.8).to_edge(DOWN, buff=0.35)
        box = SurroundingRectangle(eq11, buff=0.1).set_stroke(COFFEE, 2)
        self.play(Write(eq10), run_time=1.5)
        self.play(FadeIn(eq11), ShowCreation(box))
        self.wait(3)


# ===========================================================================
# 8. Samples: prior drift vs IntenDiff (Fig. 1c)
# ===========================================================================
class SampleComparison(InteractiveScene):
    def construct(self):
        title = section_title("Diverse futures — within one intention")
        self.play(FadeIn(title))

        unit = 0.62
        prior = [
            [("Get a cup", 2, COFFEE_LIGHT), ("Get coffee", 3, COFFEE_LIGHT), ("Add water", 3, COFFEE)],
            [("Get coffee", 2, COFFEE_LIGHT), ("Add flour", 2, PANCAKE), ("Load dishwasher", 4, DISHES)],
            [("Get a cup", 2.5, COFFEE_LIGHT), ("Mix pancake ingredients", 5.5, PANCAKE)],
        ]
        ours = [
            [("Get coffee", 4.5, COFFEE_LIGHT), ("", 1, COFFEE), ("Add water", 2.5, COFFEE)],
            [("Get a cup", 8, COFFEE_LIGHT)],
            [("Get a cup", 2, COFFEE_LIGHT), ("Get coffee", 2.5, COFFEE_LIGHT), ("", 1, COFFEE), ("Add water", 2.5, COFFEE)],
        ]

        def panel(spec, name, color):
            rows = VGroup(*(segment_bar(s, unit, 0.48, 18) for s in spec)).arrange(DOWN, buff=0.14, aligned_edge=LEFT)
            frame = SurroundingRectangle(rows, buff=0.1).set_stroke(color, 2)
            dash = frame.set_stroke(color, 1.5, opacity=0.6)
            head = label(name, 26, color).next_to(frame, LEFT, buff=0.3)
            return VGroup(dash, rows, head)

        p1 = panel(prior, "GTD", GREY_A)
        p2 = panel(ours, "Ours", COFFEE)
        gt = VGroup(segment_bar([("Get a cup", 3, COFFEE_LIGHT), ("Get coffee", 2.5, COFFEE_LIGHT), ("Add water", 2.5, COFFEE)], unit, 0.48, 18))
        gt.add(label("GT", 26, WHITE).next_to(gt, LEFT, buff=0.4))
        col = VGroup(p1, p2, gt).arrange(DOWN, buff=0.45)
        for p in (p1, p2):
            p[1].align_to(gt[0], LEFT)
            p[0].move_to(p[1])
            p[2].next_to(p[0], LEFT, buff=0.3)
        col.move_to(0.6 * LEFT + 0.25 * DOWN)
        cut_x = gt[0][0].get_left()[0] + 5.5 * unit
        cut = Line(np.array([cut_x, col.get_top()[1], 0]), np.array([cut_x, col.get_bottom()[1], 0])).set_stroke(WHITE, 4)
        obs = label("partial observation", 20, GREY_B).next_to(col, DOWN, buff=0.15)
        obs.set_x((gt[0].get_left()[0] + cut_x) / 2)
        ant = label("anticipation", 20, GREY_B).next_to(col, DOWN, buff=0.15)
        ant.set_x((gt[0].get_right()[0] + cut_x) / 2)

        intent_tags = VGroup(
            label("coffee", 20, COFFEE), label("dishes", 20, DISHES), label("pancake", 20, PANCAKE),
        )
        for t, r in zip(intent_tags, p1[1]):
            t.next_to(p1[0], RIGHT, buff=0.25).match_y(r)
        ours_tag = label("all \"making coffee\"", 20, COFFEE).next_to(p2[0], RIGHT, buff=0.25)

        self.play(FadeIn(p1[0]), FadeIn(p1[2]), LaggedStartMap(FadeIn, p1[1], shift=0.3 * RIGHT, lag_ratio=0.3))
        self.play(LaggedStartMap(FadeIn, intent_tags, lag_ratio=0.2))
        self.play(FadeIn(p2[0]), FadeIn(p2[2]), LaggedStartMap(FadeIn, p2[1], shift=0.3 * RIGHT, lag_ratio=0.3))
        self.play(FadeIn(ours_tag))
        self.play(FadeIn(gt), ShowCreation(cut), FadeIn(obs), FadeIn(ant))
        self.wait(3)


# ===========================================================================
# 9. Main results (Table 3)
# ===========================================================================
# MoC per (α, β) setting: α=0.2 → β=0.1,0.2,0.3,0.5, then α=0.3 → same.
TABLE3 = {
    "DARai\nfine": {
        "ours": [33.41, 35.09, 24.13, 19.35, 32.64, 28.77, 24.15, 26.58],
        "GTD": [18.13, 15.18, 16.55, 14.62, 15.14, 15.76, 12.98, 14.12],
        "ActFusion": [15.54, 14.73, 12.70, 12.97, 15.33, 13.81, 15.18, 13.78],
    },
    "DARai\ncoarse": {
        "ours": [35.81, 35.67, 27.46, 27.73, 49.10, 46.94, 45.73, 43.23],
        "GTD": [30.83, 30.63, 28.35, 28.42, 35.24, 29.49, 31.29, 28.29],
        "ActFusion": [30.21, 32.96, 31.15, 31.37, 34.55, 32.04, 27.23, 21.72],
    },
    "Breakfast": {
        "ours": [27.40, 25.38, 25.90, 25.92, 39.80, 36.48, 32.52, 28.78],
        "GTD": [24.20, 22.00, 21.40, 20.60, 29.10, 26.80, 25.30, 24.20],
        "ActFusion": [28.25, 25.52, 24.66, 23.25, 35.79, 31.76, 29.64, 28.78],
        "DIFFANT": [25.33, 24.59, 24.39, 22.74, 32.13, 31.83, 31.18, 30.77],
        "MANTA": [27.70, 25.30, 24.60, 23.80, 34.20, 30.90, 29.10, 27.70],
        "MixANT": [29.60, 26.30, 25.90, 25.00, 36.20, 32.80, 31.20, 28.70],
    },
    "UTKinect": {
        "ours": [72.03, 55.51, 51.67, 40.52, 49.10, 50.45, 45.28, 41.41],
        "GTD": [28.03, 20.30, 18.95, 14.74, 15.26, 15.58, 15.36, 11.22],
        "ActFusion": [38.53, 29.54, 29.24, 33.91, 42.18, 32.93, 33.83, 29.34],
    },
    "NTU\nRGB+D": {
        "ours": [19.08, 21.04, 21.04, 20.82, 18.00, 22.04, 21.97, 21.72],
        "GTD": [14.40, 15.57, 16.59, 16.38, 15.09, 16.11, 15.69, 14.67],
        "ActFusion": [15.06, 15.06, 15.15, 15.12, 15.06, 15.18, 15.15, 15.12],
    },
    "EGTEA+": {
        "ours": [11.72, 10.64, 10.81, 9.73, 11.03, 11.48, 11.12, 10.89],
        "GTD": [2.45, 1.92, 1.68, 1.48, 2.47, 2.47, 2.29, 1.79],
    },
}


class MainResults(InteractiveScene):
    def construct(self):
        title = section_title("Six benchmarks: mean MoC over all (α, β) settings")
        self.play(FadeIn(title))

        names = list(TABLE3)
        ours = [np.mean(TABLE3[n]["ours"]) for n in names]
        best = []
        for n in names:
            others = {k: np.mean(v) for k, v in TABLE3[n].items() if k != "ours"}
            k = max(others, key=others.get)
            best.append((k, others[k]))

        scale = 4.2 / 55
        base_y = -2.3
        group_w = 1.9
        x_start = -4.9
        axis = Line(np.array([x_start - 0.8, base_y, 0]), np.array([x_start + group_w * 6 - 0.6, base_y, 0])).set_stroke(GREY_B, 2)
        self.play(ShowCreation(axis))

        bars = VGroup()
        nums = VGroup()
        names_mob = VGroup()
        prior_names = VGroup()
        for i, n in enumerate(names):
            x = x_start + i * group_w
            b_prior = Rectangle(width=0.55, height=best[i][1] * scale).set_fill(GREY_C, 1).set_stroke(width=0)
            b_ours = Rectangle(width=0.55, height=ours[i] * scale).set_fill(COFFEE_DEEP, 1).set_stroke(width=0)
            b_prior.move_to(np.array([x - 0.3, base_y, 0]), aligned_edge=DOWN)
            b_ours.move_to(np.array([x + 0.3, base_y, 0]), aligned_edge=DOWN)
            bars.add(VGroup(b_prior, b_ours))
            nums.add(VGroup(
                label(f"{best[i][1]:.1f}", 18, GREY_B).next_to(b_prior, UP, buff=0.08),
                label(f"{ours[i]:.1f}", 20, WHITE).next_to(b_ours, UP, buff=0.08),
            ))
            names_mob.add(label(n, 20, WHITE, alignment="CENTER").next_to(np.array([x, base_y, 0]), DOWN, buff=0.15))
            pn = label(best[i][0], 14, GREY_B).rotate(PI / 2)
            if b_prior.get_height() > pn.get_height() + 0.2:
                pn.move_to(b_prior).align_to(b_prior, DOWN).shift(0.1 * UP)
            else:
                pn = label(best[i][0], 14, GREY_B).next_to(nums[i][0], UP, buff=0.06)
            prior_names.add(pn)

        legend = VGroup(
            VGroup(Square(0.25).set_fill(GREY_C, 1).set_stroke(width=0), label("best prior stochastic method", 20)).arrange(RIGHT, buff=0.15),
            VGroup(Square(0.25).set_fill(COFFEE_DEEP, 1).set_stroke(width=0), label("IntenDiff (ours)", 20)).arrange(RIGHT, buff=0.15),
        ).arrange(RIGHT, buff=0.6).next_to(title, DOWN, buff=0.3)

        self.play(FadeIn(names_mob), FadeIn(legend))
        self.play(LaggedStart(*(GrowFromEdge(b[0], DOWN) for b in bars), lag_ratio=0.1), run_time=1.2)
        self.play(FadeIn(prior_names), FadeIn(VGroup(*(n[0] for n in nums))))
        self.play(LaggedStart(*(GrowFromEdge(b[1], DOWN) for b in bars), lag_ratio=0.1), run_time=1.5)
        self.play(FadeIn(VGroup(*(n[1] for n in nums))))
        self.play(FlashAround(VGroup(bars[3], nums[3]), color=COFFEE))
        self.wait(3)


# ===========================================================================
# 10. Ablations (Table 4d, Table 5) — DARai fine-grained, α = 0.2, β = 0.1
# ===========================================================================
class AblationLadder(InteractiveScene):
    def construct(self):
        title = section_title("What makes the difference?")
        sub = label("DARai fine-grained, α = 0.2, β = 0.1  (MoC)", 22, GREY_B).next_to(title, DOWN, buff=0.15)
        self.play(FadeIn(title), FadeIn(sub))

        steps = [
            ("no intention", 18.13, GREY_C),
            ("+ global intention G", 21.47, G_COLOR),
            ("+ sub-intention diffusion", 23.78, interpolate_color(SUB_DARK, SUB, 0.6)),
            ("+ frozen VLM alignment", 29.00, interpolate_color(VLM_COLOR, SUB, 0.4)),
            ("+ DoRA fine-tuned VLM (full)", 33.41, COFFEE_DEEP),
        ]
        scale = 0.16
        rows = VGroup()
        for name, v, c in steps:
            lab = label(name, 22, WHITE)
            bar = Rectangle(width=v * scale, height=0.5).set_fill(c, 1).set_stroke(width=0)
            num = label(f"{v:.2f}", 22, WHITE)
            rows.add(VGroup(lab, bar, num))
        for i, (lab, bar, num) in enumerate(rows):
            y = 1.3 - 0.8 * i
            lab.move_to(np.array([-2.4, y, 0]), aligned_edge=RIGHT)
            bar.move_to(np.array([-2.1, y, 0]), aligned_edge=LEFT)
            num.next_to(bar, RIGHT, buff=0.15)
        for lab, bar, num in rows:
            self.play(FadeIn(lab), GrowFromEdge(bar, LEFT), FadeIn(num), run_time=0.7)

        side = VGroup(
            label("Sub-intention labels?", 22, WHITE),
            label("human-annotated (DARai L2):  27.23", 20, GREY_B),
            label("label-free (ours):  33.41", 20, COFFEE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).to_edge(DOWN, buff=0.45).shift(2.5 * RIGHT)
        box = SurroundingRectangle(side, buff=0.18).set_stroke(GREY_C, 1.5)
        self.play(FadeIn(side), ShowCreation(box))
        self.wait(3)


# ===========================================================================
# 11. Recap
# ===========================================================================
class IntenDiffRecap(InteractiveScene):
    def construct(self):
        g = block("G\n\"making coffee\"", 2.0, 1.0, G_COLOR, 20)
        intent = block("Intention\nDiffusion", 2.1, 1.1, SUB, 22)
        vlm = block("VLM\nlanguage anchors", 2.0, 0.85, VLM_COLOR, 18)
        tokens = block("conditioning tokens\n(γ-anchored)", 2.3, 1.0, SUB, 18, 0.08)
        action = block("Action\nDiffusion", 2.1, 1.1, COFFEE, 22)
        row = VGroup(g, intent, tokens, action).arrange(RIGHT, buff=0.75).move_to(0.6 * UP)
        vlm.next_to(intent, UP, buff=0.6)
        frames = Group(*(key_img(i, 0.75) for i in OBS_KEYS)).arrange(RIGHT, buff=0.05)
        frames.next_to(row, DOWN, buff=1.0).match_x(tokens)
        f_lab = math(r"\mathbf{F}", 26).next_to(frames, LEFT, buff=0.2)
        out = segment_bar([("Get coffee", 2, COFFEE_LIGHT), ("Add water", 3, COFFEE)], 0.5, 0.42, 16)
        out.next_to(action, DOWN, buff=0.9)

        arrows = VGroup(
            Arrow(g.get_right(), intent.get_left(), buff=0.08),
            Arrow(intent.get_right(), tokens.get_left(), buff=0.08),
            Arrow(tokens.get_right(), action.get_left(), buff=0.08),
            Arrow(action.get_bottom(), out.get_top(), buff=0.08),
        )
        align = VGroup(Arrow(vlm.get_bottom(), intent.get_top(), buff=0.06, thickness=2), Arrow(intent.get_top(), vlm.get_bottom(), buff=0.06, thickness=2)).set_color(VLM_COLOR)
        f_arrows = VGroup(
            Arrow(frames.get_corner(UL), intent.get_bottom() + 0.4 * RIGHT, buff=0.1, thickness=2).set_color(GREY_C),
            Arrow(frames.get_corner(UR), action.get_bottom() + 0.5 * LEFT, buff=0.1, thickness=2).set_color(GREY_C),
        )

        self.play(FadeIn(g))
        self.play(GrowArrow(arrows[0]), FadeIn(intent), FadeIn(frames), FadeIn(f_lab), GrowArrow(f_arrows[0]))
        self.play(FadeIn(vlm), *(GrowArrow(a) for a in align))
        self.play(GrowArrow(arrows[1]), FadeIn(tokens))
        self.play(GrowArrow(arrows[2]), FadeIn(action), GrowArrow(f_arrows[1]))
        self.play(GrowArrow(arrows[3]), FadeIn(out, shift=0.2 * DOWN))

        msg = Text("Model intention-level uncertainty, not only observation-level", font_size=30)
        msg.to_edge(UP, buff=0.5)
        link = label("github.com/olivesgatech/IntenDiff", 24, GREY_B).to_edge(DOWN, buff=0.4)
        self.play(Write(msg), FadeIn(link))
        self.wait(3)
