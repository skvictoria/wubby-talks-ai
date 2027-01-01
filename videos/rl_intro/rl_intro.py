"""
How does RL work for an LLM?  RL series, part 1.

Scene plan and narration drafts: videos/rl_intro/PLAN.md
On screen: a title per scene plus the labels the animation needs; the narration explains.

Render:
    manimgl videos/rl_intro/rl_intro.py RLTitle -w --hd   # or RLInOneLoop, ...
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manimlib import *

# shared pieces of the earlier videos (same palette and tokens)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cls_lineage"))
from cls_lineage import HIGHLIGHT, TEXT_COLOR, QUERY_COLOR, token  # noqa: E402

POLICY_COLOR = QUERY_COLOR     # the LLM / the policy
REWARD_COLOR = HIGHLIGHT       # reward 1, "raise this"
RIGHT_COLOR = GREEN_C          # ✓
WRONG_COLOR = RED_C            # ✗
PROBLEM = "3 + 4 × 2 = ?"      # answer 11; the usual slip (left to right) gives 14
TITLE = "How does RL work for an LLM?"


def scene_title(text: str) -> Text:
    return Text(text, font_size=40, weight=BOLD).to_edge(UP, buff=0.45)


def text_chip(text: str, font_size=30) -> VGroup:
    """A piece of text in an orange-rimmed box (prompt or answer)."""
    t = Text(text, font_size=font_size, fill_color=WHITE)
    box = RoundedRectangle(width=t.get_width() + 0.5, height=t.get_height() + 0.42, corner_radius=0.12)
    box.set_fill(TEXT_COLOR, 0.18).set_stroke(TEXT_COLOR, 2)
    return VGroup(box, t.move_to(box))


def llm_box(width=2.0, height=1.1) -> VGroup:
    box = RoundedRectangle(width=width, height=height, corner_radius=0.16)
    box.set_fill(POLICY_COLOR, 0.15).set_stroke(POLICY_COLOR, 3)
    return VGroup(box, Text("LLM", font_size=32, weight=BOLD).move_to(box))


def source_tag(text: str) -> Text:
    """Small corner note naming where a number comes from."""
    return Text(text, font_size=22, fill_color=GREY_A).to_corner(DL, buff=0.45)


def grey_arrow(start, end, buff=0.15) -> Arrow:
    return Arrow(start, end, buff=buff, thickness=3, tip_width_ratio=3.5, fill_color=GREY_B)


# ---------------------------------------------------------------------------
# 1 · Title: problem -> LLM -> one right and one wrong answer -> reward back to the LLM
# ---------------------------------------------------------------------------
class RLTitle(Scene):
    """Animation only. The title, then a preview of the whole video: the LLM answers the problem,
    one answer is right (1) and one is wrong (0), and the score flows back into the LLM."""

    def construct(self):
        title = Text(TITLE, font_size=50, weight=BOLD, t2c={"RL": REWARD_COLOR}).to_edge(UP, buff=0.6)
        self.play(Write(title), run_time=1.2)
        self.wait(0.3)

        row_y = -0.4
        problem = text_chip(PROBLEM).move_to([-4.3, row_y, 0])
        llm = llm_box().move_to([-0.6, row_y, 0])
        to_llm = grey_arrow(problem.get_right(), llm.get_left())
        self.play(FadeIn(problem, shift=0.15 * RIGHT), run_time=0.5)
        self.play(GrowArrow(to_llm), FadeIn(llm), run_time=0.6)

        # two sampled answers: one right, one wrong
        answers = VGroup(text_chip("11", 34), text_chip("14", 34))
        answers[0].move_to([3.0, row_y + 1.0, 0])
        answers[1].move_to([3.0, row_y - 1.0, 0])
        outs = VGroup(*(grey_arrow(llm.get_right(), a.get_left()) for a in answers))
        marks = VGroup(Text("✓", font_size=40, fill_color=RIGHT_COLOR).next_to(answers[0], RIGHT, buff=0.3),
                       Text("✗", font_size=40, fill_color=WRONG_COLOR).next_to(answers[1], RIGHT, buff=0.3))
        scores = VGroup(Text("1", font_size=36, weight=BOLD, fill_color=REWARD_COLOR).next_to(marks[0], RIGHT, buff=0.3),
                        Text("0", font_size=36, weight=BOLD, fill_color=GREY_B).next_to(marks[1], RIGHT, buff=0.3))
        self.play(LaggedStart(*(AnimationGroup(GrowArrow(o), FadeIn(a, shift=0.15 * RIGHT))
                                for o, a in zip(outs, answers)), lag_ratio=0.35), run_time=1.0)
        self.play(LaggedStart(*(FadeIn(m, scale=1.3) for m in marks), lag_ratio=0.3), run_time=0.6)
        self.play(LaggedStart(*(FadeIn(s, shift=0.1 * LEFT) for s in scores), lag_ratio=0.3), run_time=0.5)

        # the score goes back into the LLM: a loop over the top
        # right -> left with a positive arc bends up, over the "11" chip
        back = Arrow(scores[0].get_top(), llm.get_top(), buff=0.15, path_arc=1.2, thickness=4,
                     tip_width_ratio=3.5, fill_color=REWARD_COLOR)
        reward = Text("reward", font_size=26, fill_color=REWARD_COLOR).next_to(back, UP, buff=0.12)
        self.play(GrowArrow(back), FadeIn(reward), run_time=0.9)
        self.play(llm[0].animate(rate_func=there_and_back).set_stroke(REWARD_COLOR, 6), run_time=0.7)
        self.wait(1.5)


# ---------------------------------------------------------------------------
# 2 · General RL in one loop: a 4×4 grid world
# ---------------------------------------------------------------------------
GRID_N = 4
DIRS = {"U": UP, "R": RIGHT, "D": DOWN, "L": LEFT}
EPISODE = ["R", "U", "U", "R", "U", "R"]     # (0,0) -> (3,3) in six steps; reward only at the star


def star_shape(radius=0.3, color=REWARD_COLOR) -> Polygon:
    pts = []
    for k in range(10):
        r = radius if k % 2 == 0 else radius * 0.45
        a = PI / 2 + k * PI / 5
        pts.append([r * np.cos(a), r * np.sin(a), 0])
    return Polygon(*pts).set_fill(color, 1).set_stroke(width=0)


def die_icon(size=0.55) -> VGroup:
    body = RoundedRectangle(width=size, height=size, corner_radius=0.08).set_fill(WHITE, 0.95).set_stroke(GREY_B, 1)
    pips = VGroup(*(Dot(radius=size * 0.07, fill_color=BLACK).move_to(body.get_center() + size * 0.25 * np.array(v))
                    for v in ([-1, 1, 0], [0, 0, 0], [1, -1, 0])))
    return VGroup(body, pips)


class GridWorld:
    """Cell geometry plus the drawn grid, star and agent dot."""

    def __init__(self, center, cell=1.1):
        self.center, self.cell = np.array(center, dtype=float), cell
        self.squares = VGroup(*(Square(cell).set_stroke(GREY_C, 2).set_fill(GREY_E, 0.35).move_to(self.at(c, r))
                                for r in range(GRID_N) for c in range(GRID_N)))
        self.star = star_shape(0.27 * cell).move_to(self.at(GRID_N - 1, GRID_N - 1))
        self.dot = Circle(radius=0.18 * cell).set_fill(POLICY_COLOR, 1).set_stroke(WHITE, 2).move_to(self.at(0, 0))

    def at(self, c, r) -> np.ndarray:
        return self.center + self.cell * np.array([c - (GRID_N - 1) / 2, r - (GRID_N - 1) / 2, 0])

    def policy_arrows(self, width_of) -> VGroup:
        """Four arrows per cell (not on the star); width_of(c, r, d) gives the stroke for direction d."""
        arrows = VGroup()
        for r in range(GRID_N):
            for c in range(GRID_N):
                if (c, r) == (GRID_N - 1, GRID_N - 1):
                    continue
                for d, v in DIRS.items():
                    p = self.at(c, r)
                    arrows.add(Arrow(p + 0.11 * self.cell * v, p + 0.38 * self.cell * v, buff=0,
                                     thickness=width_of(c, r, d),
                                     tip_width_ratio=3, fill_color=POLICY_COLOR))
        return arrows


def episode_cells():
    c, r = 0, 0
    cells = [(0, 0)]
    for d in EPISODE:
        v = DIRS[d]
        c, r = c + int(v[0]), r + int(v[1])
        cells.append((c, r))
    return cells


class RLInOneLoop(Scene):
    """Animation only. The general RL words, fast: state -> action -> reward on a grid; policy = arrow widths,
    sampled with a die; one run to the star = an episode with reward only at the end; the arrows along
    the rewarded path get thicker."""

    def construct(self):
        title = scene_title("RL in one loop")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        g = GridWorld([-2.6, -0.45, 0])
        agent_lab = Text("agent", font_size=24, fill_color=POLICY_COLOR).next_to(g.dot, DOWN, buff=0.1)
        agent_lab.next_to(g.squares, LEFT, buff=0.25).align_to(g.dot, DOWN)
        env_lab = Text("environment", font_size=24, fill_color=GREY_B).next_to(g.squares, DOWN, buff=0.2)
        self.play(FadeIn(g.squares), FadeIn(g.star, scale=0.5), FadeIn(g.dot, scale=0.5),
                  FadeIn(agent_lab), FadeIn(env_lab), run_time=0.8)
        self.wait(0.4)

        # --- state -> action -> reward
        state_box = Square(g.cell * 0.94).set_stroke(REWARD_COLOR, 4).move_to(g.at(0, 0))
        state_lab = Text("state", font_size=24, fill_color=REWARD_COLOR).next_to(agent_lab, UP, buff=0.35)
        state_lab.align_to(agent_lab, RIGHT)
        self.play(ShowCreation(state_box), FadeIn(state_lab), run_time=0.6)

        act = Arrow(g.at(0, 0) + 0.25 * RIGHT, g.at(1, 0) - 0.25 * RIGHT, buff=0, thickness=4,
                    tip_width_ratio=3.5, fill_color=WHITE)
        act_lab = Text("action", font_size=20).next_to(act, DOWN, buff=0.04)
        self.play(GrowArrow(act), FadeIn(act_lab), run_time=0.5)
        self.play(g.dot.animate.move_to(g.at(1, 0)), state_box.animate.move_to(g.at(1, 0)), run_time=0.5)

        # reward tape on the right: one slot per step
        tape_x0, tape_y, slot = 1.2, 0.9, 0.62
        reward_lab = Text("reward", font_size=26, fill_color=REWARD_COLOR).move_to([tape_x0 + 2.5 * slot, tape_y + 0.65, 0])
        slots = VGroup(*(Square(slot * 0.9).set_stroke(GREY_C, 1.5).move_to([tape_x0 + k * slot, tape_y, 0])
                         for k in range(len(EPISODE))))

        def reward_digit(k, v):
            col = REWARD_COLOR if v else GREY_B
            return Text(str(v), font_size=28, weight=BOLD, fill_color=col).move_to(slots[k])

        digits = [reward_digit(0, 0)]
        self.play(FadeIn(reward_lab), FadeIn(slots), FadeIn(digits[0], scale=1.3), run_time=0.6)
        self.wait(0.5)

        # --- policy: four arrows per cell, all equal before learning; a die picks the move
        self.play(FadeOut(act), FadeOut(act_lab), FadeOut(agent_lab), FadeOut(state_lab), run_time=0.3)
        uniform = g.policy_arrows(lambda c, r, d: 2.2)
        policy_lab = Text("policy", font_size=26, fill_color=POLICY_COLOR).next_to(g.squares, LEFT, buff=0.25)
        self.play(FadeIn(uniform, lag_ratio=0.01), FadeIn(policy_lab), run_time=0.8)
        self.bring_to_front(g.dot)
        self.wait(0.4)

        die = die_icon().next_to(g.squares, RIGHT, buff=0.35).align_to(g.squares, DOWN)
        cells = episode_cells()
        trail = VGroup()
        for k in range(1, len(EPISODE)):
            (c0, r0), (c1, r1) = cells[k], cells[k + 1]
            first = k == 1
            if first:
                self.play(FadeIn(die), run_time=0.25)
            self.play(Rotate(die, TAU, rate_func=smooth), run_time=0.45 if first else 0.25)
            seg = Line(g.at(c0, r0), g.at(c1, r1)).set_stroke(POLICY_COLOR, 6, opacity=0.6)
            trail.add(seg)
            self.add(seg, g.dot)
            digits.append(reward_digit(k, int(k == len(EPISODE) - 1)))
            self.play(g.dot.animate.move_to(g.at(c1, r1)), state_box.animate.move_to(g.at(c1, r1)),
                      ShowCreation(seg), FadeIn(digits[-1], scale=1.3), run_time=0.45 if first else 0.35)
        # the very first step (0,0)->(1,0) was the "action" demo: put it on the trail too
        first_seg = Line(g.at(0, 0), g.at(1, 0)).set_stroke(POLICY_COLOR, 6, opacity=0.6)
        self.play(ShowCreation(first_seg), FadeOut(die), FadeOut(state_box),
                  g.star.animate(rate_func=there_and_back).scale(1.5), run_time=0.6)
        trail.add_to_back(first_seg)

        # --- the run is an episode; the reward came only at its end
        brace = Brace(slots, DOWN, buff=0.15)
        ep_lab = Text("episode", font_size=26).next_to(brace, DOWN, buff=0.1)
        self.play(GrowFromCenter(brace), FadeIn(ep_lab), run_time=0.6)
        self.wait(0.8)

        # --- make the rewarded run more likely: its arrows get thick, the rest thin
        path = {(cells[k][0], cells[k][1], EPISODE[k]) for k in range(len(EPISODE))}
        learned = g.policy_arrows(lambda c, r, d: 8.0 if (c, r, d) in path else 1.0)
        for a, (c, r, d) in zip(learned, [(c, r, d) for r in range(GRID_N) for c in range(GRID_N)
                                          if (c, r) != (GRID_N - 1, GRID_N - 1) for d in DIRS]):
            if (c, r, d) in path:
                a.set_fill(REWARD_COLOR)
        self.play(FadeOut(trail), Transform(uniform, learned), run_time=1.2)
        self.bring_to_front(g.dot)
        self.wait(1.6)


# ---------------------------------------------------------------------------
# 3 · The LLM is the policy: state = text so far, action = next token, policy = π_θ
# ---------------------------------------------------------------------------
PROMPT_TOKENS = ["3", "+", "4", "×", "2", "=", "?"]
VOCAB_SHOWN = 300                       # thin bars standing for the whole vocabulary
TOP_TOKENS = ["4", "Let", "3", "1", "We"]
TOP_P = [0.35, 0.20, 0.15, 0.10, 0.05]  # toy next-token probabilities
TOP_P_NEW = [0.45, 0.15, 0.12, 0.08, 0.04]  # after θ moves a little


def token_chip(text: str, font_size=28) -> VGroup:
    t = Text(text, font_size=font_size, fill_color=WHITE)
    box = RoundedRectangle(width=max(t.get_width() + 0.28, 0.48), height=0.56, corner_radius=0.08)
    box.set_fill(TEXT_COLOR, 0.2).set_stroke(TEXT_COLOR, 2)
    return VGroup(box, t.move_to(box))


def weight_grid(rows=3, cols=8, cell=0.16, seed=0) -> VGroup:
    rng = np.random.default_rng(seed)
    sq = VGroup(*(Square(cell).set_fill(interpolate_color(GREY_E, POLICY_COLOR, rng.uniform(0.2, 1.0)), 1)
                  .set_stroke(BLACK, 1) for _ in range(rows * cols)))
    return sq.arrange_in_grid(rows, cols, buff=0)


class LLMAsAgent(Scene):
    """Animation only. A small grid world stays in the corner as the reference. The prompt tokens are the
    state; the LLM maps them to a probability over the whole vocabulary (~150,000 bars); the top few are the
    policy π_θ; nudging the weights θ moves every bar; a die picks "4", which is appended = the action, and
    the state grows by one token (the corner dot moves one cell at the same time)."""

    def construct(self):
        title = scene_title("The LLM is the policy")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        # --- corner reference: the grid world of the last scene, small
        g = GridWorld([-5.55, 2.25, 0], cell=0.3)
        g_arrows = g.policy_arrows(lambda c, r, d: 1.2)
        g_state = Square(g.cell * 0.94).set_stroke(REWARD_COLOR, 2.5).move_to(g.at(0, 0))
        corner = VGroup(g.squares, g.star, g_arrows, g_state, g.dot)

        # --- the prompt as tokens, the LLM below-left
        row_y = 1.45
        tokens = VGroup(*(token_chip(t) for t in PROMPT_TOKENS)).arrange(RIGHT, buff=0.1)
        tokens.move_to([-1.9, row_y, 0])
        llm = RoundedRectangle(width=2.4, height=1.7, corner_radius=0.16).set_fill(POLICY_COLOR, 0.12)
        llm.set_stroke(POLICY_COLOR, 3).move_to([-3.6, -0.75, 0])
        llm_name = Text("LLM", font_size=30, weight=BOLD).move_to(llm.get_top() + 0.38 * DOWN)
        theta = weight_grid(seed=1).move_to(llm.get_center() + 0.25 * DOWN)
        theta_lab = Text("θ", font_size=30, fill_color=POLICY_COLOR).next_to(llm, LEFT, buff=0.15)
        self.play(FadeIn(corner), LaggedStart(*(FadeIn(t, shift=0.1 * UP) for t in tokens), lag_ratio=0.08),
                  FadeIn(llm), FadeIn(llm_name), FadeIn(theta), FadeIn(theta_lab), run_time=1.2)

        # --- state = everything written so far
        def state_rect(mob):
            return SurroundingRectangle(mob, buff=0.12).set_stroke(REWARD_COLOR, 3)

        st = state_rect(tokens)
        st_lab = Text("state", font_size=26, fill_color=REWARD_COLOR).next_to(st, UP, buff=0.12).align_to(st, LEFT)
        self.play(ShowCreation(st), FadeIn(st_lab), g_state.animate(rate_func=there_and_back).set_stroke(width=7),
                  run_time=0.8)
        into = Arrow([llm.get_center()[0] + 0.6, st.get_bottom()[1], 0], [llm.get_center()[0] + 0.6, llm.get_top()[1], 0],
                     buff=0.1, thickness=3, tip_width_ratio=3.5, fill_color=GREY_B)
        self.play(GrowArrow(into), run_time=0.5)

        # --- out comes one probability per vocabulary entry
        base_y, x0, x1 = -1.75, -0.8, 5.9
        rng = np.random.default_rng(7)
        heights = 0.02 + 0.06 * rng.random(VOCAB_SHOWN) ** 3
        top_idx = [37, 120, 181, 233, 268]               # where the top tokens sit in the vocabulary
        for i, p in zip(top_idx, TOP_P):
            heights[i] = 3.2 * p
        bw = (x1 - x0) / VOCAB_SHOWN
        strip = VGroup(*(Rectangle(width=bw * 0.8, height=h).set_fill(POLICY_COLOR, 0.9).set_stroke(width=0)
                         .move_to([x0 + (k + 0.5) * bw, base_y + h / 2, 0]) for k, h in enumerate(heights)))
        axis = Line([x0, base_y, 0], [x1, base_y, 0]).set_stroke(GREY_B, 1.5)
        out = grey_arrow(llm.get_right(), [x0 - 0.05, base_y + 0.6, 0])
        vocab_lab = Text("~150,000", font_size=28, fill_color=GREY_A).next_to(axis, DOWN, buff=0.2)
        tag = source_tag("Qwen2.5 vocabulary: 151,643 tokens")
        self.play(GrowArrow(out), ShowCreation(axis), run_time=0.5)
        self.play(LaggedStart(*(GrowFromEdge(b, DOWN) for b in strip), lag_ratio=0.004), FadeIn(vocab_lab),
                  FadeIn(tag), run_time=1.6)
        self.wait(0.8)

        # --- zoom on the few likely tokens: that distribution is the policy
        bar_w, gap = 0.62, 0.42
        xs = [x0 + 0.6 + k * (bar_w + gap) for k in range(len(TOP_TOKENS))]

        def bars_for(ps):
            bars = VGroup(*(Rectangle(width=bar_w, height=3.2 * p).set_fill(POLICY_COLOR, 0.9).set_stroke(width=0)
                            .move_to([x, base_y + 1.6 * p, 0]) for x, p in zip(xs, ps)))
            nums = VGroup(*(Text(f"{p:.2f}", font_size=22, fill_color=GREY_A).next_to(b, UP, buff=0.08)
                            for b, p in zip(bars, ps)))
            return bars, nums

        bars, nums = bars_for(TOP_P)
        names = VGroup(*(Text(t, font_size=24).move_to([x, base_y - 0.3, 0]) for x, t in zip(xs, TOP_TOKENS)))
        dots = Text("…", font_size=30, fill_color=GREY_B).move_to([xs[-1] + 0.95, base_y + 0.15, 0])
        pi_lab = Tex(r"\pi_\theta(\,\cdot \mid \text{state})", font_size=40).set_color(POLICY_COLOR)
        pi_lab.move_to([3.9, 0.55, 0])
        others = VGroup(*(b for k, b in enumerate(strip) if k not in top_idx))
        self.play(FadeOut(others), FadeOut(vocab_lab),
                  *(ReplacementTransform(strip[i], b) for i, b in zip(top_idx, bars)), run_time=1.0)
        self.play(FadeIn(names), FadeIn(nums), FadeIn(dots), FadeIn(pi_lab),
                  g_arrows.animate(rate_func=there_and_back).set_fill(REWARD_COLOR), run_time=0.8)
        self.wait(1.0)

        # --- the policy is the weights: nudge θ, every bar moves
        theta2 = weight_grid(seed=2).move_to(theta)
        bars2, nums2 = bars_for(TOP_P_NEW)
        self.play(Transform(theta, theta2), theta_lab.animate(rate_func=there_and_back).scale(1.4), run_time=0.8)
        self.play(Transform(bars, bars2), Transform(nums, nums2), run_time=0.9)
        self.wait(0.8)

        # --- action: a die picks "4", it is appended, the state grows by one token
        die = die_icon(0.5).next_to(pi_lab, DOWN, buff=0.35)
        self.play(FadeIn(die), run_time=0.25)
        self.play(Rotate(die, TAU, rate_func=smooth), run_time=0.5)
        pick = SurroundingRectangle(VGroup(bars[0], names[0]), buff=0.06).set_stroke(REWARD_COLOR, 3)
        self.play(ShowCreation(pick), run_time=0.4)
        new_tok = token_chip("4").next_to(tokens, RIGHT, buff=0.1)
        flying = token_chip("4").move_to(names[0])
        act_lab = Text("action", font_size=26).next_to(new_tok, DOWN, buff=0.2)
        self.play(flying.animate.move_to(new_tok), run_time=0.8)
        self.play(FadeIn(act_lab), FadeOut(die), Transform(st, state_rect(VGroup(tokens, flying))),
                  st_lab.animate.align_to(VGroup(tokens, flying), LEFT),
                  g.dot.animate.move_to(g.at(1, 0)), g_state.animate.move_to(g.at(1, 0)), run_time=0.8)
        self.wait(1.8)


# ---------------------------------------------------------------------------
# 4 · The environment of an LLM: append the token; the only real signal is the checker at the end
# ---------------------------------------------------------------------------
ANSWER_TOKENS = ["4", "×", "2", "=", "8", ",", "3", "+", "8", "=", r"\boxed{11}", "<eos>"]


def small_chip(text: str, font_size=24, height=0.5, color=TEXT_COLOR) -> VGroup:
    t = Text(text, font_size=font_size, fill_color=WHITE)
    box = RoundedRectangle(width=max(t.get_width() + 0.24, 0.42), height=height, corner_radius=0.07)
    box.set_fill(color, 0.2).set_stroke(color, 2)
    return VGroup(box, t.move_to(box))


def checker_box() -> VGroup:
    box = RoundedRectangle(width=1.7, height=0.75, corner_radius=0.12).set_fill(GREY_E, 0.9).set_stroke(GREY_B, 2)
    return VGroup(box, Text("checker", font_size=26).move_to(box))


class TextEnvironment(Scene):
    """Animation only. While the answer is written the environment only appends the chosen token and gives
    reward 0 each time; nothing can surprise the agent (a grid world can 'slip', an LLM can't). Only after
    <eos> does the checker give the one real signal, 1, at the last token."""

    def construct(self):
        title = scene_title("The environment")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        left_x = -6.2
        chip = dict(font_size=28, height=0.6)
        prompt = VGroup(*(small_chip(t, **chip) for t in PROMPT_TOKENS)).arrange(RIGHT, buff=0.09)
        prompt.move_to([0, 1.45, 0]).align_to([left_x, 0, 0], LEFT)
        answer = VGroup(*(small_chip(t, **chip) for t in ANSWER_TOKENS)).arrange(RIGHT, buff=0.09)
        answer.move_to([0, 0.05, 0]).align_to([left_x, 0, 0], LEFT)
        rew_y = -0.8
        zeros = VGroup(*(Text("0", font_size=28, fill_color=GREY_B).move_to([c.get_center()[0], rew_y, 0])
                         for c in answer[:-1]))
        rew_lab = Text("reward", font_size=24, fill_color=REWARD_COLOR).next_to(zeros, DOWN, buff=0.2)
        rew_lab.align_to(answer, LEFT)

        # the "append" cursor sits above the next free slot of the answer row
        def cursor_at(k):
            x = answer[k].get_center()[0]
            arrow = Arrow([x, 0.82, 0], [x, 0.42, 0], buff=0, thickness=2.5, tip_width_ratio=3, fill_color=GREY_B)
            lab = Text("append", font_size=20, fill_color=GREY_B).next_to(arrow, UP, buff=0.04)
            return VGroup(arrow, lab)

        cursor = cursor_at(0)
        self.play(FadeIn(prompt), FadeIn(cursor), run_time=0.6)

        def append(k, rt):
            anims = [FadeIn(answer[k], shift=0.25 * DOWN, scale=1.2)]
            if k + 1 < len(answer):
                anims.append(Transform(cursor, cursor_at(k + 1)))
            if k < len(zeros):
                anims.append(FadeIn(zeros[k], scale=1.3))
            if k == 0:
                anims.append(FadeIn(rew_lab))
            self.play(*anims, run_time=rt)

        for k in range(4):
            append(k, 0.5)
        self.wait(0.4)

        # --- a grid world can surprise you (slip); appending a token never does
        g = GridWorld([0.0, -2.55, 0], cell=0.45)
        g.dot.move_to(g.at(1, 1))
        intended = DashedArrow(g.at(1, 1), g.at(2, 1), buff=0.12, dash_length=0.06) \
            if "DashedArrow" in globals() else Arrow(g.at(1, 1), g.at(2, 1), buff=0.12, thickness=2.5,
                                                    tip_width_ratio=3, fill_color=REWARD_COLOR)
        intended.set_color(REWARD_COLOR)
        self.play(FadeIn(g.squares), FadeIn(g.star), FadeIn(g.dot), run_time=0.5)
        self.play(GrowArrow(intended) if isinstance(intended, Arrow) else ShowCreation(intended), run_time=0.5)
        self.play(g.dot.animate.move_to(g.at(1, 2)), run_time=0.6)            # it slipped up instead
        self.play(g.squares[1 + 2 * GRID_N].animate(rate_func=there_and_back).set_stroke(WRONG_COLOR, 5), run_time=0.6)
        self.wait(0.5)
        self.play(FadeOut(VGroup(g.squares, g.star, g.dot, intended)), run_time=0.4)

        for k in range(4, len(answer)):
            append(k, 0.3)
        self.play(FadeOut(cursor), run_time=0.3)

        # --- after <eos>: the checker, once
        chk = checker_box().next_to(answer, RIGHT, buff=0.9)
        to_chk = grey_arrow(answer[-1].get_right(), chk.get_left(), buff=0.12)
        self.play(FadeIn(chk, shift=0.15 * LEFT), GrowArrow(to_chk), run_time=0.7)
        one = Text("1", font_size=30, weight=BOLD, fill_color=REWARD_COLOR).move_to([answer[-1].get_center()[0], rew_y, 0])
        down = Arrow(chk.get_bottom(), one.get_right() + 0.1 * RIGHT, buff=0.1, path_arc=-0.6, thickness=3,
                     tip_width_ratio=3.5, fill_color=REWARD_COLOR)
        self.play(chk[0].animate(rate_func=there_and_back).set_stroke(REWARD_COLOR, 6), run_time=0.6)
        self.play(GrowArrow(down), FadeIn(one, scale=1.5), run_time=0.7)
        self.play(one.animate(rate_func=there_and_back).scale(1.5), run_time=0.6)
        self.wait(2.0)


# ---------------------------------------------------------------------------
# 5 · Probability of a whole answer = product of token probabilities; log -> sum
# ---------------------------------------------------------------------------
ANSWER_P = [0.35, 0.9, 0.95, 0.9, 0.8, 0.6, 0.7, 0.9, 0.85, 0.9, 0.75, 0.95]   # toy, one per answer token
BUMP_K, BUMP_TO = 5, 0.8        # the "," token: 0.6 -> 0.8


def fmt_log(v: float) -> str:
    return f"−{abs(v):.2f}" if v < 0 else f"{v:.2f}"


class AnswerProbability(Scene):
    """Animation only. Numbers computed here (toy probabilities). Each answer token had a probability when
    it was picked; the answer's probability is their product (0.044); log turns it into a sum (−3.13);
    raising one token's probability raises the whole answer's."""

    def construct(self):
        title = scene_title("Probability of an answer")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        chips = VGroup(*(small_chip(t, font_size=26, height=0.58) for t in ANSWER_TOKENS))
        # every token gets a slot at least 0.9 wide so the numbers under it have room
        slots = VGroup(*(Rectangle(width=max(c.get_width(), 0.9), height=0.1) for c in chips)).arrange(RIGHT, buff=0.1)
        slots.move_to([0, 2.1, 0])
        for c, sl in zip(chips, slots):
            c.move_to(sl)
        xs = [sl.get_center()[0] for sl in slots]
        p_y, log_y = 1.3, -0.85

        def p_text(k, p, color=WHITE):
            return Text(f"{p:.2f}", font_size=24, fill_color=color).move_to([xs[k], p_y, 0])

        probs = VGroup(*(p_text(k, p) for k, p in enumerate(ANSWER_P)))
        self.play(LaggedStart(*(FadeIn(c, shift=0.1 * DOWN) for c in chips), lag_ratio=0.05), run_time=1.0)
        self.play(LaggedStart(*(FadeIn(p, shift=0.1 * UP) for p in probs), lag_ratio=0.08), run_time=1.6)
        self.wait(0.6)

        # --- product
        times = VGroup(*(Text("×", font_size=22, fill_color=GREY_B).move_to([(xs[k] + xs[k + 1]) / 2, p_y, 0])
                         for k in range(len(xs) - 1)))
        self.play(LaggedStart(*(FadeIn(t, scale=1.5) for t in times), lag_ratio=0.06), run_time=1.0)
        prod = float(np.prod(ANSWER_P))
        prod_lhs = Tex(r"\pi_\theta(\text{answer}) =", font_size=40).set_color(POLICY_COLOR)
        prod_val = Text(f"{prod:.3f}", font_size=34, weight=BOLD)
        prod_eq = VGroup(prod_lhs, prod_val).arrange(RIGHT, buff=0.2).move_to([0, 0.3, 0])
        prod_val.align_to(prod_lhs[0], DOWN).shift(0.02 * DOWN)
        self.play(TransformFromCopy(VGroup(probs, times), prod_val), FadeIn(prod_lhs), run_time=1.2)
        self.wait(1.0)

        # --- log turns the product into a sum
        logs_v = [round(float(np.log(p)), 2) for p in ANSWER_P]
        logs = VGroup(*(Text(fmt_log(v), font_size=22, fill_color=GREY_A).move_to([xs[k], log_y, 0])
                        for k, v in enumerate(logs_v)))
        log_tag = Text("log", font_size=24, fill_color=REWARD_COLOR).next_to(logs[0], UP, buff=0.18)
        self.play(*(TransformFromCopy(p, l) for p, l in zip(probs, logs)), FadeIn(log_tag), run_time=1.2)
        plus = VGroup(*(Text("+", font_size=22, fill_color=GREY_B).move_to([(xs[k] + xs[k + 1]) / 2, log_y, 0])
                        for k in range(len(xs) - 1)))
        self.play(LaggedStart(*(FadeIn(t, scale=1.5) for t in plus), lag_ratio=0.06), run_time=1.0)
        log_sum = round(sum(logs_v), 2)
        sum_lhs = Tex(r"\log \pi_\theta(\text{answer}) = \sum \log p =", font_size=40).set_color(POLICY_COLOR)
        sum_val = Text(fmt_log(log_sum), font_size=34, weight=BOLD)
        sum_eq = VGroup(sum_lhs, sum_val).arrange(RIGHT, buff=0.2).move_to([0, -1.95, 0])
        self.play(TransformFromCopy(VGroup(logs, plus), sum_val), FadeIn(sum_lhs), run_time=1.2)
        self.wait(1.2)

        # --- raise one token's probability: the whole answer goes up
        k = BUMP_K
        box = SurroundingRectangle(VGroup(chips[k], probs[k]), buff=0.08).set_stroke(REWARD_COLOR, 3)
        self.play(ShowCreation(box), run_time=0.5)
        new_p = p_text(k, BUMP_TO, REWARD_COLOR)
        new_logs_v = logs_v.copy()
        new_logs_v[k] = round(float(np.log(BUMP_TO)), 2)
        new_log = Text(fmt_log(new_logs_v[k]), font_size=22, fill_color=REWARD_COLOR).move_to(logs[k])
        new_prod = np.prod([BUMP_TO if i == k else p for i, p in enumerate(ANSWER_P)])
        new_prod_val = Text(f"{new_prod:.3f}", font_size=34, weight=BOLD, fill_color=REWARD_COLOR).move_to(prod_val)
        new_sum_val = Text(fmt_log(round(sum(new_logs_v), 2)), font_size=34, weight=BOLD,
                           fill_color=REWARD_COLOR).move_to(sum_val)
        up = Text("↑", font_size=34, fill_color=REWARD_COLOR)
        self.play(Transform(probs[k], new_p), Transform(logs[k], new_log), run_time=0.8)
        self.play(Transform(prod_val, new_prod_val), Transform(sum_val, new_sum_val),
                  FadeIn(up.copy().next_to(new_prod_val, RIGHT, buff=0.15)),
                  FadeIn(up.copy().next_to(new_sum_val, RIGHT, buff=0.15)), run_time=0.9)
        self.wait(2.0)


# ---------------------------------------------------------------------------
# 6 · Rollouts: sample several answers to the same problem, the checker reads only the boxed answer
# ---------------------------------------------------------------------------
ROLLOUTS = [   # (tokens, boxed answer); 11 is right, 14 is the left-to-right slip
    (["4", "×", "2", "=", "8", ",", "3", "+", "8", "=", r"\boxed{11}", "<eos>"], "11"),
    (["3", "+", "4", "=", "7", ",", "7", "×", "2", "=", r"\boxed{14}", "<eos>"], "14"),
    (["3", "+", "8", "=", r"\boxed{11}", "<eos>"], "11"),
    (["7", "×", "2", "=", r"\boxed{14}", "<eos>"], "14"),
]
CORRECT = "11"


class Rollouts(Scene):
    """Animation only. Four answers sampled token by token from the same problem (different lengths, two
    right and two wrong); the checker takes only the boxed number and compares it with 11 -> 1, 0, 1, 0;
    per token the reward is 0, ..., 0 and 1 at the end; the four together are 4 rollouts."""

    def construct(self):
        title = scene_title("Rollouts")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        prompt = text_chip(PROBLEM, font_size=24).move_to([-5.9, 0.0, 0])
        line_ys = [1.95, 0.65, -0.65, -1.95]
        start_x = -4.5
        lines = []
        for (toks, _), y in zip(ROLLOUTS, line_ys):
            row = VGroup(*(small_chip(t, font_size=23, height=0.5) for t in toks)).arrange(RIGHT, buff=0.05)
            row.move_to([0, y, 0]).align_to([start_x, 0, 0], LEFT)
            lines.append(row)
        branches = VGroup(*(grey_arrow(prompt.get_right(), row.get_left(), buff=0.1) for row in lines))
        self.play(FadeIn(prompt, shift=0.15 * RIGHT), run_time=0.5)
        die = die_icon(0.45).next_to(prompt, UP, buff=0.3)
        self.play(FadeIn(die), LaggedStart(*(GrowArrow(b) for b in branches), lag_ratio=0.15), run_time=0.6)

        # --- all four written at once, one token per step (a die roll per token)
        steps = max(len(r) for r in lines)
        for t in range(steps):
            anims = [FadeIn(r[t], shift=0.1 * DOWN, scale=1.15) for r in lines if t < len(r)]
            self.play(*anims, Rotate(die, PI / 2), run_time=0.2)
        self.play(FadeOut(die), run_time=0.3)
        self.wait(0.5)

        # --- the checker reads only the boxed answer
        chk = RoundedRectangle(width=1.15, height=line_ys[0] - line_ys[-1] + 0.8, corner_radius=0.14)
        chk.set_fill(GREY_E, 0.9).set_stroke(GREY_B, 2).move_to([5.2, np.mean(line_ys), 0])
        chk_lab = Text("checker", font_size=24).next_to(chk, UP, buff=0.12)
        chk_ref = Text(f"= {CORRECT} ?", font_size=24, fill_color=GREY_A).move_to(chk)
        self.play(FadeIn(chk), FadeIn(chk_lab), FadeIn(chk_ref), run_time=0.5)
        boxes = VGroup(*(SurroundingRectangle(r[-2], buff=0.05).set_stroke(REWARD_COLOR, 2.5) for r in lines))
        self.play(LaggedStart(*(ShowCreation(b) for b in boxes), lag_ratio=0.15), run_time=0.6)
        picked = VGroup(*(Text(ans, font_size=28, weight=BOLD).move_to(r[-2]) for (_, ans), r in zip(ROLLOUTS, lines)))
        targets = [[4.3, y, 0] for y in line_ys]
        self.play(LaggedStart(*(p.animate.move_to(tg) for p, tg in zip(picked, targets)), lag_ratio=0.12),
                  run_time=0.9)
        self.play(LaggedStart(*(p.animate.move_to([chk.get_center()[0], tg[1], 0]).set_opacity(0)
                                for p, tg in zip(picked, targets)), lag_ratio=0.1),
                  chk_ref.animate.set_opacity(0.3), run_time=0.6)

        results = VGroup()
        for (_, ans), y in zip(ROLLOUTS, line_ys):
            ok = ans == CORRECT
            mark = Text("✓" if ok else "✗", font_size=32, fill_color=RIGHT_COLOR if ok else WRONG_COLOR)
            val = Text("1" if ok else "0", font_size=32, weight=BOLD, fill_color=REWARD_COLOR if ok else GREY_B)
            results.add(VGroup(mark, val).arrange(RIGHT, buff=0.2).move_to([6.4, y, 0]))
        self.play(LaggedStart(*(FadeIn(r, shift=0.15 * RIGHT) for r in results), lag_ratio=0.2), run_time=0.9)
        self.wait(1.0)

        # --- per token, the reward is 0 until the very end
        row = lines[0]
        digit_y = line_ys[0] - 0.48
        per_tok = VGroup(*(Text("1" if k == len(row) - 1 else "0", font_size=20, weight=BOLD if k == len(row) - 1 else NORMAL,
                                fill_color=REWARD_COLOR if k == len(row) - 1 else GREY_B)
                           .move_to([c.get_center()[0], digit_y, 0]) for k, c in enumerate(row)))
        self.play(FadeOut(boxes), LaggedStart(*(FadeIn(d, scale=1.3) for d in per_tok), lag_ratio=0.06), run_time=1.2)
        self.play(per_tok[-1].animate(rate_func=there_and_back).scale(1.8), run_time=0.6)
        self.wait(0.8)

        # --- the four answers to one problem: 4 rollouts
        group = SurroundingRectangle(VGroup(*lines, per_tok), buff=0.18).set_stroke(POLICY_COLOR, 2.5)
        group_lab = Text("4 rollouts", font_size=26, fill_color=POLICY_COLOR).next_to(group, DOWN, buff=0.15)
        self.play(ShowCreation(group), FadeIn(group_lab), run_time=0.8)
        self.wait(2.0)


# ---------------------------------------------------------------------------
# 7 · Update the policy: above-average answers up, below-average down; the fork token moves most
# ---------------------------------------------------------------------------
FORK_P = (0.35, 0.45)        # after "3 +": next token "8" (right path) vs "4" (left-to-right slip), toy
FORK_P_NEW = (0.60, 0.20)
RESAMPLED = ["11", "11", "14", "11"]


class RaiseTheGood(Scene):
    """Animation only. Scores 1, 0, 1, 0; minus their mean 0.5 -> +0.5, -0.5, +0.5, -0.5: tokens of the
    above-average answers go up, the others down. Rollouts 2 and 3 share "3 +" and split at the next token
    ("8" vs "4"); that fork probability moves most when θ is updated; resampling gives 11 more often."""

    def construct(self):
        title = scene_title("Update the policy")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        line_ys = [2.0, 0.85, -0.3, -1.45]
        start_x = -5.6
        lines = VGroup()
        for (toks, _), y in zip(ROLLOUTS, line_ys):
            row = VGroup(*(small_chip(t, font_size=22, height=0.48) for t in toks)).arrange(RIGHT, buff=0.05)
            lines.add(row.move_to([0, y, 0]).align_to([start_x, 0, 0], LEFT))
        scores = [1 if ans == CORRECT else 0 for _, ans in ROLLOUTS]
        score_x, adv_x = 2.6, 4.6
        score_txt = VGroup(*(Text(str(v), font_size=30, weight=BOLD, fill_color=REWARD_COLOR if v else GREY_B)
                             .move_to([score_x, y, 0]) for v, y in zip(scores, line_ys)))
        self.play(LaggedStart(*(FadeIn(r) for r in lines), lag_ratio=0.1), FadeIn(score_txt), run_time=0.9)
        self.wait(0.5)

        # --- subtract the mean: above average -> +, below -> -
        mean = float(np.mean(scores))
        mean_lab = Text(f"mean {mean:.1f}", font_size=24, fill_color=GREY_A).next_to(score_txt, UP, buff=0.35)
        minus = VGroup(*(Text(f"− {mean:.1f}", font_size=26, fill_color=GREY_A).next_to(s, RIGHT, buff=0.3)
                         for s in score_txt))
        self.play(FadeIn(mean_lab), LaggedStart(*(FadeIn(m, shift=0.1 * LEFT) for m in minus), lag_ratio=0.1),
                  run_time=0.8)
        advs = [v - mean for v in scores]
        adv_txt = VGroup(*(Text(f"{'+' if a > 0 else '−'}{abs(a):.1f}", font_size=30, weight=BOLD,
                                fill_color=REWARD_COLOR if a > 0 else GREY_B).move_to([adv_x, y, 0])
                           for a, y in zip(advs, line_ys)))
        eq = VGroup(*(Text("=", font_size=26, fill_color=GREY_B).move_to([(m.get_right()[0] + adv_x - 0.45) / 2 + 0.1, m.get_y(), 0])
                      for m in minus))
        self.play(FadeIn(eq), LaggedStart(*(FadeIn(a, scale=1.2) for a in adv_txt), lag_ratio=0.1), run_time=0.8)

        # every token of a line gets the line's direction
        marks = VGroup()
        for row, a in zip(lines, advs):
            for c in row:
                m = Text("↑" if a > 0 else "↓", font_size=20, fill_color=REWARD_COLOR if a > 0 else GREY_B)
                marks.add(m.next_to(c, DOWN, buff=0.04))
        self.play(LaggedStart(*(FadeIn(m, shift=0.08 * (UP if m.get_fill_color() == Color(REWARD_COLOR) else DOWN))
                                for m in marks), lag_ratio=0.01), run_time=1.0)
        self.wait(1.0)

        # --- the fork: rollouts 3 (right) and 2 (slip) share "3 +", then split
        keep_good, keep_bad = lines[2], lines[1]
        self.play(FadeOut(VGroup(lines[0], lines[3], score_txt, mean_lab, minus, eq, adv_txt, marks)), run_time=0.6)
        tree_y = 0.2
        prefix = VGroup(*(small_chip(t, font_size=26, height=0.56) for t in ["3", "+"])).arrange(RIGHT, buff=0.06)
        prefix.move_to([-5.2, tree_y, 0])
        good_tail = VGroup(*(small_chip(t, font_size=26, height=0.56) for t in ROLLOUTS[2][0][2:])).arrange(RIGHT, buff=0.06)
        bad_tail = VGroup(*(small_chip(t, font_size=26, height=0.56) for t in ROLLOUTS[1][0][2:])).arrange(RIGHT, buff=0.06)
        good_tail.move_to([0, tree_y + 1.25, 0]).align_to([-3.0, 0, 0], LEFT)
        bad_tail.move_to([0, tree_y - 1.25, 0]).align_to([-3.0, 0, 0], LEFT)
        self.play(ReplacementTransform(keep_bad[:2], prefix), Transform(keep_good[:2], prefix.copy()),
                  ReplacementTransform(keep_good[2:], good_tail), ReplacementTransform(keep_bad[2:], bad_tail),
                  run_time=1.2)
        self.remove(keep_good[:2])
        self.add(prefix)

        def edge(tail, p, color):
            e = Line(prefix.get_right() + 0.08 * RIGHT, tail.get_left() + 0.08 * LEFT)
            e.set_stroke(color, 2 + 12 * p)
            lab = Text(f"{p:.2f}", font_size=26, fill_color=color).next_to(e.get_center(), UP if tail is good_tail else DOWN, buff=0.12)
            lab.shift(0.35 * LEFT)
            return VGroup(e, lab)

        e_good = edge(good_tail, FORK_P[0], GREY_A)
        e_bad = edge(bad_tail, FORK_P[1], GREY_A)
        self.play(ShowCreation(e_good[0]), ShowCreation(e_bad[0]), FadeIn(e_good[1]), FadeIn(e_bad[1]), run_time=0.7)
        res_good = Text("✓ 1", font_size=28, fill_color=RIGHT_COLOR).next_to(good_tail, RIGHT, buff=0.25)
        res_bad = Text("✗ 0", font_size=28, fill_color=WRONG_COLOR).next_to(bad_tail, RIGHT, buff=0.25)
        fork_good = SurroundingRectangle(good_tail[0], buff=0.05).set_stroke(REWARD_COLOR, 3)
        fork_bad = SurroundingRectangle(bad_tail[0], buff=0.05).set_stroke(GREY_B, 3)
        up = Text("↑", font_size=30, fill_color=REWARD_COLOR).next_to(fork_good, UP, buff=0.06)
        down = Text("↓", font_size=30, fill_color=GREY_B).next_to(fork_bad, DOWN, buff=0.06)
        self.play(FadeIn(res_good), FadeIn(res_bad), ShowCreation(fork_good), ShowCreation(fork_bad),
                  FadeIn(up), FadeIn(down), run_time=0.7)
        self.wait(0.8)

        # --- update θ: the fork probability moves
        llm = RoundedRectangle(width=2.2, height=1.5, corner_radius=0.16).set_fill(POLICY_COLOR, 0.12)
        llm.set_stroke(POLICY_COLOR, 3).move_to([5.5, 1.35, 0])
        llm_name = Text("LLM", font_size=26, weight=BOLD).move_to(llm.get_top() + 0.32 * DOWN)
        theta = weight_grid(seed=3).move_to(llm.get_center() + 0.2 * DOWN)
        theta_lab = Text("θ", font_size=28, fill_color=POLICY_COLOR).next_to(llm, LEFT, buff=0.15)
        self.play(FadeIn(VGroup(llm, llm_name, theta, theta_lab)), run_time=0.5)
        self.play(Transform(theta, weight_grid(seed=4).move_to(theta)), run_time=0.8)
        e_good2 = edge(good_tail, FORK_P_NEW[0], REWARD_COLOR)
        e_bad2 = edge(bad_tail, FORK_P_NEW[1], GREY_B)
        self.play(Transform(e_good, e_good2), Transform(e_bad, e_bad2), run_time=1.0)
        self.wait(0.8)

        # --- sample again: 11 more often
        die = die_icon(0.45).next_to(llm, DOWN, buff=0.35)
        self.play(FadeIn(die), Rotate(die, TAU), run_time=0.6)
        again = VGroup()
        for ans in RESAMPLED:
            ok = ans == CORRECT
            chip_ = small_chip(rf"\boxed{{{ans}}}", font_size=24, height=0.52)
            mark = Text("✓" if ok else "✗", font_size=28, fill_color=RIGHT_COLOR if ok else WRONG_COLOR)
            again.add(VGroup(chip_, mark).arrange(RIGHT, buff=0.12))
        again.arrange(RIGHT, buff=0.4).move_to([0.0, -2.75, 0])
        self.play(LaggedStart(*(FadeIn(a, shift=0.15 * UP) for a in again), lag_ratio=0.2), run_time=1.0)
        self.wait(2.0)


# ---------------------------------------------------------------------------
# 8 · SFT vs RL: the same operation (raise log π_θ of some tokens), different answer and weight;
#     why the reward is only a weight: the chain θ -> reward breaks at the die and at the checker
# ---------------------------------------------------------------------------
SFT_TOKENS = ["4", "×", "2", "=", "8", ",", "3", "+", "8", "=", r"\boxed{11}"]
RL_WEIGHTS = ["+0.5", "−0.5", "+0.5", "−0.5"]     # score minus mean, as in scene 7


def prob_bars(ps=(0.35, 0.2, 0.15, 0.1), height=1.0, width=0.18) -> VGroup:
    bars = VGroup(*(Rectangle(width=width, height=max(height * p / max(ps), 0.04))
                    .set_fill(POLICY_COLOR, 0.85).set_stroke(width=0) for p in ps))
    return bars.arrange(RIGHT, buff=0.06, aligned_edge=DOWN)


class SFTvsRL(Scene):
    """Animation only. SFT: a given answer, every token raised with weight 1. RL: the model's own answers,
    tokens raised or lowered by the score. Both point at one operation, raise log π_θ(tokens); they differ
    in which answer and what weight. Then the chain θ -> probabilities -> die -> answer -> checker -> 1 is
    cut at the die and at the checker, so the reward enters only as a number: loss = − reward × log π_θ(answer)."""

    def construct(self):
        title = scene_title("SFT vs. RL")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        label_x, start_x, weight_x = -6.0, -4.9, 2.5

        # --- SFT: a given answer, every token up, weight 1
        sft_y = 2.05
        sft_lab = Text("SFT", font_size=34, weight=BOLD).move_to([label_x, sft_y + 0.12, 0])
        sft_sub = Text("given answer", font_size=20, fill_color=GREY_A).next_to(sft_lab, DOWN, buff=0.08)
        sft_row = VGroup(*(small_chip(t, font_size=21, height=0.46) for t in SFT_TOKENS)).arrange(RIGHT, buff=0.05)
        sft_row.move_to([0, sft_y, 0]).align_to([start_x, 0, 0], LEFT)
        self.play(FadeIn(sft_lab), FadeIn(sft_sub), run_time=0.5)
        self.play(LaggedStart(*(FadeIn(c, shift=0.1 * RIGHT) for c in sft_row), lag_ratio=0.06), run_time=1.0)
        sft_marks = VGroup(*(Text("↑", font_size=20, fill_color=REWARD_COLOR).next_to(c, DOWN, buff=0.04)
                             for c in sft_row))
        sft_w = Text("× 1", font_size=30, weight=BOLD, fill_color=REWARD_COLOR).move_to([weight_x, sft_y, 0])
        self.play(LaggedStart(*(FadeIn(m, shift=0.08 * UP) for m in sft_marks), lag_ratio=0.04),
                  FadeIn(sft_w, scale=1.2), run_time=1.0)
        self.wait(0.8)

        sep = DashedLine([-6.6, 1.2, 0], [6.6, 1.2, 0], dash_length=0.12).set_stroke(GREY_D, 1.5)
        self.play(ShowCreation(sep), run_time=0.4)

        # --- RL: the model's own answers, up or down by the score
        rl_ys = [0.55, -0.25, -1.05, -1.85]
        rl_lab = Text("RL", font_size=34, weight=BOLD).move_to([label_x, np.mean(rl_ys) + 0.12, 0])
        rl_sub = Text("own answer", font_size=20, fill_color=GREY_A).next_to(rl_lab, DOWN, buff=0.08)
        rl_rows = VGroup()
        for (toks, _), y in zip(ROLLOUTS, rl_ys):
            row = VGroup(*(small_chip(t, font_size=19, height=0.42) for t in toks[:-1])).arrange(RIGHT, buff=0.045)
            rl_rows.add(row.move_to([0, y, 0]).align_to([start_x, 0, 0], LEFT))
        die = die_icon(0.4).next_to(rl_sub, DOWN, buff=0.25)
        self.play(FadeIn(rl_lab), FadeIn(rl_sub), FadeIn(die), run_time=0.5)
        steps = max(len(r) for r in rl_rows)
        for t in range(steps):
            self.play(*(FadeIn(r[t], scale=1.15) for r in rl_rows if t < len(r)), Rotate(die, PI / 2), run_time=0.12)
        self.play(FadeOut(die), run_time=0.3)

        rl_w = VGroup()
        rl_marks = VGroup()
        for row, w, y in zip(rl_rows, RL_WEIGHTS, rl_ys):
            good = w.startswith("+")
            col = REWARD_COLOR if good else GREY_B
            rl_w.add(Text(f"× {w}", font_size=28, weight=BOLD, fill_color=col).move_to([weight_x, y, 0]))
            for c in row:
                rl_marks.add(Text("↑" if good else "↓", font_size=17, fill_color=col).next_to(c, DOWN, buff=0.02))
        self.play(LaggedStart(*(FadeIn(w, scale=1.2) for w in rl_w), lag_ratio=0.15), run_time=0.8)
        self.play(LaggedStart(*(FadeIn(m) for m in rl_marks), lag_ratio=0.01), run_time=0.9)
        self.wait(0.8)

        # --- one shared operation
        op_box = RoundedRectangle(width=2.6, height=1.3, corner_radius=0.14).set_fill(POLICY_COLOR, 0.12)
        op_box.set_stroke(POLICY_COLOR, 3).move_to([5.25, 0.35, 0])
        op = VGroup(Text("raise", font_size=26), Tex(r"\log \pi_\theta(\text{tokens})", font_size=34))
        op.arrange(DOWN, buff=0.12).move_to(op_box)
        to_op = VGroup(grey_arrow(sft_w.get_right(), op_box.get_left() + 0.3 * UP, buff=0.15),
                       *(grey_arrow(w.get_right(), op_box.get_left() + 0.3 * DOWN, buff=0.15) for w in rl_w))
        self.play(FadeIn(op_box), FadeIn(op), LaggedStart(*(GrowArrow(a) for a in to_op), lag_ratio=0.08), run_time=1.0)
        self.wait(0.6)

        # the two differences: which answer, what weight
        ans_hl = VGroup(SurroundingRectangle(VGroup(sft_lab, sft_sub), buff=0.08),
                        SurroundingRectangle(VGroup(rl_lab, rl_sub), buff=0.08)).set_stroke(REWARD_COLOR, 2.5)
        self.play(ShowCreation(ans_hl), sft_sub.animate.set_fill(REWARD_COLOR), rl_sub.animate.set_fill(REWARD_COLOR),
                  run_time=0.6)
        self.wait(0.8)
        w_hl = VGroup(SurroundingRectangle(sft_w, buff=0.1),
                      SurroundingRectangle(rl_w, buff=0.1)).set_stroke(REWARD_COLOR, 2.5)
        rl_w_lab = Text("× reward", font_size=22, fill_color=REWARD_COLOR).next_to(w_hl[1], DOWN, buff=0.1)
        self.play(ReplacementTransform(ans_hl, w_hl), sft_sub.animate.set_fill(GREY_A), rl_sub.animate.set_fill(GREY_A),
                  FadeIn(rl_w_lab), run_time=0.7)
        self.wait(1.5)

        # --- why the reward is only a weight: the chain breaks twice
        everything = VGroup(sft_lab, sft_sub, sft_row, sft_marks, sft_w, sep, rl_lab, rl_sub, rl_rows, rl_marks,
                            rl_w, op_box, op, to_op, w_hl, rl_w_lab)
        self.play(FadeOut(everything), run_time=0.6)

        chain_y = 1.0
        theta = weight_grid(seed=3).move_to([-5.4, chain_y, 0])
        theta_lab = Tex(r"\theta", font_size=40, fill_color=POLICY_COLOR).next_to(theta, UP, buff=0.15)
        bars = prob_bars().move_to([-3.1, chain_y, 0])
        die2 = die_icon(0.55).move_to([-1.0, chain_y, 0])
        ans = small_chip(r"\boxed{11}", font_size=26, height=0.56).move_to([1.15, chain_y, 0])
        chk = checker_box().move_to([3.55, chain_y, 0])
        one = Text("1", font_size=40, weight=BOLD, fill_color=REWARD_COLOR).move_to([5.75, chain_y, 0])
        nodes = [theta, bars, die2, ans, chk, one]
        links = [grey_arrow(a.get_right(), b.get_left(), buff=0.18) for a, b in zip(nodes, nodes[1:])]
        self.play(FadeIn(theta), FadeIn(theta_lab), run_time=0.4)
        for link, node in zip(links, nodes[1:]):
            self.play(GrowArrow(link), FadeIn(node, shift=0.1 * RIGHT), run_time=0.4)
        self.wait(0.4)

        cuts = VGroup()
        for k in (2, 4):     # die -> answer (sampling), checker -> 1 (right or wrong, nothing between)
            scissors = Text("✂", font_size=40, fill_color=WRONG_COLOR).move_to(links[k].get_center() + 0.45 * UP)
            cuts.add(scissors)
            self.play(FadeIn(scissors, scale=1.4), links[k].animate.set_fill(WRONG_COLOR, 0.35), run_time=0.5)
        self.wait(0.8)

        # the reward is just a number in front; the derivative goes through log π_θ only
        loss = VGroup(Tex(r"\text{loss} = -", font_size=46),
                      Tex(r"\text{reward}", font_size=46, fill_color=REWARD_COLOR),
                      Tex(r"\times", font_size=46),
                      Tex(r"\log \pi_\theta(\text{answer})", font_size=46, fill_color=POLICY_COLOR))
        loss.arrange(RIGHT, buff=0.18).move_to([0, -1.6, 0])
        self.play(FadeIn(loss[0]), FadeIn(loss[2]), FadeIn(loss[3]), run_time=0.7)
        one_copy = one.copy()
        self.play(one_copy.animate.move_to(loss[1]).set_opacity(0), FadeIn(loss[1]), run_time=0.8)
        grad = Arrow(loss[3].get_top() + 0.1 * UP, theta.get_bottom() + 0.15 * DOWN, path_arc=-0.6,
                     thickness=5, tip_width_ratio=3.5, fill_color=POLICY_COLOR)
        self.play(GrowArrow(grad), run_time=0.9)
        self.play(loss[3].animate(rate_func=there_and_back).scale(1.12), run_time=0.6)
        self.wait(2.5)


# ---------------------------------------------------------------------------
# 9 · The training loop: sample -> score -> update, then again with the updated model (on-policy)
# ---------------------------------------------------------------------------
BATCHES = [   # (problem, right answer, four sampled answers); wrong ones are order-of-operations slips
    [("3 + 4 × 2", "11", ["11", "14", "11", "14"]),
     ("12 − 6 ÷ 3", "10", ["2", "10", "2", "2"]),
     ("2 × (5 + 1)", "12", ["12", "11", "11", "12"])],
    [("9 − 3 × 2", "3", ["3", "3", "12", "3"]),
     ("8 ÷ 2 + 2", "6", ["6", "2", "6", "6"]),
     ("5 + 2 × 3", "11", ["11", "21", "21", "11"])],
]


class TrainingLoop(Scene):
    """Animation only. A batch of three problems; the LLM samples four answers per problem; the checker
    scores them (5 of 12 right); the weights are updated; the updated LLM samples answers for the next batch
    (8 of 12 right) and the loop goes round again."""

    def construct(self):
        title = scene_title("The training loop")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        row_ys = [1.3, 0.2, -0.9]
        card_x, llm_x, ans_x0, ans_dx, chk_x = -5.5, -2.5, 0.15, 0.85, 4.75

        def cards_for(batch):
            return VGroup(*(text_chip(f"{p} = ?", font_size=22).move_to([card_x, y, 0])
                            for (p, _, _), y in zip(batch, row_ys)))

        cards = cards_for(BATCHES[0])
        llm = RoundedRectangle(width=1.9, height=1.6, corner_radius=0.16).set_fill(POLICY_COLOR, 0.12)
        llm.set_stroke(POLICY_COLOR, 3).move_to([llm_x, np.mean(row_ys), 0])
        llm_name = Text("LLM", font_size=26, weight=BOLD).move_to(llm.get_top() + 0.3 * DOWN)
        theta = weight_grid(seed=3).move_to(llm.get_center() + 0.2 * DOWN)
        theta_lab = Tex(r"\theta", font_size=34, fill_color=POLICY_COLOR).next_to(llm, UP, buff=0.12)
        chk = RoundedRectangle(width=1.2, height=row_ys[0] - row_ys[-1] + 0.9, corner_radius=0.14)
        chk.set_fill(GREY_E, 0.9).set_stroke(GREY_B, 2).move_to([chk_x, np.mean(row_ys), 0])
        chk_lab = Text("checker", font_size=22).move_to(chk)
        self.play(LaggedStart(*(FadeIn(c, shift=0.15 * RIGHT) for c in cards), lag_ratio=0.15),
                  FadeIn(VGroup(llm, llm_name, theta, theta_lab)), FadeIn(VGroup(chk, chk_lab)), run_time=0.9)

        into = VGroup(*(grey_arrow(c.get_right(), llm.get_left(), buff=0.12) for c in cards))
        out = VGroup(*(grey_arrow(llm.get_right(), [ans_x0 - 0.45, y, 0], buff=0.12) for y in row_ys))
        to_chk = grey_arrow([ans_x0 + 3 * ans_dx + 0.45, np.mean(row_ys), 0], chk.get_left(), buff=0.12)
        sample_lab = Text("sample", font_size=24, fill_color=POLICY_COLOR).next_to(out[0], UP, buff=0.12)
        score_lab = Text("score", font_size=24, fill_color=GREY_A).next_to(to_chk, UP, buff=0.5)
        back = Arrow(chk.get_bottom() + 0.1 * DOWN, llm.get_bottom() + 0.1 * DOWN, path_arc=-1.1,
                     thickness=4, tip_width_ratio=3.5, fill_color=REWARD_COLOR)
        update_lab = Text("update", font_size=24, fill_color=REWARD_COLOR).next_to(back, DOWN, buff=0.1)
        count = Text("", font_size=26)

        def run_round(batch, theta_seed, first):
            nonlocal count
            # sample: four answers per problem from the current LLM
            die = die_icon(0.4).move_to(llm.get_corner(DL) + np.array([-0.15, -0.4, 0]))
            anims = [GrowArrow(a) for a in into] + [GrowArrow(a) for a in out] if first else []
            self.play(*anims, FadeIn(die), FadeIn(sample_lab) if first else Indicate(sample_lab, color=POLICY_COLOR),
                      run_time=0.6)
            rows = VGroup()
            for (_, _, answers), y in zip(batch, row_ys):
                rows.add(VGroup(*(small_chip(a, font_size=24, height=0.5).move_to([ans_x0 + k * ans_dx, y, 0])
                                  for k, a in enumerate(answers))))
            for k in range(4):
                self.play(*(FadeIn(r[k], shift=0.1 * RIGHT, scale=1.15) for r in rows), Rotate(die, PI / 2),
                          run_time=0.22)
            self.play(FadeOut(die), run_time=0.2)

            # score: right / wrong, and how many of the twelve
            self.play(*([GrowArrow(to_chk), FadeIn(score_lab)] if first else [Indicate(score_lab, color=WHITE)]),
                      run_time=0.5)
            recolor = []
            n_right = 0
            for (_, right, answers), r in zip(batch, rows):
                for a, chip_ in zip(answers, r):
                    ok = a == right
                    n_right += ok
                    col = RIGHT_COLOR if ok else WRONG_COLOR
                    recolor.append(chip_[0].animate.set_stroke(col, 2.5).set_fill(col, 0.25))
            new_count = Text(f"{n_right} / 12", font_size=28, weight=BOLD, fill_color=RIGHT_COLOR)
            new_count.move_to([ans_x0 + 1.5 * ans_dx, row_ys[0] + 0.95, 0])
            self.play(LaggedStart(*recolor, lag_ratio=0.04),
                      FadeIn(new_count) if first else Transform(count, new_count), run_time=1.0)
            if first:
                count = new_count
            self.wait(0.5)

            # update: the scores go back into the weights
            self.play(*([GrowArrow(back), FadeIn(update_lab)] if first else [Indicate(update_lab, color=REWARD_COLOR)]),
                      run_time=0.7)
            self.play(Transform(theta, weight_grid(seed=theta_seed).move_to(theta)),
                      llm.animate(rate_func=there_and_back).set_stroke(REWARD_COLOR, 5), run_time=0.8)
            return rows

        rows1 = run_round(BATCHES[0], theta_seed=4, first=True)
        self.wait(0.6)

        # next batch, sampled by the updated model
        cards2 = cards_for(BATCHES[1])
        self.play(FadeOut(rows1, shift=0.2 * RIGHT), *(Transform(a, b) for a, b in zip(cards, cards2)),
                  count.animate.set_opacity(0.3), run_time=0.6)
        run_round(BATCHES[1], theta_seed=5, first=False)
        self.wait(2.0)


# ---------------------------------------------------------------------------
# 10 · Recap: the RL words and what they are for an LLM; two questions for the next videos
# ---------------------------------------------------------------------------
RECAP_ROWS = [
    ("state", "text so far"),
    ("action", "next token"),
    ("policy", None),                 # π_θ, the LLM itself (Tex)
    ("episode", "rollout"),
    ("environment", "append + checker"),
    ("reward", "1 / 0 at the end"),
]


class RLRecap(Scene):
    """Animation only. A two-column table, general RL word -> what it is for an LLM; then two open
    questions: how much to raise a token, and what to raise when all four answers are wrong."""

    def construct(self):
        title = scene_title("Recap")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=0.8)

        term_x, arrow_x, mean_x = -0.7, 0.0, 0.7
        head_y, row_y0, row_dy = 2.45, 1.85, 0.5
        h_rl = Text("RL", font_size=30, weight=BOLD, fill_color=GREY_A)
        h_rl.move_to([0, head_y, 0]).align_to([term_x, 0, 0], RIGHT)
        h_llm = Text("LLM", font_size=30, weight=BOLD, fill_color=POLICY_COLOR)
        h_llm.move_to([0, head_y, 0]).align_to([mean_x, 0, 0], LEFT)
        rule = Line([-3.6, head_y - 0.3, 0], [4.2, head_y - 0.3, 0]).set_stroke(GREY_D, 1.5)
        self.play(FadeIn(h_rl), FadeIn(h_llm), ShowCreation(rule), run_time=0.6)

        rows = VGroup()
        for k, (term, meaning) in enumerate(RECAP_ROWS):
            y = row_y0 - k * row_dy
            t = Text(term, font_size=28, fill_color=GREY_A).move_to([0, y, 0]).align_to([term_x, 0, 0], RIGHT)
            arr = Text("→", font_size=26, fill_color=GREY_B).move_to([arrow_x, y, 0])
            if meaning is None:
                m = VGroup(Tex(r"\pi_\theta", font_size=36, fill_color=POLICY_COLOR),
                           Text("= the LLM", font_size=28)).arrange(RIGHT, buff=0.15)
            else:
                col = REWARD_COLOR if term == "reward" else WHITE
                m = Text(meaning, font_size=28, fill_color=col)
            m.move_to([0, y, 0]).align_to([mean_x, 0, 0], LEFT)
            rows.add(VGroup(t, arr, m))
        for r in rows:
            self.play(FadeIn(r[0], shift=0.1 * RIGHT), FadeIn(r[1]), FadeIn(r[2], shift=0.1 * LEFT), run_time=0.45)
        self.wait(1.2)

        # --- two open questions
        sep = DashedLine([-6.4, -1.15, 0], [6.4, -1.15, 0], dash_length=0.12).set_stroke(GREY_D, 1.5)
        self.play(ShowCreation(sep), rows.animate.set_opacity(0.55), run_time=0.5)

        # 1) how much to raise?
        q1 = Text("how much to raise?", font_size=28).move_to([-3.4, -1.65, 0])
        base = Line([-4.4, -3.35, 0], [-2.4, -3.35, 0]).set_stroke(GREY_C, 2)
        bar = Rectangle(width=0.55, height=0.6).set_fill(POLICY_COLOR, 0.85).set_stroke(width=0)
        bar.next_to(base, UP, buff=0).shift(0.45 * LEFT)
        ghost = Rectangle(width=0.55, height=1.25).set_fill(opacity=0).set_stroke(GREY_B, 1.5, opacity=0.7)
        ghost.next_to(base, UP, buff=0).match_x(bar)
        up = Text("↑", font_size=34, fill_color=REWARD_COLOR).next_to(bar, RIGHT, buff=0.25).shift(0.15 * UP)
        qm = Text("?", font_size=40, weight=BOLD, fill_color=REWARD_COLOR).next_to(up, RIGHT, buff=0.2)
        self.play(FadeIn(q1), ShowCreation(base), FadeIn(bar), run_time=0.6)
        self.play(ShowCreation(ghost), FadeIn(up, shift=0.1 * UP), FadeIn(qm, scale=1.3), run_time=0.7)
        self.play(bar.animate(rate_func=there_and_back).stretch_to_fit_height(1.25, about_edge=DOWN), run_time=1.0)

        # 2) all four answers wrong: what to raise?
        q2 = Text("all wrong → ?", font_size=28).move_to([3.2, -1.65, 0])
        wrong = VGroup()
        for _ in range(4):
            c = small_chip(r"\boxed{14}", font_size=22, height=0.46)
            x = Text("✗", font_size=24, fill_color=WRONG_COLOR)
            wrong.add(VGroup(c, x).arrange(RIGHT, buff=0.1))
        wrong.arrange_in_grid(2, 2, h_buff=0.4, v_buff=0.2).move_to([3.2, -2.65, 0])
        zeros = Text("0  0  0  0", font_size=26, weight=BOLD, fill_color=GREY_B).next_to(wrong, RIGHT, buff=0.35)
        self.play(FadeIn(q2), LaggedStart(*(FadeIn(w, shift=0.1 * UP) for w in wrong), lag_ratio=0.15), run_time=0.9)
        self.play(FadeIn(zeros, shift=0.1 * LEFT), run_time=0.5)
        qm2 = Text("?", font_size=56, weight=BOLD, fill_color=REWARD_COLOR).next_to(zeros, RIGHT, buff=0.3)
        self.play(FadeIn(qm2, scale=1.5), run_time=0.5)
        self.wait(2.5)
