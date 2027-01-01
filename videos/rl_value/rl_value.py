"""
Return, value, advantage in an LLM.  RL series, part 2.

Scene plan and narration drafts: videos/rl_value/PLAN.md
On screen: a title per scene plus the labels the animation needs; the narration explains.
The video stands alone: nothing on screen refers to earlier videos (the toy numbers match them).

Render:
    manimgl videos/rl_value/rl_value.py ValueTitle -w --hd   # or ReturnInLLM, ...
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manimlib import *

# shared pieces of part 1 (same palette, chips, checker)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rl_intro"))
from rl_intro import (  # noqa: E402
    POLICY_COLOR, REWARD_COLOR, RIGHT_COLOR, WRONG_COLOR, PROBLEM,
    scene_title, text_chip, llm_box, grey_arrow, small_chip, token_chip, checker_box, die_icon, weight_grid,
)

VALUE_COLOR = BLUE_C           # value V, Q: kept apart from the reward (yellow)
TITLE = "Return, value, advantage"
RIGHT_ANSWER = ["3", "+", "8", "=", r"\boxed{11}"]


# ---------------------------------------------------------------------------
# 1 · Title + the setting: the LLM writes an answer token by token, the checker gives 1 at the end;
#     RL raises every token of it by the same amount: did every token earn it equally?
# ---------------------------------------------------------------------------
class ValueTitle(Scene):
    """Animation only. Title; problem -> LLM -> the answer written token by token (state = text so far,
    action = the next token) -> checker ✓ 1; an equal ↑ under every token, then a "?" over each."""

    def construct(self):
        title = Text(TITLE, font_size=50, weight=BOLD, t2c={"value": VALUE_COLOR}).to_edge(UP, buff=0.6)
        self.play(Write(title), run_time=1.2)
        self.wait(0.3)

        row_y = -0.1
        problem = text_chip(PROBLEM, font_size=26).move_to([-5.45, row_y, 0])
        llm = llm_box(width=1.6, height=1.0).move_to([-2.85, row_y, 0])
        to_llm = grey_arrow(problem.get_right(), llm.get_left(), buff=0.12)
        answer = VGroup(*(token_chip(t, font_size=28) for t in RIGHT_ANSWER)).arrange(RIGHT, buff=0.1)
        answer.move_to([0, row_y, 0]).align_to([-1.25, 0, 0], LEFT)
        to_ans = grey_arrow(llm.get_right(), answer.get_left(), buff=0.12)
        self.play(FadeIn(problem, shift=0.15 * RIGHT), run_time=0.4)
        self.play(GrowArrow(to_llm), FadeIn(llm), GrowArrow(to_ans), run_time=0.6)

        # --- written token by token: the text so far is the state, the new token the action
        def state_box(k):
            return SurroundingRectangle(answer[:k + 1], buff=0.1).set_stroke(GREY_A, 2)

        def action_lab(k):
            return Text("action", font_size=20, fill_color=POLICY_COLOR).next_to(answer[k], UP, buff=0.14)

        box = state_box(0)
        act = action_lab(0)
        state_lab = Text("state", font_size=20, fill_color=GREY_A)
        state_lab.add_updater(lambda m: m.next_to(box, DOWN, buff=0.1).align_to(box, LEFT))
        for k, tok in enumerate(answer):
            anims = [FadeIn(tok, shift=0.25 * DOWN, scale=1.2)]
            if k == 0:
                anims += [ShowCreation(box), FadeIn(act), FadeIn(state_lab)]
            else:
                anims += [Transform(box, state_box(k)), Transform(act, action_lab(k))]
            self.play(*anims, run_time=0.55)
        self.wait(0.3)
        state_lab.clear_updaters()
        self.play(FadeOut(VGroup(box, act, state_lab)), run_time=0.4)

        # --- the checker, once at the end
        chk = checker_box().move_to([4.15, row_y, 0])
        to_chk = grey_arrow(answer.get_right(), chk.get_left(), buff=0.12)
        self.play(GrowArrow(to_chk), FadeIn(chk, shift=0.15 * LEFT), run_time=0.6)
        result = VGroup(Text("✓", font_size=36, fill_color=RIGHT_COLOR),
                        Text("1", font_size=36, weight=BOLD, fill_color=REWARD_COLOR)).arrange(RIGHT, buff=0.2)
        result.next_to(chk, RIGHT, buff=0.3)
        self.play(FadeIn(result, scale=1.3), run_time=0.5)
        self.wait(0.4)

        # --- RL raises every token of it, all by the same amount ...
        ups = VGroup(*(Text("↑", font_size=34, fill_color=REWARD_COLOR).next_to(t, DOWN, buff=0.12) for t in answer))
        self.play(LaggedStart(*(FadeIn(u, shift=0.15 * UP) for u in ups), lag_ratio=0.1), run_time=0.8)
        self.wait(0.3)
        # ... but did every token earn it equally?
        qs = VGroup(*(Text("?", font_size=34, weight=BOLD, fill_color=VALUE_COLOR).next_to(t, UP, buff=0.14)
                      for t in answer))
        self.play(LaggedStart(*(FadeIn(q, scale=1.5) for q in qs), lag_ratio=0.2), run_time=1.2)
        self.wait(1.8)


# ---------------------------------------------------------------------------
# 2 · Return: the sum of the rewards from here to the end. With one reward at the end, every token's
#     return is the final score: 1, 1, ..., 1 for the right answer and 0, ..., 0 for the wrong one
# ---------------------------------------------------------------------------
WRONG_ANSWER = ["3", "+", "4", "=", "7", ",", "7", "×", "2", "=", r"\boxed{14}"]


class ReturnInLLM(Scene):
    """Animation only. Right answer with per-token rewards 0, ..., 0, 1; for each token a brace from it to
    the end sums to G = 1. The wrong answer gives G = 0 everywhere. The shared start "3 +" gets G = 1 in one
    answer and 0 in the other: the return cannot tell which token did the work."""

    def construct(self):
        title = scene_title("Return")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        start_x, label_x = -4.6, -5.75
        chip = dict(font_size=26, height=0.55)

        def build(tokens, tok_y, rewards, g_vals, g_color):
            row = VGroup(*(small_chip(t, **chip) for t in tokens + ["<eos>"])).arrange(RIGHT, buff=0.1)
            row.move_to([0, tok_y, 0]).align_to([start_x, 0, 0], LEFT)
            rew = VGroup(*(Text(str(r), font_size=26, weight=BOLD if r else NORMAL,
                                fill_color=REWARD_COLOR if r else GREY_B).move_to([c.get_x(), tok_y - 0.7, 0])
                           for r, c in zip(rewards, row)))
            gs = VGroup(*(Text(str(g), font_size=28, weight=BOLD, fill_color=g_color).move_to([c.get_x(), tok_y + 0.72, 0])
                          for g, c in zip(g_vals, row)))
            return row, rew, gs

        n_r = len(RIGHT_ANSWER) + 1
        r_row, r_rew, r_g = build(RIGHT_ANSWER, 1.3, [0] * (n_r - 1) + [1], [1] * n_r, REWARD_COLOR)
        n_w = len(WRONG_ANSWER) + 1
        w_row, w_rew, w_g = build(WRONG_ANSWER, -1.35, [0] * n_w, [0] * n_w, GREY_B)

        rew_lab = Text("reward", font_size=22, fill_color=GREY_A).move_to([label_x, r_rew.get_y(), 0])
        g_lab = Text("G", font_size=30, weight=BOLD, fill_color=REWARD_COLOR).move_to([label_x, r_g.get_y(), 0])
        ok = Text("✓", font_size=32, fill_color=RIGHT_COLOR).next_to(r_row, RIGHT, buff=0.3)
        self.play(LaggedStart(*(FadeIn(c, shift=0.1 * DOWN) for c in r_row), lag_ratio=0.08), FadeIn(ok), run_time=1.0)
        self.play(LaggedStart(*(FadeIn(r, scale=1.3) for r in r_rew), lag_ratio=0.08), FadeIn(rew_lab), run_time=0.9)
        self.wait(0.5)

        # --- from each token: add up every reward from here to the end
        brace = None
        for k in range(n_r):
            b = Brace(r_rew[k:], DOWN, buff=0.08).set_fill(REWARD_COLOR, 0.9)
            rt = 0.8 if k < 2 else 0.45
            anims = [FadeIn(r_g[k], shift=0.1 * UP)]
            anims.append(FadeIn(b) if brace is None else Transform(brace, b))
            if k == 0:
                anims.append(FadeIn(g_lab))
            self.play(*anims, run_time=rt)
            if brace is None:
                brace = b
            self.wait(0.15 if k < 2 else 0.05)
        self.play(FadeOut(brace), run_time=0.3)

        # --- the wrong answer: every return is 0
        bad = Text("✗", font_size=32, fill_color=WRONG_COLOR).next_to(w_row, RIGHT, buff=0.3)
        self.play(LaggedStart(*(FadeIn(c, shift=0.1 * DOWN) for c in w_row), lag_ratio=0.05), FadeIn(bad), run_time=1.0)
        w_rew_lab = rew_lab.copy().set_y(w_rew.get_y())
        w_g_lab = g_lab.copy().set_fill(GREY_B).set_y(w_g.get_y())
        self.play(FadeIn(w_rew), FadeIn(w_rew_lab), run_time=0.5)
        w_brace = Brace(w_rew, DOWN, buff=0.08).set_fill(GREY_B, 0.9)
        self.play(FadeIn(w_brace), FadeIn(w_g_lab),
                  LaggedStart(*(FadeIn(g, shift=0.1 * UP) for g in w_g), lag_ratio=0.05), run_time=1.0)
        self.play(FadeOut(w_brace), run_time=0.3)
        self.wait(0.4)

        # --- the same start "3 +": 1 in one answer, 0 in the other
        frames = VGroup(*(SurroundingRectangle(VGroup(row[k], g[k]), buff=0.08).set_stroke(WRONG_COLOR, 3)
                          for row, g in ((r_row, r_g), (w_row, w_g)) for k in (0, 1)))
        self.play(LaggedStart(*(ShowCreation(f) for f in frames), lag_ratio=0.1), run_time=0.8)
        self.play(*(g.animate(rate_func=there_and_back).scale(1.5) for g in (r_g[0], r_g[1], w_g[0], w_g[1])),
                  run_time=0.7)
        self.wait(0.6)
        # and the token that decided it gets the same 1 as the filler around it
        others = VGroup(*(SurroundingRectangle(VGroup(r_row[k], r_g[k]), buff=0.08).set_stroke(GREY_A, 2.5)
                          for k in (2, 3)))
        self.play(ReplacementTransform(frames, others), run_time=0.7)
        self.wait(2.0)


# ---------------------------------------------------------------------------
# 3 · Value: from this prefix, keep writing many times and count how often it ends right
# ---------------------------------------------------------------------------
# 20 continuations of "3 +": 7 start with "8" (all right), 9 with "4" (all wrong), 4 with something else
# (1 right) -> 8 / 20 = 0.4
CONTINUATIONS = ([("8", "11")] * 7 + [("4", "14")] * 9 + [("(", "11")] + [("(", "14")] * 3)
CONT_ORDER = [0, 7, 16, 8, 1, 9, 17, 10, 2, 11, 3, 12, 18, 4, 13, 5, 19, 14, 6, 15]   # shuffled for display


def state_block(tokens, font_size=22, chip_font=24) -> VGroup:
    """Problem chip over the answer-so-far tokens, in a blue 'state' box. [box, problem, tokens]."""
    prob = text_chip(PROBLEM, font_size=font_size)
    toks = VGroup(*(small_chip(t, font_size=chip_font, height=0.5) for t in tokens)).arrange(RIGHT, buff=0.08)
    inner = VGroup(prob, toks).arrange(DOWN, buff=0.18) if tokens else VGroup(prob)
    if tokens:
        toks.align_to(prob, LEFT)
    box = SurroundingRectangle(inner, buff=0.18).set_stroke(VALUE_COLOR, 2.5)
    return VGroup(box, prob, toks)


class ValueOfPrefix(Scene):
    """Animation only. State = problem + "3 +"; keep writing from it 20 times (a die per batch); 8 of the 20
    end in \\boxed{11} -> 8 / 20 -> V = 0.4. The same way: problem only -> 0.5, "3 + 8" -> 0.95."""

    def construct(self):
        title = scene_title("Value")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        st = state_block(["3", "+"]).move_to([-5.0, 0.4, 0])
        st_lab = Text("state", font_size=22, fill_color=VALUE_COLOR).next_to(st, DOWN, buff=0.12)
        self.play(FadeIn(st[1:]), run_time=0.6)
        self.play(ShowCreation(st[0]), FadeIn(st_lab), run_time=0.6)
        self.wait(0.4)

        # --- 20 continuations, two columns of ten
        col_x, top_y, dy = [-2.3, 1.85], 2.3, 0.46
        lines = VGroup()
        for i, k in enumerate(CONT_ORDER):
            first, ans = CONTINUATIONS[k]
            chips = VGroup(small_chip(first, font_size=21, height=0.38), small_chip("…", font_size=21, height=0.38),
                           small_chip(rf"\boxed{{{ans}}}", font_size=21, height=0.38)).arrange(RIGHT, buff=0.05)
            c, r = divmod(i, 10)
            lines.add(chips.move_to([0, top_y - r * dy, 0]).align_to([col_x[c], 0, 0], LEFT))
        die = die_icon(0.45).next_to(st, UP, buff=0.3)
        fan = VGroup(grey_arrow(st.get_right(), [col_x[0] - 0.15, top_y - 4.5 * dy, 0], buff=0.12))
        self.play(FadeIn(die), GrowArrow(fan[0]), run_time=0.5)
        for b in range(5):
            batch = [lines[j] for j in range(20) if j % 5 == b]
            self.play(*(FadeIn(l, shift=0.15 * RIGHT) for l in batch), Rotate(die, PI / 2), run_time=0.55)
        self.play(FadeOut(die), run_time=0.3)

        # --- check each ending: 8 of 20 right
        marks = VGroup()
        recolor = []
        for i, k in enumerate(CONT_ORDER):
            ok = CONTINUATIONS[k][1] == "11"
            marks.add(Text("✓" if ok else "✗", font_size=22, fill_color=RIGHT_COLOR if ok else WRONG_COLOR)
                      .next_to(lines[i], RIGHT, buff=0.15))
            if ok:
                recolor.append(lines[i][2][0].animate.set_stroke(REWARD_COLOR, 2.5).set_fill(REWARD_COLOR, 0.25))
        self.play(LaggedStart(*(FadeIn(m, scale=1.3) for m in marks), lag_ratio=0.04), run_time=1.2)
        self.play(*recolor, run_time=0.6)
        count = Text("8 / 20", font_size=44, weight=BOLD, fill_color=REWARD_COLOR).move_to([5.6, 0.4, 0])
        self.play(FadeIn(count, scale=1.2), run_time=0.6)
        self.wait(0.8)

        # --- the fraction is the value of this state
        v = Tex(r"V = 0.4", font_size=44, fill_color=VALUE_COLOR).next_to(st, UP, buff=0.3)
        self.play(TransformFromCopy(count, v), run_time=0.9)
        self.wait(0.8)

        # --- the same for two other states
        self.play(FadeOut(VGroup(lines, marks, count, fan)), run_time=0.5)
        targets = [(-4.6, []), (0.0, ["3", "+"]), (4.6, ["3", "+", "8"])]
        values = ["0.5", "0.4", "0.95"]
        row_y = -0.3
        mid = VGroup(st, st_lab, v)
        self.play(mid.animate.shift(np.array([targets[1][0], row_y, 0]) - st.get_center()), run_time=0.8)
        others = VGroup()
        for (x, toks), val in ((targets[0], values[0]), (targets[2], values[2])):
            b = state_block(toks).move_to([x, row_y, 0])
            b.shift((st[0].get_top()[1] - b[0].get_top()[1]) * UP)     # top-align with the middle state
            lab = Text("state", font_size=22, fill_color=VALUE_COLOR).next_to(b, DOWN, buff=0.12)
            vv = Tex(rf"V = {val}", font_size=44, fill_color=VALUE_COLOR).next_to(b, UP, buff=0.3)
            others.add(VGroup(b, lab, vv))
        for o in others:
            self.play(FadeIn(o[0]), FadeIn(o[1]), run_time=0.6)
            self.play(FadeIn(o[2], shift=0.1 * UP), run_time=0.5)
        # line the three V labels up
        y = max(v.get_y(), *(o[2].get_y() for o in others))
        self.play(v.animate.set_y(y), *(o[2].animate.set_y(y) for o in others), run_time=0.4)
        self.wait(2.5)


# ---------------------------------------------------------------------------
# 4 · Value along an answer: V after each token; flat where a token changes nothing, a jump at "8",
#     a drop at "4"
# ---------------------------------------------------------------------------
V_RIGHT = [0.5, 0.4, 0.4, 0.95, 0.95, 1.0]                                   # start, then after each token
V_WRONG = [0.5, 0.4, 0.4, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.0]


class ValueCurve(Scene):
    """Animation only. A 0–1 axis "V" over token slots. The right answer "3 + 8 = \\boxed{11}" is written one
    token at a time and its value traced in blue: 0.5 -> 0.4 -> 0.4 -> 0.95 -> 0.95 -> 1. The wrong answer
    "3 + 4 = 7 , 7 × 2 = \\boxed{14}" in grey: the same until "+", then 0.05 after "4", 0 at the end."""

    def construct(self):
        title = scene_title("Value along an answer")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        x0, dx = -5.0, 0.93
        y0, y1 = -1.45, 2.05                      # V = 0 and V = 1
        right_y, wrong_y = -2.2, -2.9

        def pt(slot, v):
            return np.array([x0 + slot * dx, y0 + v * (y1 - y0), 0])

        axis = Line([x0 - 0.55, y0, 0], [x0 - 0.55, y1 + 0.25, 0]).set_stroke(GREY_B, 2)
        grid = VGroup(*(DashedLine([x0 - 0.55, y, 0], [x0 + 11 * dx + 0.4, y, 0], dash_length=0.08)
                        .set_stroke(GREY_D, 1) for y in (y0, y1)))
        ticks = VGroup(Text("0", font_size=22, fill_color=GREY_B).next_to([x0 - 0.55, y0, 0], LEFT, buff=0.12),
                       Text("1", font_size=22, fill_color=GREY_B).next_to([x0 - 0.55, y1, 0], LEFT, buff=0.12))
        v_lab = Text("V", font_size=32, weight=BOLD, fill_color=VALUE_COLOR).next_to(axis, UP, buff=0.08)
        start_lab = Text("prompt", font_size=18, fill_color=GREY_A).move_to([x0, right_y, 0])
        self.play(ShowCreation(axis), FadeIn(grid), FadeIn(ticks), FadeIn(v_lab), run_time=0.7)

        def curve(tokens, values, color, row_y, numbered, tok_rt):
            chips = VGroup(*(small_chip(t, font_size=22, height=0.46) for t in tokens))
            for k, c in enumerate(chips, start=1):
                c.move_to([x0 + k * dx, row_y, 0])
            if tokens[-1].startswith("\\boxed"):                   # wide last chip: keep its left edge in the slot
                chips[-1].align_to([x0 + len(tokens) * dx - 0.38, 0, 0], LEFT)
            dots = VGroup(*(Dot(pt(k, v), radius=0.07, fill_color=color) for k, v in enumerate(values)))
            segs = VGroup(*(Line(pt(k, values[k]), pt(k + 1, values[k + 1])).set_stroke(color, 4)
                            for k in range(len(values) - 1)))
            nums = VGroup()
            for k in numbered:
                n = Text(f"{values[k]:g}", font_size=24, weight=BOLD, fill_color=color)
                n.next_to(dots[k], UP if color == VALUE_COLOR else DOWN, buff=0.12)
                if color != VALUE_COLOR and 0 < k < len(values) - 1:
                    n.shift(0.38 * RIGHT)                              # clear of the fork line
                nums.add(n)
            return chips, dots, segs, nums, numbered

        # --- the right answer, one token at a time
        r_chips, r_dots, r_segs, r_nums, r_numbered = curve(["3", "+", "8", "=", r"\boxed{11}"], V_RIGHT,
                                                            VALUE_COLOR, right_y, [0, 1, 3, 5], 0.0)
        self.play(FadeIn(start_lab), FadeIn(r_dots[0], scale=1.5), FadeIn(r_nums[0]), run_time=0.6)
        for k in range(1, len(V_RIGHT)):
            anims = [FadeIn(r_chips[k - 1], shift=0.15 * DOWN), ShowCreation(r_segs[k - 1]), FadeIn(r_dots[k])]
            if k in r_numbered:
                anims.append(FadeIn(r_nums[r_numbered.index(k)], scale=1.3))
            self.play(*anims, run_time=1.0 if k == 3 else 0.7)
            if k == 3:
                self.play(r_dots[3].animate(rate_func=there_and_back).scale(2.0), run_time=0.5)
        ok = Text("✓", font_size=30, fill_color=RIGHT_COLOR).next_to(r_dots[-1], RIGHT, buff=0.15)
        self.play(FadeIn(ok, scale=1.3), run_time=0.4)
        self.wait(0.6)

        # --- the wrong answer on the same axis
        w_chips, w_dots, w_segs, w_nums, w_numbered = curve(["3", "+", "4", "=", "7", ",", "7", "×", "2", "=",
                                                             r"\boxed{14}"], V_WRONG, GREY_B, wrong_y, [3, 11], 0.0)
        self.play(FadeIn(w_dots[0]), run_time=0.2)
        for k in range(1, len(V_WRONG)):
            anims = [FadeIn(w_chips[k - 1], shift=0.15 * DOWN), ShowCreation(w_segs[k - 1]), FadeIn(w_dots[k])]
            if k in w_numbered:
                anims.append(FadeIn(w_nums[w_numbered.index(k)], scale=1.3))
            self.play(*anims, run_time=0.9 if k == 3 else 0.3)
            if k == 3:
                self.play(w_dots[3].animate(rate_func=there_and_back).scale(2.0), run_time=0.5)
        bad = Text("✗", font_size=30, fill_color=WRONG_COLOR).next_to(w_dots[-1], RIGHT, buff=0.15)
        self.play(FadeIn(bad, scale=1.3), run_time=0.4)
        self.add(r_segs, r_dots)        # keep the blue curve on top where the two overlap
        self.wait(0.5)

        # --- where the two split
        fork = DashedLine(pt(3, 0) + 0.15 * DOWN, pt(3, 0.88), dash_length=0.1).set_stroke(REWARD_COLOR, 2.5)
        hl = VGroup(SurroundingRectangle(r_chips[2], buff=0.05), SurroundingRectangle(w_chips[2], buff=0.05))
        hl.set_stroke(REWARD_COLOR, 2.5)
        self.play(ShowCreation(fork), ShowCreation(hl), run_time=0.8)
        self.wait(2.5)


# ---------------------------------------------------------------------------
# 5 · Q(s, a): the value after appending token a. The environment only appends, so Q(s, a) = V(s + a);
#     averaged with the policy's probabilities it gives back V(s)
# ---------------------------------------------------------------------------
FORK_TOKENS = ["8", "4", "…"]
FORK_PI = [0.35, 0.45, 0.20]
FORK_Q = [0.95, 0.05, 0.20]      # V("3 + 8"), V("3 + 4"), V("3 + other")


class QIsNextV(Scene):
    """Animation only. State "3 +" (V = 0.4); three candidate next tokens with π 0.35 / 0.45 / 0.20; each is
    appended to the state, and the value of the new state is its Q: 0.95 / 0.05 / 0.20. Q(s, a) = V(s + a).
    The π-weighted average 0.35 × 0.95 + 0.45 × 0.05 + 0.20 × 0.20 = 0.4 = V(s)."""

    def construct(self):
        title = scene_title("Q(s, a)")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        st = state_block(["3", "+"]).move_to([-5.2, 0.35, 0])
        v = Tex(r"V = 0.4", font_size=40, fill_color=VALUE_COLOR).next_to(st, UP, buff=0.25)
        self.play(FadeIn(st), FadeIn(v), run_time=0.7)

        ys = [1.75, 0.35, -1.05]
        cand_x, row_x, q_x = -2.15, 0.6, 3.6
        cands = VGroup(*(small_chip(t, font_size=26, height=0.52).move_to([cand_x, y, 0]) for t, y in zip(FORK_TOKENS, ys)))
        arrows = VGroup(*(grey_arrow(st.get_right(), c.get_left(), buff=0.15) for c in cands))
        pis = VGroup()
        for c, p in zip(cands, FORK_PI):       # above the (later) horizontal arrow: nothing crosses it
            lab = Tex(rf"\pi = {p:.2f}", font_size=28, fill_color=POLICY_COLOR)
            lab.move_to([(c.get_right()[0] + row_x) / 2, c.get_y() + 0.32, 0])
            pis.add(lab)
        self.play(LaggedStart(*(AnimationGroup(GrowArrow(a), FadeIn(c, shift=0.1 * RIGHT)) for a, c in zip(arrows, cands)),
                              lag_ratio=0.2), run_time=1.0)
        self.play(LaggedStart(*(FadeIn(p) for p in pis), lag_ratio=0.15), run_time=0.7)
        self.wait(0.4)

        # --- append each candidate: a new state
        rows, moves = VGroup(), []
        for c, y in zip(cands, ys):
            row = VGroup(st[2].copy(), c.copy()).arrange(RIGHT, buff=0.08).move_to([0, y, 0]).align_to([row_x, 0, 0], LEFT)
            rows.add(row)
        to_rows = VGroup(*(grey_arrow(c.get_right(), [row_x, y, 0], buff=0.15) for c, y in zip(cands, ys)))
        self.play(LaggedStart(*(GrowArrow(a) for a in to_rows), lag_ratio=0.15), run_time=0.6)
        self.play(*(FadeIn(r[0]) for r in rows), run_time=0.4)
        self.play(*(TransformFromCopy(c, r[1], path_arc=1.8) for c, r in zip(cands, rows)), run_time=0.8)
        boxes = VGroup(*(SurroundingRectangle(r, buff=0.1).set_stroke(VALUE_COLOR, 2) for r in rows))
        self.play(ShowCreation(boxes), run_time=0.5)

        qs = VGroup(*(Tex(rf"Q = {q:.2f}", font_size=38, fill_color=VALUE_COLOR).move_to([q_x, y, 0]) for q, y in zip(FORK_Q, ys)))
        vq = VGroup(*(Tex(rf"V = {q:.2f}", font_size=38, fill_color=VALUE_COLOR).move_to([q_x, y, 0]) for q, y in zip(FORK_Q, ys)))
        self.play(LaggedStart(*(FadeIn(x, shift=0.1 * LEFT) for x in vq), lag_ratio=0.15), run_time=0.8)
        self.wait(0.3)
        self.play(*(Transform(a, b) for a, b in zip(vq, qs)), run_time=0.7)

        eq = Tex(r"Q(s, a) = V(s + a)", font_size=44).move_to([0.9, -2.2, 0])
        self.play(Write(eq), run_time=1.0)
        self.wait(0.8)

        # --- averaged with the probabilities: V(s) again
        avg = Tex(r"0.35 \times 0.95 + 0.45 \times 0.05 + 0.20 \times 0.20 = 0.4", font_size=38)
        avg.move_to([0.9, -3.05, 0])
        self.play(FadeIn(avg, shift=0.1 * UP), run_time=1.0)
        last = avg[-3:]
        self.play(last.animate.set_fill(VALUE_COLOR), v.animate(rate_func=there_and_back).scale(1.3), run_time=0.8)
        self.play(Indicate(v, color=VALUE_COLOR), Indicate(last, color=VALUE_COLOR), run_time=0.8)
        self.wait(2.0)


# ---------------------------------------------------------------------------
# 6 · Advantage: A = Q − V = V(after) − V(before), one bar per token. Only the fork token is large
# ---------------------------------------------------------------------------
def advantages(values):
    return [round(b - a, 2) for a, b in zip(values, values[1:])]


A_RIGHT = advantages(V_RIGHT) + [0.0]          # + <eos>: 1 -> 1
A_WRONG = advantages(V_WRONG) + [0.0]


class AdvantagePerToken(Scene):
    """Animation only. A(s, a) = Q(s, a) − V(s) = V(after) − V(before). Right answer: "3" −0.10, "8" +0.55,
    "\\boxed{11}" +0.05, the rest 0. Wrong answer: "3" −0.10, "4" −0.35, "\\boxed{14}" −0.05, the rest 0.
    Then the returns (all 1 / all 0) above the same tokens: the return can't tell, the advantage points at the fork."""

    def construct(self):
        title = scene_title("Advantage")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        eq1 = Tex(r"A(s, a) = Q(s, a) - V(s)", font_size=42).move_to([0, 2.55, 0])
        eq2 = Tex(r"A = V(\text{after}) - V(\text{before})", font_size=42).move_to(eq1)
        self.play(Write(eq1), run_time=1.0)
        self.wait(0.5)
        self.play(TransformMatchingTex(eq1, eq2) if "TransformMatchingTex" in globals() else ReplacementTransform(eq1, eq2),
                  run_time=1.0)
        self.wait(0.4)

        start_x, label_x, scale = -5.0, -5.95, 1.1
        chip = dict(font_size=24, height=0.5)

        def build(tokens, tok_y, advs, base_y):
            row = VGroup(*(small_chip(t, **chip) for t in tokens + ["<eos>"])).arrange(RIGHT, buff=0.12)
            row.move_to([0, tok_y, 0]).align_to([start_x, 0, 0], LEFT)
            base = Line([start_x - 0.1, base_y, 0], [row.get_right()[0] + 0.1, base_y, 0]).set_stroke(GREY_D, 1.5)
            bars, nums = VGroup(), VGroup()
            for a, c in zip(advs, row):
                h = max(abs(a) * scale, 0.02)
                bar = Rectangle(width=0.32, height=h).set_stroke(width=0)
                bar.set_fill(REWARD_COLOR if a > 0 else GREY_B, 0.9 if a else 0.5)
                bar.move_to([c.get_x(), base_y, 0], DOWN if a >= 0 else UP)
                bars.add(bar)
                if a:
                    n = Text(f"{a:+.2f}".replace("-", "−"), font_size=22, weight=BOLD,
                             fill_color=REWARD_COLOR if a > 0 else GREY_A)
                    n.next_to(bar, UP if a > 0 else DOWN, buff=0.06)
                    if a > 0 and n.get_top()[1] > c.get_bottom()[1] - 0.02:
                        n.next_to(bar, RIGHT, buff=0.06).align_to(bar, UP)
                    nums.add(n)
                else:
                    nums.add(VMobject())
            return row, base, bars, nums

        r_row, r_base, r_bars, r_nums = build(["3", "+", "8", "=", r"\boxed{11}"], 1.35, A_RIGHT, 0.1)
        w_row, w_base, w_bars, w_nums = build(["3", "+", "4", "=", "7", ",", "7", "×", "2", "=", r"\boxed{14}"],
                                              -1.15, A_WRONG, -1.95)
        a_lab = VGroup(Text("A", font_size=30, weight=BOLD).move_to([label_x, 0.1, 0]),
                       Text("A", font_size=30, weight=BOLD).move_to([label_x, -1.95, 0]))

        # --- right answer: one bar per token
        ok = Text("✓", font_size=30, fill_color=RIGHT_COLOR).next_to(r_row, RIGHT, buff=0.3)
        self.play(FadeIn(r_row), FadeIn(ok), ShowCreation(r_base), FadeIn(a_lab[0]), run_time=0.7)
        for k in range(len(r_row)):
            rt = 0.9 if k == 2 else 0.4
            self.play(GrowFromEdge(r_bars[k], DOWN if A_RIGHT[k] >= 0 else UP), FadeIn(r_nums[k]), run_time=rt)
        self.play(r_nums[2].animate(rate_func=there_and_back).scale(1.6), run_time=0.6)
        self.wait(0.4)

        # --- wrong answer
        bad = Text("✗", font_size=30, fill_color=WRONG_COLOR).next_to(w_row, RIGHT, buff=0.3)
        self.play(FadeIn(w_row), FadeIn(bad), ShowCreation(w_base), FadeIn(a_lab[1]), run_time=0.7)
        self.play(LaggedStart(*(AnimationGroup(GrowFromEdge(b, DOWN if a >= 0 else UP), FadeIn(n))
                                for b, n, a in zip(w_bars, w_nums, A_WRONG)), lag_ratio=0.12), run_time=1.8)
        self.play(w_nums[2].animate(rate_func=there_and_back).scale(1.6), run_time=0.6)
        self.wait(0.5)

        # --- next to the return: G is the same for every token, A is not
        g_r = VGroup(*(Text("1", font_size=22, fill_color=GREY_A).next_to(c, UP, buff=0.1) for c in r_row))
        g_w = VGroup(*(Text("0", font_size=22, fill_color=GREY_B).next_to(c, UP, buff=0.1) for c in w_row))
        g_lab = VGroup(Text("G", font_size=26, fill_color=GREY_A).move_to([label_x, g_r.get_y(), 0]),
                       Text("G", font_size=26, fill_color=GREY_B).move_to([label_x, g_w.get_y(), 0]))
        self.play(FadeIn(g_r, shift=0.1 * DOWN), FadeIn(g_w, shift=0.1 * DOWN), FadeIn(g_lab), run_time=0.8)
        self.wait(0.4)
        hl = VGroup(SurroundingRectangle(VGroup(g_r[2], r_row[2], r_bars[2], r_nums[2]), buff=0.08),
                    SurroundingRectangle(VGroup(g_w[2], w_row[2], w_bars[2], w_nums[2]), buff=0.08))
        hl.set_stroke(REWARD_COLOR, 2.5)
        self.play(ShowCreation(hl), run_time=0.7)
        self.wait(2.5)


# ---------------------------------------------------------------------------
# 7 · Where does V come from? Monte Carlo rollouts / a value model (critic) / the group mean
# ---------------------------------------------------------------------------
class ThreeWaysToV(Scene):
    """Animation only. Three panels. (1) Monte Carlo: from each of the 6 prefixes keep writing 20 times ->
    6 × 20 rollouts, costly. (2) Value model: a second LLM with a one-number head (critic) reads the answer once
    and gives V for every prefix: 0.5, 0.4, 0.4, 0.95, 0.95, 1.0; an extra model. (3) Group mean: four answers
    to the problem score 1, 0, 1, 0 -> mean 0.5 = V(prompt) only; one V per problem."""

    def construct(self):
        title = scene_title("Where does V come from?")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        xs = [-4.5, 0.0, 4.5]
        head_y, cap_y = 2.35, -2.95
        heads = VGroup(*(Text(t, font_size=28, weight=BOLD).move_to([x, head_y, 0])
                         for t, x in zip(["Monte Carlo", "value model", "group mean"], xs)))
        caps = VGroup(*(Text(t, font_size=24, fill_color=GREY_A).move_to([x, cap_y, 0])
                        for t, x in zip(["costly", "extra model", "one V per problem"], xs)))
        divs = VGroup(*(DashedLine([x, 2.6, 0], [x, -3.2, 0], dash_length=0.1).set_stroke(GREY_D, 1.5) for x in (-2.25, 2.25)))
        self.play(FadeIn(divs), run_time=0.4)
        mini = dict(font_size=18, height=0.36)

        def answer_row(x, y):
            dot = Dot(radius=0.07, fill_color=GREY_A)
            chips = VGroup(*(small_chip(t, **mini) for t in RIGHT_ANSWER))
            row = VGroup(dot, *chips).arrange(RIGHT, buff=0.22).move_to([x, y, 0])
            return row

        # --- (1) Monte Carlo: keep writing from every prefix
        self.play(FadeIn(heads[0]), run_time=0.4)
        row1 = answer_row(xs[0], 1.55)
        self.play(FadeIn(row1), run_time=0.5)
        fans = VGroup()
        for k, item in enumerate(row1):
            top = item.get_bottom() + 0.08 * DOWN
            fan = VGroup(*(Line(top, top + np.array([0.05 * (j - 3.5), -1.0 - 0.12 * (j % 3), 0]))
                           .set_stroke(GREY_B, 1.5, opacity=0.8) for j in range(8)))
            fans.add(fan)
        count_lab = Text("rollouts", font_size=24, fill_color=REWARD_COLOR).move_to([xs[0] + 0.5, -1.3, 0])
        counter = Integer(0, font_size=32, fill_color=REWARD_COLOR)
        counter.add_updater(lambda m: m.next_to(count_lab, LEFT, buff=0.15))
        self.play(FadeIn(counter), FadeIn(count_lab), run_time=0.3)
        for k, fan in enumerate(fans):
            self.play(LaggedStart(*(ShowCreation(l) for l in fan), lag_ratio=0.08),
                      ChangeDecimalToValue(counter, 20 * (k + 1)), run_time=0.8)
        counter.clear_updaters()
        total = Text("6 × 20", font_size=26, fill_color=GREY_A).next_to(VGroup(counter, count_lab), DOWN, buff=0.15)
        self.play(FadeIn(total), run_time=0.4)
        self.wait(2.0)

        # --- (2) value model: a second LLM that outputs one number per prefix
        self.play(FadeIn(heads[1]), run_time=0.4)
        policy = llm_box(width=1.3, height=0.85).move_to([xs[1] - 1.05, 0.55, 0])
        policy[1].scale(0.8)
        critic_box = RoundedRectangle(width=1.3, height=0.85, corner_radius=0.14).set_fill(VALUE_COLOR, 0.15)
        critic_box.set_stroke(VALUE_COLOR, 3).move_to([xs[1] + 1.05, 0.55, 0])
        critic_lab = Text("critic", font_size=24, weight=BOLD).move_to(critic_box)
        critic = VGroup(critic_box, critic_lab)
        self.play(FadeIn(policy), run_time=0.4)
        self.play(TransformFromCopy(policy, critic), run_time=0.8)
        row2 = answer_row(xs[1], 1.55)
        into = grey_arrow(row2.get_bottom(), critic.get_top() + 0.1 * LEFT, buff=0.08)
        self.play(FadeIn(row2), GrowArrow(into), run_time=0.6)
        vals = VGroup(*(Text(f"{v:g}", font_size=20, weight=BOLD, fill_color=VALUE_COLOR) for v in V_RIGHT))
        for v, item in zip(vals, row2):
            v.move_to([item.get_x(), -0.75, 0])
        out = grey_arrow(critic.get_bottom(), [critic.get_x(), -0.5, 0], buff=0.08)
        v_lab = Text("V", font_size=26, weight=BOLD, fill_color=VALUE_COLOR).next_to(out, RIGHT, buff=0.12)
        
        self.play(GrowArrow(out), run_time=0.4)
        self.play(FadeIn(vals, shift=0.1 * DOWN), FadeIn(v_lab), run_time=0.6)    # all at once: one pass
        self.wait(2.0)

        # --- (3) group mean: one V for the whole problem
        self.play(FadeIn(heads[2]), run_time=0.4)
        prob = text_chip(PROBLEM, font_size=18).move_to([xs[2] - 1.15, 0.55, 0])
        ys = [1.55, 0.9, 0.2, -0.45]
        answers = VGroup()
        for (ans, score), y in zip([("11", 1), ("14", 0), ("11", 1), ("14", 0)], ys):
            c = small_chip(rf"\boxed{{{ans}}}", **mini)
            s = Text(str(score), font_size=22, weight=BOLD, fill_color=REWARD_COLOR if score else GREY_B)
            answers.add(VGroup(c, s).arrange(RIGHT, buff=0.25).move_to([xs[2] + 0.9, y, 0]))
        fan3 = VGroup(*(grey_arrow(prob.get_right(), a.get_left(), buff=0.1) for a in answers))
        self.play(FadeIn(prob), LaggedStart(*(GrowArrow(f) for f in fan3), lag_ratio=0.1),
                  LaggedStart(*(FadeIn(a) for a in answers), lag_ratio=0.1), run_time=0.9)
        mean = Tex(r"V(\text{prompt}) = 0.5", font_size=32, fill_color=VALUE_COLOR).move_to([xs[2], -1.3, 0])
        scores = VGroup(*(a[1] for a in answers))
        self.play(TransformFromCopy(scores, mean), run_time=0.9)
        self.wait(1.5)

        # --- one word each
        self.play(LaggedStart(*(FadeIn(c, shift=0.1 * UP) for c in caps), lag_ratio=0.3), run_time=1.2)
        self.wait(2.5)


# ---------------------------------------------------------------------------
# 8 · Group mean vs. value model: score minus the group mean gives every token of an answer the same
#     advantage; a value model gives each token its own
# ---------------------------------------------------------------------------
from rl_intro import ROLLOUTS, CORRECT  # noqa: E402


class GroupMeanVsCritic(Scene):
    """Animation only. Four answers to one problem score 1, 0, 1, 0; minus the mean 0.5 -> ±0.5. Keep the right
    answer "3 + 8 = \\boxed{11} <eos>": with the group mean every token gets +0.5 (A = G − mean); with a value model
    only "8" gets a big bar (A = V(after) − V(before)). Simple / no extra model vs. per token."""

    def construct(self):
        title = scene_title("Group mean vs. value model")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=1.0)

        # --- four answers, scores, minus the mean
        line_ys = [2.05, 1.25, 0.45, -0.35]
        start_x = -5.6
        lines = VGroup()
        for (toks, _), y in zip(ROLLOUTS, line_ys):
            row = VGroup(*(small_chip(t, font_size=20, height=0.44) for t in toks)).arrange(RIGHT, buff=0.05)
            lines.add(row.move_to([0, y, 0]).align_to([start_x, 0, 0], LEFT))
        scores = [1 if a == CORRECT else 0 for _, a in ROLLOUTS]
        score_x, adv_x = 2.7, 4.9
        s_txt = VGroup(*(Text(str(v), font_size=28, weight=BOLD, fill_color=REWARD_COLOR if v else GREY_B)
                         .move_to([score_x, y, 0]) for v, y in zip(scores, line_ys)))
        self.play(LaggedStart(*(FadeIn(l) for l in lines), lag_ratio=0.1), FadeIn(s_txt), run_time=0.9)
        mean_lab = Text("mean 0.5", font_size=24, fill_color=VALUE_COLOR).next_to(s_txt, UP, buff=0.3)
        minus = VGroup(*(Text("− 0.5  =", font_size=24, fill_color=GREY_A).next_to(t, RIGHT, buff=0.3) for t in s_txt))
        advs = VGroup(*(Text(f"{'+' if v else '−'}0.5", font_size=28, weight=BOLD,
                             fill_color=REWARD_COLOR if v else GREY_B).move_to([adv_x, y, 0])
                        for v, y in zip(scores, line_ys)))
        self.play(FadeIn(mean_lab), run_time=0.5)
        self.play(LaggedStart(*(FadeIn(m) for m in minus), lag_ratio=0.1),
                  LaggedStart(*(FadeIn(a, scale=1.2) for a in advs), lag_ratio=0.1), run_time=0.9)
        self.wait(1.0)

        # --- keep the short right answer; two ways to give its tokens an advantage
        keep = lines[2]
        self.play(FadeOut(VGroup(lines[0], lines[1], lines[3], s_txt, mean_lab, minus, advs)), run_time=0.5)
        row = VGroup(*(small_chip(t, font_size=26, height=0.54) for t in ROLLOUTS[2][0])).arrange(RIGHT, buff=0.15)
        row.move_to([0, 1.85, 0]).align_to([-4.6, 0, 0], LEFT)
        self.play(ReplacementTransform(keep, row), run_time=0.8)

        scale = 1.1

        def bar_row(advs_, base_y):
            base = Line([row.get_left()[0] - 0.1, base_y, 0], [row.get_right()[0] + 0.1, base_y, 0]).set_stroke(GREY_D, 1.5)
            bars, nums = VGroup(), VGroup()
            for a, c in zip(advs_, row):
                bar = Rectangle(width=0.34, height=max(abs(a) * scale, 0.02)).set_stroke(width=0)
                bar.set_fill(REWARD_COLOR if a > 0 else GREY_B, 0.9 if a else 0.5)
                bar.move_to([c.get_x(), base_y, 0], DOWN if a >= 0 else UP)
                bars.add(bar)
                n = Text(f"{a:+.2f}".replace("-", "−"), font_size=20, weight=BOLD,
                         fill_color=REWARD_COLOR if a > 0 else GREY_A) if a else VMobject()
                if a:
                    n.next_to(bar, UP if a > 0 else DOWN, buff=0.05)
                nums.add(n)
            return base, bars, nums

        g_base, g_bars, g_nums = bar_row([0.5] * len(row), 0.35)
        c_base, c_bars, c_nums = bar_row(A_RIGHT, -1.75)
        right_x = 4.0

        def side(name, formula, note, y):
            return VGroup(Text(name, font_size=26, weight=BOLD),
                          Tex(formula, font_size=32),
                          Text(note, font_size=22, fill_color=GREY_A)).arrange(DOWN, buff=0.15).move_to([right_x, y, 0])

        g_side = side("group mean", r"A = G - \text{mean}", "simple, no extra model", 0.75)
        c_side = side("value model", r"A = V(\text{after}) - V(\text{before})", "per token", -1.45)
        g_side[0].set_fill(REWARD_COLOR)
        c_side[0].set_fill(VALUE_COLOR)

        self.play(ShowCreation(g_base), FadeIn(g_side[0]), run_time=0.4)
        g_each = Text("+0.5 each", font_size=22, weight=BOLD, fill_color=REWARD_COLOR)
        g_each.next_to(g_bars[-1], RIGHT, buff=0.2).align_to(g_bars[-1], UP)
        self.play(LaggedStart(*(GrowFromEdge(b, DOWN) for b in g_bars), lag_ratio=0.08), run_time=1.0)
        self.play(FadeIn(g_each, shift=0.1 * LEFT), run_time=0.4)
        self.wait(0.5)
        self.play(ShowCreation(c_base), FadeIn(c_side[0]), run_time=0.4)
        self.play(LaggedStart(*(GrowFromEdge(b, DOWN if a >= 0 else UP) for b, a in zip(c_bars, A_RIGHT)), lag_ratio=0.08),
                  LaggedStart(*(FadeIn(n) for n in c_nums), lag_ratio=0.08), run_time=1.0)
        self.wait(0.6)

        self.play(FadeIn(g_side[1]), FadeIn(c_side[1]), run_time=0.7)
        self.wait(0.6)
        self.play(FadeIn(g_side[2], shift=0.1 * UP), FadeIn(c_side[2], shift=0.1 * UP), run_time=0.6)
        hl = SurroundingRectangle(VGroup(g_bars[2], c_bars[2], c_nums[2]), buff=0.08).set_stroke(REWARD_COLOR, 2.5)
        self.play(ShowCreation(hl), run_time=0.6)
        self.wait(2.5)


# ---------------------------------------------------------------------------
# 9 · Recap: the four words in an LLM; next questions: how A becomes a gradient, and all-wrong groups
# ---------------------------------------------------------------------------
RECAP_ROWS_V = [
    ("return  G", "final score, for every token", GREY_A),
    ("value  V(s)", "chance of getting it right from here", VALUE_COLOR),
    ("Q(s, a)", "V(s + a)", VALUE_COLOR),
    ("advantage  A", "V(after) − V(before)", REWARD_COLOR),
]


class ValueRecap(Scene):
    """Animation only. Table: general word -> what it is in an LLM. Then two open questions: A -> gradient?
    and all four answers wrong -> mean 0 -> A = 0 for every answer."""

    def construct(self):
        title = scene_title("Recap")
        self.play(FadeIn(title, shift=0.2 * DOWN), run_time=0.8)

        term_x, arrow_x, mean_x = -0.9, -0.2, 0.5
        head_y, row_y0, row_dy = 2.45, 1.85, 0.55
        h_rl = Text("RL", font_size=30, weight=BOLD, fill_color=GREY_A).move_to([0, head_y, 0]).align_to([term_x, 0, 0], RIGHT)
        h_llm = Text("LLM", font_size=30, weight=BOLD, fill_color=POLICY_COLOR).move_to([0, head_y, 0]).align_to([mean_x, 0, 0], LEFT)
        rule = Line([-4.2, head_y - 0.3, 0], [5.6, head_y - 0.3, 0]).set_stroke(GREY_D, 1.5)
        self.play(FadeIn(h_rl), FadeIn(h_llm), ShowCreation(rule), run_time=0.6)

        rows = VGroup()
        for k, (term, meaning, col) in enumerate(RECAP_ROWS_V):
            y = row_y0 - k * row_dy
            t = Text(term, font_size=28, fill_color=col).move_to([0, y, 0]).align_to([term_x, 0, 0], RIGHT)
            arr = Text("→", font_size=26, fill_color=GREY_B).move_to([arrow_x, y, 0])
            m = Text(meaning, font_size=28).move_to([0, y, 0]).align_to([mean_x, 0, 0], LEFT)
            rows.add(VGroup(t, arr, m))
        for r in rows:
            self.play(FadeIn(r[0], shift=0.1 * RIGHT), FadeIn(r[1]), FadeIn(r[2], shift=0.1 * LEFT), run_time=0.55)
        self.wait(1.5)

        sep = DashedLine([-6.4, -0.7, 0], [6.4, -0.7, 0], dash_length=0.12).set_stroke(GREY_D, 1.5)
        self.play(ShowCreation(sep), rows.animate.set_opacity(0.55), run_time=0.5)

        # 1) how does A become a gradient?
        q1 = Text("A → gradient?", font_size=28).move_to([-3.4, -1.2, 0])
        bar = Rectangle(width=0.4, height=0.75).set_fill(REWARD_COLOR, 0.9).set_stroke(width=0)
        bar.move_to([-4.7, -2.45, 0])
        a_lab = Text("A", font_size=24, weight=BOLD, fill_color=REWARD_COLOR).next_to(bar, DOWN, buff=0.1)
        theta = weight_grid(seed=3).move_to([-2.2, -2.45, 0])
        th_lab = Tex(r"\theta", font_size=32, fill_color=POLICY_COLOR).next_to(theta, DOWN, buff=0.1)
        link = grey_arrow(bar.get_right(), theta.get_left(), buff=0.2)
        qm = Text("?", font_size=40, weight=BOLD, fill_color=REWARD_COLOR).next_to(link, UP, buff=0.05)
        self.play(FadeIn(q1), FadeIn(bar), FadeIn(a_lab), FadeIn(theta), FadeIn(th_lab), run_time=0.7)
        self.play(GrowArrow(link), FadeIn(qm, scale=1.4), run_time=0.7)
        self.wait(0.8)

        # 2) all four wrong: the mean is 0, so every A is 0
        q2 = Text("all wrong → A = 0", font_size=28).move_to([3.7, -1.2, 0])
        wrong = VGroup()
        for _ in range(4):
            c = small_chip(r"\boxed{14}", font_size=20, height=0.42)
            x = Text("✗", font_size=22, fill_color=WRONG_COLOR)
            z = Text("0", font_size=22, weight=BOLD, fill_color=GREY_B)
            wrong.add(VGroup(c, x, z).arrange(RIGHT, buff=0.12))
        wrong.arrange(DOWN, buff=0.1).move_to([2.0, -2.45, 0])
        self.play(FadeIn(q2), LaggedStart(*(FadeIn(w, shift=0.1 * UP) for w in wrong), lag_ratio=0.12), run_time=0.9)
        mean0 = Text("− mean 0", font_size=24, fill_color=VALUE_COLOR).move_to([4.0, -2.45, 0])
        self.play(FadeIn(mean0), run_time=0.4)
        zeros = VGroup(*(Text("A = 0", font_size=22, weight=BOLD, fill_color=GREY_B).move_to([5.6, w.get_y(), 0])
                         for w in wrong))
        self.play(LaggedStart(*(FadeIn(z, shift=0.1 * LEFT) for z in zeros), lag_ratio=0.1), run_time=0.8)
        self.wait(2.5)
