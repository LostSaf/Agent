"""The generate -> render -> critique -> revise loop."""

from __future__ import annotations

import json
import pathlib
import re
from dataclasses import dataclass, field

import anthropic

from .knowledge import KnowledgeBase, Lesson
from .prompts import CRITIC_SYSTEM, GENERATOR_SYSTEM, generation_user_prompt
from .render import Capture, capture

MODEL = "claude-sonnet-4-6"


@dataclass
class Round:
    index: int
    code: str
    capture: Capture
    critique: dict = field(default_factory=dict)

    @property
    def score(self) -> int:
        return int(self.critique.get("score", 0))


def _strip_fences(text: str) -> str:
    """Models fence code even when told not to. Handle it rather than retry."""
    text = text.strip()
    fenced = re.match(r"^```(?:js|javascript|jsx)?\s*\n(.*?)\n```$", text, re.S)
    return fenced.group(1) if fenced else text


def _parse_json(text: str) -> dict:
    text = text.strip()
    fenced = re.match(r"^```(?:json)?\s*\n(.*?)\n```$", text, re.S)
    if fenced:
        text = fenced.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Last resort: grab the outermost brace pair.
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                pass
    return {"score": 0, "issues": ["Critic returned unparseable output."], "fixes": []}


class AnimationAgent:
    def __init__(
        self,
        client: anthropic.Anthropic | None = None,
        kb_path: str = "lessons.jsonl",
        model: str = MODEL,
    ):
        self.client = client or anthropic.Anthropic()
        self.kb = KnowledgeBase(kb_path)
        self.model = model
        # Optional progress callback: (round_index, score, critique) -> None.
        # Set by the job runner so a parent agent can poll mid-build.
        self.on_round = None

    # ---- model roles -------------------------------------------------

    def generate(self, brief: str, feedback: str | None = None) -> str:
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=8000,
            system=GENERATOR_SYSTEM,
            messages=[
                {
                    "role": "user",
                    "content": generation_user_prompt(
                        brief, self.kb.as_prompt_block(brief), feedback
                    ),
                }
            ],
        )
        return _strip_fences("".join(b.text for b in msg.content if b.type == "text"))

    def critique(self, brief: str, cap: Capture) -> dict:
        if not cap.ok:
            # A render failure is its own critique -- no point asking a
            # vision model to look at frames that do not exist.
            return {
                "score": 0,
                "motion_detected": False,
                "reads_as": "Scene failed to render.",
                "issues": [cap.error or "Unknown render failure."],
                "fixes": ["Fix the runtime error above before anything else."],
                "lesson": None,
            }

        content: list[dict] = [
            {"type": "text", "text": f"Brief: {brief}\n\nFrames follow, in order."}
        ]
        for t, b64 in zip(cap.times, cap.as_b64()):
            content.append({"type": "text", "text": f"t = {t:.2f}s"})
            content.append(
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": b64},
                }
            )
        if cap.console:
            content.append(
                {"type": "text", "text": "Console output:\n" + "\n".join(cap.console[:40])}
            )

        msg = self.client.messages.create(
            model=self.model,
            max_tokens=2000,
            system=CRITIC_SYSTEM,
            messages=[{"role": "user", "content": content}],
        )
        return _parse_json("".join(b.text for b in msg.content if b.type == "text"))

    # ---- loop --------------------------------------------------------

    def build(
        self,
        brief: str,
        max_rounds: int = 4,
        target_score: int = 8,
        outdir: str = "runs/latest",
        times: list[float] | None = None,
    ) -> Round:
        out = pathlib.Path(outdir)
        out.mkdir(parents=True, exist_ok=True)

        rounds: list[Round] = []
        feedback: str | None = None

        for i in range(max_rounds):
            code = self.generate(brief, feedback)
            cap = capture(code, times=times)
            crit = self.critique(brief, cap)
            rnd = Round(index=i, code=code, capture=cap, critique=crit)
            rounds.append(rnd)

            self._persist(out, rnd)
            if self.on_round:
                self.on_round(i, rnd.score, crit)
            else:
                print(
                    f"round {i}: score={rnd.score} "
                    f"motion={crit.get('motion_detected')} "
                    f"-- {crit.get('reads_as', '')}"
                )

            if rnd.score >= target_score:
                break

            feedback = self._format_feedback(crit)

        best = max(rounds, key=lambda r: r.score)
        self._record_lessons(brief, rounds, best)
        (out / "best.js").write_text(best.code, encoding="utf-8")
        return best

    # ---- helpers -----------------------------------------------------

    @staticmethod
    def _format_feedback(crit: dict) -> str:
        lines = [f"Reads as: {crit.get('reads_as', '')}"]
        if crit.get("motion_detected") is False:
            lines.append(
                "CRITICAL: the frames are effectively identical. Motion is not "
                "reaching the render. Confirm every animated value is derived "
                "from the t argument of __seek."
            )
        for issue in crit.get("issues", []):
            lines.append(f"Issue: {issue}")
        for fix in crit.get("fixes", []):
            lines.append(f"Do: {fix}")
        return "\n".join(lines)

    @staticmethod
    def _persist(out: pathlib.Path, rnd: Round) -> None:
        rdir = out / f"round_{rnd.index}"
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "scene.js").write_text(rnd.code, encoding="utf-8")
        (rdir / "critique.json").write_text(json.dumps(rnd.critique, indent=2), encoding="utf-8")
        for t, frame in zip(rnd.capture.times, rnd.capture.frames):
            (rdir / f"t{t:.2f}.png").write_bytes(frame)

    def _record_lessons(self, brief: str, rounds: list[Round], best: Round) -> None:
        """Only bank a lesson if a later round actually scored better.

        Without this guard the store fills with advice that sounded good
        and changed nothing.
        """
        for prev, cur in zip(rounds, rounds[1:]):
            if cur.score <= prev.score:
                continue
            raw = prev.critique.get("lesson")
            if not raw:
                continue
            self.kb.add(
                Lesson(
                    tags=raw.get("tags", []),
                    problem=raw.get("problem", ""),
                    fix=raw.get("fix", ""),
                    brief=brief[:200],
                )
            )
