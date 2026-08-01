"""Tool surface for a parent agent.

Four tools rather than one, for two reasons that only show up in practice:

1. A build takes minutes. `animation_start` returns immediately with a
   job id; the parent polls `animation_status` and collects later. One
   blocking tool would stall the parent's turn and risk a timeout killing
   paid work.

2. Context economy. A generated scene runs 200-400 lines. Dumping that
   into the parent's context on every call burns budget the parent needs
   for its own reasoning. `animation_result` returns a path and a verdict
   by default; the parent asks for source only when it actually needs to
   read or edit it.

`animation_preview` returns real PNG frames as image blocks, so a parent
with vision can look at the output rather than trusting a number.
"""

from __future__ import annotations

import base64
import pathlib

from .jobs import Job, JobStore, spawn
from .loop import AnimationAgent

TOOLS = [
    {
        "name": "animation_start",
        "description": (
            "Start building a three.js animation from a natural-language brief. "
            "Returns a job id immediately; the build runs in the background for "
            "1-5 minutes. Poll animation_status, then collect with "
            "animation_result. Use for any request to create, animate, or "
            "visualize motion in 3D or on a canvas. Do not use for static "
            "images or non-visual code."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "brief": {
                    "type": "string",
                    "description": (
                        "What to animate, in plain language. Be specific about "
                        "motion and timing -- 'a lattice of glass cubes, camera "
                        "orbiting slowly, one cube shattering at 3s' beats "
                        "'cool cube animation'. Include duration and mood."
                    ),
                },
                "max_rounds": {
                    "type": "integer",
                    "description": (
                        "Critique-and-revise passes. Default 4. Each round costs "
                        "one long generation plus a multi-image critique, so "
                        "prefer 2 for drafts and exploration."
                    ),
                    "default": 4,
                },
                "capture_times": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": (
                        "Timestamps in seconds to screenshot for critique. "
                        "Default [0, 0.6, 1.5, 3, 5]. Widen for slow scenes; "
                        "cluster tightly around a moment you care about."
                    ),
                },
            },
            "required": ["brief"],
        },
    },
    {
        "name": "animation_status",
        "description": (
            "Check a running build. Returns state, rounds completed, score "
            "history, and the critic's current read. Cheap -- poll freely."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
        },
    },
    {
        "name": "animation_result",
        "description": (
            "Collect a finished build. Returns the score, the critic's verdict, "
            "and the path to the scene file. Set include_source only when you "
            "need to read or modify the code -- it is several hundred lines."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
                "include_source": {
                    "type": "boolean",
                    "description": "Return the full JavaScript. Default false.",
                    "default": False,
                },
            },
            "required": ["job_id"],
        },
    },
    {
        "name": "animation_preview",
        "description": (
            "Return captured frames from a build as images, so you can judge "
            "the result visually instead of relying on the critic's score. "
            "Use before showing work to the user."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
                "max_frames": {"type": "integer", "default": 3},
            },
            "required": ["job_id"],
        },
    },
]


class AnimationTools:
    """Dispatcher. Wire `handle` into your parent agent's tool_use branch."""

    def __init__(
        self,
        runs_root: str = "runs",
        kb_path: str = "lessons.jsonl",
        max_concurrent: int = 2,
    ):
        self.store = JobStore(runs_root)
        self.kb_path = kb_path
        self.max_concurrent = max_concurrent

    # ---- dispatch ----------------------------------------------------

    def handle(self, name: str, args: dict) -> dict | list[dict]:
        """Return a tool_result content payload.

        A dict is JSON-serialized by the caller; a list is returned as
        content blocks verbatim (used by preview to send images).
        """
        fn = {
            "animation_start": self.start,
            "animation_status": self.status,
            "animation_result": self.result,
            "animation_preview": self.preview,
        }.get(name)
        if not fn:
            return {"error": f"Unknown tool: {name}"}
        try:
            return fn(**args)
        except TypeError as exc:
            return {"error": f"Bad arguments for {name}: {exc}"}

    # ---- tools -------------------------------------------------------

    def start(
        self,
        brief: str,
        max_rounds: int = 4,
        capture_times: list[float] | None = None,
    ) -> dict:
        running = [j for j in self.store.list() if j.state == "running"]
        if len(running) >= self.max_concurrent:
            return {
                "error": "Too many builds in flight.",
                "running": [j.id for j in running],
                "advice": "Wait for one to finish before starting another.",
            }

        job = self.store.create(brief, max_rounds)
        spawn(
            self.store,
            job,
            agent_factory=lambda: AnimationAgent(kb_path=self.kb_path),
            times=capture_times,
        )
        return {
            "job_id": job.id,
            "state": "queued",
            "note": (
                f"Build started, up to {max_rounds} rounds. Expect 1-5 minutes. "
                "Poll animation_status. Tell the user it is running rather than "
                "waiting silently."
            ),
        }

    def status(self, job_id: str) -> dict:
        job = self.store.get(job_id)
        if not job:
            return {"error": f"No job {job_id}."}
        out = {
            "job_id": job.id,
            "state": job.state,
            "rounds_done": job.round,
            "max_rounds": job.max_rounds,
            "scores": job.scores,
            "best_score": job.best_score,
            "elapsed_s": job.elapsed,
        }
        if job.reads_as:
            out["critic_reads_as"] = job.reads_as
        if job.issues:
            out["open_issues"] = job.issues
        if job.state == "failed":
            out["error"] = job.error
        return out

    def result(self, job_id: str, include_source: bool = False) -> dict:
        job = self.store.get(job_id)
        if not job:
            return {"error": f"No job {job_id}."}
        if job.state in ("queued", "running"):
            return {
                "state": job.state,
                "note": "Still building. Poll animation_status.",
                "rounds_done": job.round,
            }
        if job.state == "failed":
            return {"state": "failed", "error": job.error}

        best = pathlib.Path(job.outdir) / "best.js"
        out = {
            "state": "done",
            "score": job.best_score,
            "rounds_used": job.round,
            "critic_reads_as": job.reads_as,
            "remaining_issues": job.issues,
            "scene_path": str(best),
            "frames_dir": job.outdir,
        }
        if job.best_score < 6:
            out["warning"] = (
                "Low score. The scene renders but likely misses the brief. "
                "Consider restarting with a more specific brief rather than "
                "shipping this."
            )
        if include_source:
            out["source"] = best.read_text(encoding="utf-8") if best.exists() else ""
        return out

    def preview(self, job_id: str, max_frames: int = 3) -> list[dict]:
        job = self.store.get(job_id)
        if not job:
            return [{"type": "text", "text": f"No job {job_id}."}]

        rounds = sorted(pathlib.Path(job.outdir).glob("round_*"))
        if not rounds:
            return [{"type": "text", "text": "No frames captured yet."}]

        frames = sorted(rounds[-1].glob("*.png"))
        if not frames:
            return [{"type": "text", "text": "Round produced no frames -- likely a render error."}]

        # Spread the sample across the timeline instead of taking the first N,
        # which would show only the opening moment.
        if len(frames) > max_frames:
            step = len(frames) / max_frames
            frames = [frames[int(i * step)] for i in range(max_frames)]

        blocks: list[dict] = [
            {"type": "text", "text": f"Frames from job {job.id} (score {job.best_score}):"}
        ]
        for frame in frames:
            blocks.append({"type": "text", "text": frame.stem})
            blocks.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": base64.b64encode(frame.read_bytes()).decode(),
                    },
                }
            )
        return blocks
