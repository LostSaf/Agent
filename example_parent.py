"""Worked example: the animation agent as a tool of a parent agent.

Run: python example_parent.py "make me something for a landing page hero"

This is a minimal parent -- no planner, no memory -- so the wiring stays
visible. The three things worth copying into your real agent are marked
WIRING below.
"""

from __future__ import annotations

import json
import sys

import anthropic

from agent.tool import TOOLS, AnimationTools

MODEL = "claude-sonnet-4-6"

SYSTEM = """You help build web experiences. You can delegate animation work
to a specialist sub-agent via the animation_* tools.

Rules for using it:
- Turn a vague user request into a specific brief before calling
  animation_start. The sub-agent has no access to this conversation --
  the brief is the entire context it gets. Include subject, motion,
  timing, and mood.
- The build takes minutes. After starting, tell the user it is running.
  Poll animation_status rather than assuming it finished.
- Look at animation_preview before reporting success. The critic's score
  is a proxy; your eyes are better.
- If the score comes back below 6, say so plainly rather than presenting
  weak output as finished.
"""


def main() -> None:
    request = " ".join(sys.argv[1:]) or "a hero animation for a dev tools landing page"

    client = anthropic.Anthropic()
    tools = AnimationTools()                                   # WIRING 1
    messages = [{"role": "user", "content": request}]

    while True:
        resp = client.messages.create(
            model=MODEL,
            max_tokens=4000,
            system=SYSTEM,
            tools=TOOLS,                                       # WIRING 2
            messages=messages,
        )

        for block in resp.content:
            if block.type == "text" and block.text.strip():
                print(f"\n{block.text}")

        if resp.stop_reason != "tool_use":
            break

        messages.append({"role": "assistant", "content": resp.content})

        results = []
        for block in resp.content:
            if block.type != "tool_use":
                continue
            print(f"  [{block.name}] {json.dumps(block.input)[:110]}")

            payload = tools.handle(block.name, block.input)     # WIRING 3

            # A list is already content blocks (preview returns images).
            # A dict needs serializing.
            content = payload if isinstance(payload, list) else json.dumps(payload)
            results.append(
                {"type": "tool_result", "tool_use_id": block.id, "content": content}
            )

        messages.append({"role": "user", "content": results})


if __name__ == "__main__":
    main()
