"""Two local models share the judgments: Qwen3.5 (text only, quick) answers
the questions that need no screen (the risk of a command), and Holo4 (it sees
the screenshot) answers the ones that need eyes (did the step work, did the
screen change under the plan).

Spec: `duo` (Qwen3.5 9B on MLX and Holo4), or `duo:<text spec>+<vision spec>`
with provider specs, e.g. `duo:mlx:qwen3.5-9b+holo4:35b-a3b`.
"""

from __future__ import annotations

import asyncio

from .base import Answer, Question
from .structured import StructuredDecider

# Judged without the screenshot. Anything else is judged by the model that sees it.
TEXT_QUESTIONS = frozenset({"risk", "addressed_to_agent"})
DEFAULT = "mlx:qwen3.5-9b+holo4:35b-a3b"


class DuoDecider:
    # The gate keeps its keyword floor under a pixel target (the risk question
    # goes to the text model), see safety/gate.py.
    text_only = True

    def __init__(self, text: StructuredDecider, vision: StructuredDecider):
        self.text, self.vision = text, vision
        self.name = f"duo:{text.provider.name}+{vision.provider.name}"

    async def decide(self, questions: list[Question], *, text: str = "", images=(), state: dict | None = None):
        seeing = [q for q in questions if images and q.name not in TEXT_QUESTIONS]
        reading = [q for q in questions if q not in seeing]
        jobs = []
        if reading:
            jobs.append(self.text.decide(reading, text=text, images=(), state=state))
        if seeing:
            jobs.append(self.vision.decide(seeing, text=text, images=images, state=state))
        results = await asyncio.gather(*jobs)
        by_name: dict[str, Answer] = {a.name: a for part in results for a in part}
        return [by_name[q.name] for q in questions]


def create(spec_rest, config) -> DuoDecider:
    from ..providers import get_provider

    text_spec, _, vision_spec = (spec_rest or DEFAULT).partition("+")
    text = StructuredDecider(get_provider(text_spec, config), _prompt(text_spec), text_only=True)
    vision = StructuredDecider(get_provider(vision_spec or "holo4:35b-a3b", config), _prompt(vision_spec))
    return DuoDecider(text, vision)


def _prompt(spec: str) -> str:
    from .structured import _EXAMPLE, _PROMPT

    return _PROMPT + _EXAMPLE if spec.split(":")[0] in ("mlx", "holo4") else _PROMPT
