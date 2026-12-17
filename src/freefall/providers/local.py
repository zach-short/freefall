"""Models that run on this Mac: `holo4:<name>` (Holo4 through llama.cpp) and
`mlx:<name>` (Qwen3.5 through mlx-lm). No key, no network beyond 127.0.0.1.

The server starts on the first request (local_models.py) on a private port.
"""

from __future__ import annotations

from typing import AsyncIterator, Sequence

from .. import local_models
from .base import Frame, Message, StreamTiming, ToolSpec
from .openai_compatible import OpenAICompatibleProvider

# vendor -> local_models catalog key
KEYS = {"holo4": "holo4", "mlx": "qwen"}


# Holo4 is trained for computer use in general and wrote `note "text"` (a memory
# for later turns) when asked to put a note on the screen. This says which line is which.
HOLO4_HINT = (
    "\n\nImportant for this model: when the user asks you to put, leave, show or write a note, label or "
    "message ON THE SCREEN, write one `card X Y \"text\"` line at the point it is about. `note \"text\"` "
    "only stores a memory for later turns and shows nothing; never use it for that."
)


class LocalProvider(OpenAICompatibleProvider):
    supports_images = True

    def __init__(self, model: str, vendor: str):
        self.key = KEYS[vendor]
        super().__init__(model or "default", None, "", vendor=vendor)
        self.coordinate_space = local_space(vendor)

    def payload(self, messages: list[Message], images: Sequence[Frame], max_tokens: int) -> dict:
        if self.vendor == "holo4" and messages and messages[0].role == "system" and "card X Y" in messages[0].content:
            messages = [Message("system", messages[0].content + HOLO4_HINT), *messages[1:]]
        p = super().payload(messages, images, max_tokens)
        p["chat_template_kwargs"] = {"enable_thinking": False}
        if self.vendor == "mlx":
            p["temperature"] = 0.0
            # mlx_lm.server fetches any other name from the Hugging Face hub.
            p["model"] = "default_model"
        return p

    async def warm(self) -> None:
        await local_models.server(self.key).ensure()

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        self.timing = StreamTiming()
        self.base_url = (await local_models.server(self.key).ensure()) + "/v1"
        async for text in super().stream(messages, images=images, tools=tools, max_tokens=max_tokens):
            yield text


def local_space(vendor: str) -> str:
    from ..commands import NORM1000, PIXELS

    return NORM1000 if vendor == "holo4" else PIXELS


def create(model: str, config, vendor: str = "holo4") -> LocalProvider:
    return LocalProvider(model, vendor)
