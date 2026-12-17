"""A local planner that may ask a cloud model for help.

Off unless the person turned on `cloud_fallback`. When the local model fails
a step twice in a row (an error, or an empty reply), the second failing
step is sent to the fallback provider (Gemini through Antigravity by
default) instead of failing. The next step tries the local model first
again, and a success clears the count.
"""

from __future__ import annotations

from typing import AsyncIterator, Sequence

from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec

FAILS_BEFORE_FALLBACK = 2


class FallbackProvider:
    def __init__(self, primary, fallback_spec: str, config):
        self.primary = primary
        self.fallback_spec = fallback_spec
        self._config = config
        self._fallback = None
        self.failures = 0
        self.used_fallback = 0
        self.active = primary

    def __getattr__(self, name):  # supports_images, name, model, coordinate_space ...
        return getattr(self.__dict__["active"], name)

    @property
    def timing(self) -> StreamTiming:
        return getattr(self.active, "timing", None) or StreamTiming()

    async def warm(self) -> None:
        warm = getattr(self.primary, "warm", None)
        if warm is not None:
            await warm()

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        self.active = self.primary
        got = False
        try:
            async for chunk in self.primary.stream(messages, images=images, tools=tools, max_tokens=max_tokens):
                got = got or bool(chunk.strip())
                yield chunk
            if got:
                self.failures = 0
                return
            error: Exception = ProviderError("the local model returned nothing")
        except Exception as exc:  # noqa: BLE001 - any local failure counts as a failed step
            if got:
                raise  # partly streamed lines cannot be taken back
            error = exc
        self.failures += 1
        if self.failures < FAILS_BEFORE_FALLBACK:
            raise error
        from . import get_provider

        if self._fallback is None:
            self._fallback = get_provider(self.fallback_spec, self._config)
        self.failures = 0
        self.used_fallback += 1
        self.active = self._fallback
        async for chunk in self._fallback.stream(messages, images=images, tools=tools, max_tokens=max_tokens):
            yield chunk
