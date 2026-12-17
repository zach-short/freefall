"""Claude Code plan provider: plans through the user's own signed-in Claude Code CLI.

`claude-code:` (default model `sonnet`) runs the `claude` CLI the user already
installed and signed in with, in print mode with streaming JSON input and output.
No API key is used: the CLI's environment is trimmed so ANTHROPIC_API_KEY and every
other key stay out, and the CLI uses its own sign-in. The metered `anthropic:`
provider stays available but is never the default.

What Freefall does and does not do here:

- It finds `claude` the same way the ChatGPT plan provider finds `codex`
  (usual install folders, then absolute PATH folders; the file and its folders
  must be owned by root or the user and not writable by others), or takes an
  absolute `claude_bin` / FREEFALL_CLAUDE_BIN. It never installs anything and
  never reads Claude Code's credentials.
- The CLI runs with no tools (`--tools ""`), no MCP servers
  (`--strict-mcp-config`), no saved session, a fixed system prompt and an empty
  private working folder. Freefall's own system prompt and context go in the
  user turn, with the screenshots as inline images, never written to disk.
- One process serves one turn. A spare process is started ahead of need
  (`warm()`, and again after each turn), so a request pays only model time.
  When the brain stops a turn (Stop, Esc twice, a takeover, a cancel), the
  process is killed, so a late reply can never arrive.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from pathlib import Path
from typing import Any, AsyncIterator, Sequence

from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec
from .chatgpt import _candidate_dirs, _path_dirs, _safe_owner, _SYSTEM_PATH, ownership_issue, trusted_executable

DEFAULT_MODEL = "sonnet"
SYSTEM = (
    "You are the planner inside Freefall, a computer operator on the user's Mac. "
    "Each user turn holds Freefall's instructions and the current screen. Follow those "
    "instructions exactly and reply only with what they ask for."
)
INSTALL_HINT = (
    "Freefall could not find a trusted Claude Code CLI. Install Claude Code yourself, run `claude` once "
    "to sign in, or set claude_bin / FREEFALL_CLAUDE_BIN to its absolute path."
)
_ENV_KEEP = {
    "HOME", "USER", "LOGNAME", "SHELL", "TMPDIR", "LANG", "TERM", "SSL_CERT_FILE", "SSL_CERT_DIR",
    "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "ALL_PROXY", "https_proxy", "http_proxy", "no_proxy",
    "all_proxy", "__CF_USER_TEXT_ENCODING", "CLAUDE_CONFIG_DIR",
}


def find_claude(config: Any = None, env: dict[str, str] | None = None, home: Path | None = None) -> str | None:
    if ownership_issue():
        return None
    env = os.environ if env is None else env
    explicit = (getattr(config, "claude_bin", "") or env.get("FREEFALL_CLAUDE_BIN") or "").strip()
    if explicit:
        p = os.path.expanduser(explicit)
        return trusted_executable(p) if os.path.isabs(p) else None
    seen: set[str] = set()
    for folder in [*_candidate_dirs(home or Path.home()), *_path_dirs(env)]:
        if folder in seen or not _safe_owner(Path(folder)):
            continue
        seen.add(folder)
        found = trusted_executable(os.path.join(folder, "claude"))
        if found:
            return found
    return None


def child_env(claude: str, env: dict[str, str] | None = None, home: Path | None = None) -> dict[str, str]:
    """No API keys: the CLI must use the user's own sign-in, never a metered key."""
    env = os.environ if env is None else env
    out = {k: v for k, v in env.items() if k in _ENV_KEEP or k.startswith("LC_")}
    path: list[str] = []
    for f in (os.path.dirname(claude), os.path.dirname(os.path.realpath(claude)),
              *_candidate_dirs(home or Path.home()), *_SYSTEM_PATH):
        if f not in path and os.path.isdir(f) and _safe_owner(Path(f)):
            path.append(f)
    out["PATH"] = os.pathsep.join(path)
    return out


def launch_argv(claude: str, model: str) -> list[str]:
    return [claude, "-p", "--model", model, "--tools", "", "--strict-mcp-config", "--no-session-persistence",
            "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
            "--include-partial-messages", "--system-prompt", SYSTEM]


def build_content(messages: Sequence[Message], images: Sequence[Frame]) -> list[dict]:
    """One user turn: images first, then Freefall's system prompt and the conversation as text."""
    system = "\n\n".join(m.content for m in messages if m.role == "system" and m.content)
    convo = [m for m in messages if m.role != "system" and m.content]
    if len(convo) == 1:
        text = convo[0].content
    else:
        text = "\n\n".join(f"[{m.role}]\n{m.content}" for m in convo)
    blocks: list[dict] = [{"type": "image", "source": {"type": "base64", "media_type": f.mime, "data": f.b64()}}
                          for f in images]
    body = (f"<freefall_instructions>\n{system}\n</freefall_instructions>\n\n" if system else "") + (
        text or "Look at the screen and choose the next commands.")
    blocks.append({"type": "text", "text": body})
    return blocks


class ClaudeCodeProvider:
    supports_images = True
    supports_audio_in = False
    coordinate_space = "pixels"

    def __init__(self, model: str = "", *, claude_bin: str | None = None, argv: list[str] | None = None,
                 env: dict[str, str] | None = None, turn_timeout_s: float = 90.0):
        self.model = model or DEFAULT_MODEL
        self.name = f"claude-code:{self.model}"
        self.claude_bin = claude_bin
        self._argv = argv
        self._env = env
        self.turn_timeout_s = turn_timeout_s
        self.timing = StreamTiming()
        self._spare: asyncio.subprocess.Process | None = None
        self._workdir = tempfile.mkdtemp(prefix="freefall-claude-")
        os.chmod(self._workdir, 0o700)
        self.live: set[asyncio.subprocess.Process] = set()

    def _launch(self) -> list[str]:
        if self._argv is None:
            if not self.claude_bin:
                raise ProviderError(ownership_issue() or INSTALL_HINT)
            self._argv = launch_argv(self.claude_bin, self.model)
        return self._argv

    async def _start(self) -> asyncio.subprocess.Process:
        argv = self._launch()
        env = self._env if self._env is not None else child_env(argv[0])
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL, cwd=self._workdir, env=env, limit=16 * 1024 * 1024)
        except OSError as exc:
            raise ProviderError(f"could not start the Claude Code CLI: {exc.strerror or exc}") from None
        self.live.add(proc)
        return proc

    async def warm(self) -> None:
        """Start a process now (nothing is sent), so the first request pays model time only."""
        if self._spare is None or self._spare.returncode is not None:
            self._spare = await self._start()

    async def _take(self) -> asyncio.subprocess.Process:
        proc, self._spare = self._spare, None
        if proc is None or proc.returncode is not None:
            proc = await self._start()
        return proc

    def kill(self, proc: asyncio.subprocess.Process) -> None:
        self.live.discard(proc)
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass

    async def stream(self, messages: list[Message], *, images: Sequence[Frame] = (),
                     tools: Sequence[ToolSpec] = (), max_tokens: int = 800) -> AsyncIterator[str]:
        self.timing = StreamTiming()
        proc = await self._take()
        try:
            msg = {"type": "user", "message": {"role": "user", "content": build_content(messages, images)}}
            proc.stdin.write((json.dumps(msg) + "\n").encode())
            await proc.stdin.drain()
            self.timing.mark_headers()
            async with asyncio.timeout(self.turn_timeout_s):
                while True:
                    line = await proc.stdout.readline()
                    if not line:
                        raise ProviderError("the Claude Code CLI ended before its reply finished")
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        continue
                    kind = ev.get("type")
                    if kind == "stream_event":
                        delta = (ev.get("event") or {}).get("delta") or {}
                        if delta.get("type") == "text_delta" and delta.get("text"):
                            self.timing.mark_token()
                            yield delta["text"]
                    elif kind == "result":
                        usage = ev.get("usage") or {}
                        self.timing.input_tokens = usage.get("input_tokens")
                        self.timing.output_tokens = usage.get("output_tokens")
                        self.timing.mark_done()
                        if ev.get("is_error"):
                            raise ProviderError(_error_text(ev))
                        return
        except TimeoutError:
            raise ProviderError("the Claude Code CLI did not answer in time") from None
        finally:
            # One process per turn: a stopped or finished turn's process can never speak again.
            self.kill(proc)
            asyncio.get_running_loop().create_task(self._refill())

    async def _refill(self) -> None:
        try:
            await self.warm()
        except Exception:  # The next request reports a start failure itself.
            pass

    async def close(self) -> None:
        for proc in list(self.live):
            self.kill(proc)
        self._spare = None


def _error_text(ev: dict) -> str:
    text = str(ev.get("result") or ev.get("subtype") or "error")
    low = text.lower()
    if "login" in low or "auth" in low or "credit" in low or "api key" in low:
        return "the Claude Code CLI is not signed in. Run `claude` in Terminal and sign in with your Claude plan."
    return "the Claude Code CLI reported an error: " + text[:200]


def create(model: str, config: Any) -> ClaudeCodeProvider:
    return ClaudeCodeProvider(model, claude_bin=find_claude(config))
