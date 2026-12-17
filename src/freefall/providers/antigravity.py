"""Antigravity Gemini planner provider: plans through the user's own signed-in Antigravity CLI.

`antigravity:` (default model `gemini-4-neon-low`, or `gemini-4-neon-medium`) runs
the `agy` CLI the user already installed and signed in with (`~/.local/bin/agy -p ...
--model ...`), passing the screenshot as a private temporary image file path and
deleting it as soon as the turn ends. No API key is ever used: the CLI's environment
is trimmed so GEMINI_API_KEY, GOOGLE_API_KEY and every other key stay out.

Modeled on providers/claude_code.py:

- Finds `agy` in the usual install folders (~/.local/bin first), then absolute PATH
  folders (owned by root or the user and not writable by others), or takes an
  absolute `agy_bin` / FREEFALL_AGY_BIN. Never installs anything and never reads
  Antigravity's credentials.
- Runs in print mode (`-p`) with slash commands disabled and an empty private
  working directory. Screenshots are written inside a private per-turn subfolder
  (0700, image 0600) and deleted in `finally`.
- One process serves one turn. When the brain stops a turn (Stop, Esc twice, a
  takeover, a cancel), the process is killed immediately so no late reply arrives.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, AsyncIterator, Sequence

from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec
from .chatgpt import _candidate_dirs, _path_dirs, _safe_owner, _SYSTEM_PATH, ownership_issue, trusted_executable

DEFAULT_MODEL = "gemini-4-neon-low"
MODELS = ("gemini-4-neon-low", "gemini-4-neon-medium")
MODEL_ALIASES = {
    "low": "gemini-4-neon-low",
    "medium": "gemini-4-neon-medium",
}
INSTALL_HINT = (
    "Freefall could not find a trusted Antigravity CLI (~/.local/bin/agy). Install Antigravity "
    "yourself, run `agy login` to sign in, or set agy_bin / FREEFALL_AGY_BIN to its absolute path."
)
_ENV_KEEP = {
    "HOME", "USER", "LOGNAME", "SHELL", "TMPDIR", "LANG", "TERM", "SSL_CERT_FILE", "SSL_CERT_DIR",
    "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "ALL_PROXY", "https_proxy", "http_proxy", "no_proxy",
    "all_proxy", "__CF_USER_TEXT_ENCODING",
}


def normalize_model(model: str) -> str:
    raw = (model or "").strip()
    if not raw or raw.lower() == "default":
        return DEFAULT_MODEL
    return MODEL_ALIASES.get(raw.lower(), raw)


def find_agy(config: Any = None, env: dict[str, str] | None = None, home: Path | None = None) -> str | None:
    if ownership_issue():
        return None
    env = os.environ if env is None else env
    explicit = (getattr(config, "agy_bin", "") or env.get("FREEFALL_AGY_BIN") or "").strip()
    if explicit:
        p = os.path.expanduser(explicit)
        return trusted_executable(p) if os.path.isabs(p) else None
    seen: set[str] = set()
    for folder in [*_candidate_dirs(home or Path.home()), *_path_dirs(env)]:
        if folder in seen or not _safe_owner(Path(folder)):
            continue
        seen.add(folder)
        found = trusted_executable(os.path.join(folder, "agy"))
        if found:
            return found
    return None


def child_env(agy: str, env: dict[str, str] | None = None, home: Path | None = None) -> dict[str, str]:
    """No API keys: the CLI must use the user's own Antigravity sign-in, never a metered key."""
    env = os.environ if env is None else env
    out = {k: v for k, v in env.items() if k in _ENV_KEEP or k.startswith("LC_")}
    path: list[str] = []
    for f in (os.path.dirname(agy), os.path.dirname(os.path.realpath(agy)),
              *_candidate_dirs(home or Path.home()), *_SYSTEM_PATH):
        if f not in path and os.path.isdir(f) and _safe_owner(Path(f)):
            path.append(f)
    out["PATH"] = os.pathsep.join(path)
    return out


def build_prompt(messages: Sequence[Message], image_paths: Sequence[str] = ()) -> str:
    """One print-mode prompt: instructions, screenshot image path(s), and conversation."""
    system = "\n\n".join(m.content for m in messages if m.role == "system" and m.content)
    convo = [m for m in messages if m.role != "system" and m.content]
    if len(convo) == 1:
        text = convo[0].content
    else:
        text = "\n\n".join(f"[{m.role}]\n{m.content}" for m in convo)
    parts: list[str] = []
    if system:
        parts.append(f"<freefall_instructions>\n{system}\n</freefall_instructions>")
    if image_paths:
        lines = "\n".join(f"Screenshot image file: {p}" for p in image_paths)
        parts.append(f"Inspect the screenshot image file(s) below before replying with command lines only:\n{lines}")
    parts.append(text or "Look at the screen and choose the next commands.")
    return "\n\n".join(parts)


def launch_argv(agy: str, model: str, prompt: str) -> list[str]:
    return [agy, "-p", prompt, "--model", normalize_model(model), "--disable-slash-commands", "--output-format", "text"]


class AntigravityProvider:
    supports_images = True
    supports_audio_in = False
    coordinate_space = "pixels"

    def __init__(self, model: str = "", *, agy_bin: str | None = None, argv_prefix: list[str] | None = None,
                 env: dict[str, str] | None = None, turn_timeout_s: float = 90.0):
        self.model = normalize_model(model)
        self.name = f"antigravity:{self.model}"
        self.agy_bin = agy_bin
        self._argv_prefix = argv_prefix
        self._env = env
        self.turn_timeout_s = turn_timeout_s
        self.timing = StreamTiming()
        self._workdir = tempfile.mkdtemp(prefix="freefall-agy-")
        os.chmod(self._workdir, 0o700)
        self.live: set[asyncio.subprocess.Process] = set()

    def _build_argv(self, prompt: str) -> list[str]:
        if self._argv_prefix is not None:
            return [*self._argv_prefix, "-p", prompt, "--model", self.model, "--disable-slash-commands",
                    "--output-format", "text"]
        if not self.agy_bin:
            raise ProviderError(ownership_issue() or INSTALL_HINT)
        return launch_argv(self.agy_bin, self.model, prompt)

    def _write_images(self, images: Sequence[Frame]) -> tuple[str | None, list[str]]:
        if not images:
            return None, []
        turn_dir = tempfile.mkdtemp(prefix="turn-", dir=self._workdir)
        os.chmod(turn_dir, 0o700)
        paths: list[str] = []
        for idx, frame in enumerate(images):
            ext = ".png" if frame.mime == "image/png" else ".jpg"
            path = os.path.join(turn_dir, f"frame-{idx}{ext}")
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.write(fd, frame.jpeg)
            finally:
                os.close(fd)
            paths.append(path)
        return turn_dir, paths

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
        turn_dir, image_paths = self._write_images(images)
        proc: asyncio.subprocess.Process | None = None
        try:
            prompt = build_prompt(messages, image_paths)
            argv = self._build_argv(prompt)
            env = self._env if self._env is not None else child_env(argv[0])
            try:
                proc = await asyncio.create_subprocess_exec(
                    *argv, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE, cwd=self._workdir, env=env, limit=16 * 1024 * 1024)
            except OSError as exc:
                raise ProviderError(f"could not start the Antigravity CLI: {exc.strerror or exc}") from None
            self.live.add(proc)
            self.timing.mark_headers()
            assert proc.stdout is not None
            async with asyncio.timeout(self.turn_timeout_s):
                while True:
                    line = await proc.stdout.readline()
                    if not line:
                        break
                    text = line.decode("utf-8", "replace")
                    if text:
                        self.timing.mark_token()
                        yield text
                code = await proc.wait()
                self.timing.mark_done()
                if code != 0:
                    err = (await proc.stderr.read()).decode("utf-8", "replace") if proc.stderr else ""
                    raise ProviderError(_error_text(err, code))
        except TimeoutError:
            raise ProviderError("the Antigravity CLI did not answer in time") from None
        finally:
            if proc is not None:
                self.kill(proc)
            if turn_dir is not None:
                shutil.rmtree(turn_dir, ignore_errors=True)

    async def close(self) -> None:
        for proc in list(self.live):
            self.kill(proc)
        shutil.rmtree(self._workdir, ignore_errors=True)


def _error_text(stderr: str, code: int) -> str:
    text = stderr.strip()
    low = text.lower()
    if "login" in low or "auth" in low or "sign in" in low or "credential" in low:
        return "the Antigravity CLI is not signed in. Run `agy login` in Terminal."
    if text:
        return "the Antigravity CLI reported an error: " + text.splitlines()[-1][:200]
    return f"the Antigravity CLI exited with status {code}"


def create(model: str, config: Any) -> AntigravityProvider:
    return AntigravityProvider(model, agy_bin=find_agy(config))
