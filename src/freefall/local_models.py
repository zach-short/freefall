"""Models that run on this Mac, started on demand and stopped with Reach.

Each model is served by a small program that listens on 127.0.0.1 only:

  holo4     llama-server (llama.cpp) with the Holo4 GGUF and its vision projector
  qwen      mlx_lm.server from this venv, the Qwen3.5 9B MLX model (second opinion)
  parakeet  reach-parakeet (FluidAudio, Core ML on the Neural Engine), Parakeet TDT 0.6B v3 (speech to text)
  whisper   whisper-server (whisper.cpp), large-v3-turbo (speech to text, the fallback)

A server starts on the first call that needs it, on a private port that the
operating system picks, and later calls reuse it. `shutdown_all` (also run at
exit) stops every server this process started. A watchdog beside each server
stops it within two seconds even when the brain is killed without a chance to
clean up. Nothing here talks to a host other than 127.0.0.1.

A model whose files are missing or not fully downloaded raises
`LocalModelMissing`, whose message is one plain sentence for the user.
"""

from __future__ import annotations

import asyncio
import atexit
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable

import httpx

MODELS_ENV = "FREEFALL_LOCAL_MODELS_DIR"
WHISPER_ENV = "FREEFALL_WHISPER_MODEL"
LLAMA_ENV = "FREEFALL_LLAMA_SERVER"
PARAKEET_ENV = "FREEFALL_PARAKEET_BIN"  # set by Freefall.app to the reach-parakeet inside the bundle
LOADING_LABEL = "Loading the local model"
LOOPBACK = "127.0.0.1"


def models_dir() -> Path:
    return Path(os.environ.get(MODELS_ENV) or Path.home() / "Services" / "local-models").expanduser()


def whisper_model_path() -> Path:
    return Path(os.environ.get(WHISPER_ENV) or Path.home() / "Services" / "whisper-models" / "ggml-large-v3-turbo.bin")


class LocalModelMissing(RuntimeError):
    """A local model cannot run. `str(exc)` is one plain sentence for the user."""


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str  # what the user reads
    kind: str  # llama | mlx | whisper
    folder: str  # under models_dir() (whisper: unused)
    files: tuple[str, ...]  # must exist and be complete
    ready_path: str = "/health"
    ready_timeout_s: float = 600.0
    extra: tuple[str, ...] = field(default_factory=tuple)


CATALOG: dict[str, ModelSpec] = {
    "holo4": ModelSpec(
        "holo4",
        "Holo4",
        "llama",
        "holo4-35b-a3b-gguf",
        ("q4_k_m.gguf", "mmproj.f16.gguf", "chat_template.jinja"),
    ),
    "qwen": ModelSpec(
        "qwen",
        "Qwen3.5 9B",
        "mlx",
        "qwen3.5-9b-mlx-4bit",
        ("config.json", "tokenizer.json", "model.safetensors.index.json"),
        ready_path="/v1/models",
        ready_timeout_s=300.0,
    ),
    "parakeet": ModelSpec(
        "parakeet",
        "Parakeet",
        "parakeet",
        "parakeet-tdt-0.6b-v3-coreml",
        ("Encoder.mlmodelc", "Decoder.mlmodelc", "Preprocessor.mlmodelc", "parakeet_v3_vocab.json"),
        ready_path="/",
        ready_timeout_s=300.0,  # the first load compiles for the Neural Engine
    ),
    "whisper": ModelSpec("whisper", "Whisper", "whisper", "", (), ready_path="/", ready_timeout_s=120.0),
}


def _incomplete(folder: Path) -> bool:
    """huggingface_hub leaves *.incomplete files in .cache until a file is whole."""
    cache = folder / ".cache"
    return cache.is_dir() and any(cache.rglob("*.incomplete"))


def missing_reason(key: str) -> str | None:
    """None when the model can run; else one plain sentence saying what is missing."""
    spec = CATALOG[key]
    if spec.kind == "whisper":
        if not whisper_model_path().is_file():
            return "The local speech model is not on this Mac, so Reach cannot hear you. Type your request, or install it."
        if not binary_for(spec):
            return "whisper-server is not installed, so Reach cannot hear you. Install whisper-cpp or type your request."
        return None
    folder = models_dir() / spec.folder
    if not folder.is_dir() or any(not (folder / name).exists() for name in spec.files):
        return f"The local {spec.label} model is not downloaded to {folder}, and no cloud key is set, so Reach cannot do this job."
    if _incomplete(folder):
        return f"The local {spec.label} model is still downloading, so Reach cannot use it yet."
    if not binary_for(spec):
        return f"The program that runs the local {spec.label} model is not installed, so Reach cannot use it."
    return None


def binary_for(spec: ModelSpec) -> list[str] | None:
    """The command prefix that runs this model's server, or None."""
    if spec.kind == "llama":
        path = os.environ.get(LLAMA_ENV) or shutil.which("llama-server") or "/opt/homebrew/bin/llama-server"
        return [path] if os.access(path, os.X_OK) else None
    if spec.kind == "parakeet":
        here = Path(__file__).resolve().parents[2] / "app" / "Tools" / "reach-parakeet" / ".build" / "release" / "reach-parakeet"
        for path in (os.environ.get(PARAKEET_ENV), str(here), str(models_dir() / "bin" / "reach-parakeet")):
            if path and os.access(path, os.X_OK):
                return [path]
        return None
    if spec.kind == "whisper":
        path = shutil.which("whisper-server") or "/opt/homebrew/bin/whisper-server"
        return [path] if os.access(path, os.X_OK) else None
    # mlx: the interpreter running this brain, when it has mlx_lm
    import importlib.util

    return [sys.executable, "-m", "mlx_lm.server"] if importlib.util.find_spec("mlx_lm") else None


def keys_of(decider_spec: str) -> list[tuple[str, str]]:
    """(vendor, catalog key) for each local model a decider spec uses:
    `duo`, `duo:a+b`, `structured:mlx:x`."""
    vendor_key = {"holo4": "holo4", "mlx": "qwen"}
    spec = decider_spec.strip()
    if spec == "duo" or spec.startswith("duo:"):
        parts = (spec.partition(":")[2] or "mlx:qwen3.5-9b+holo4:35b-a3b").split("+")
    else:
        parts = [spec.removeprefix("structured:")]
    out = []
    for part in parts:
        vendor = part.split(":")[0].strip().lower()
        if vendor in vendor_key:
            out.append((vendor, vendor_key[vendor]))
    return out


def available(key: str) -> bool:
    return missing_reason(key) is None


def command_for(spec: ModelSpec, port: int) -> list[str]:
    prefix = binary_for(spec)
    assert prefix is not None
    folder = models_dir() / spec.folder
    if spec.kind == "llama":
        return prefix + [
            "-m", str(folder / "q4_k_m.gguf"),
            "--mmproj", str(folder / "mmproj.f16.gguf"),
            "--chat-template-file", str(folder / "chat_template.jinja"),
            "--jinja",
            "--host", LOOPBACK, "--port", str(port),
            "-ngl", "99", "-c", "16384", "--parallel", "1", "--no-webui",
            "--reasoning", "off",
            *spec.extra,
        ]  # fmt: skip
    if spec.kind == "mlx":
        return prefix + [
            "--model", str(folder), "--host", LOOPBACK, "--port", str(port),
            "--chat-template-args", '{"enable_thinking": false}',
            *spec.extra,
        ]  # fmt: skip
    if spec.kind == "parakeet":
        return prefix + [str(folder), str(port)]
    return prefix + ["-m", str(whisper_model_path()), "--host", LOOPBACK, "--port", str(port), "--inference-path", "/v1/audio/transcriptions", "-nt", *spec.extra]  # fmt: skip


def free_port() -> int:
    with socket.socket() as s:
        s.bind((LOOPBACK, 0))
        return s.getsockname()[1]


# Runs the server and kills it when the brain (its parent) is gone.
_WATCHDOG = (
    'parent=$1; shift; "$@" & child=$!; '
    '(while kill -0 "$parent" 2>/dev/null; do sleep 2; done; kill "$child" 2>/dev/null) & '
    'wait "$child"'
)

StatusHook = Callable[[str | None], Awaitable[None]]
_hook: StatusHook | None = None


def set_status_hook(hook: StatusHook | None) -> None:
    """The session hears `hook("Loading the local model")` while a model loads and `hook(None)` after."""
    global _hook
    _hook = hook


async def _say(text: str | None) -> None:
    if _hook is not None:
        try:
            await _hook(text)
        except Exception:  # noqa: BLE001 - a status line never breaks a load
            pass


class LocalServer:
    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self.proc: subprocess.Popen | None = None
        self.port = 0
        self.last_start_s = 0.0  # seconds the last start took (load time)
        self.ready = False  # answered its readiness check
        self._lock: asyncio.Lock | None = None
        self.log_path = Path(os.environ.get("FREEFALL_LOCAL_LOG_DIR") or Path.home() / "Library" / "Logs" / "Freefall")

    @property
    def base_url(self) -> str:
        return f"http://{LOOPBACK}:{self.port}"

    def alive(self) -> bool:
        return self.ready and self.proc is not None and self.proc.poll() is None

    async def ensure(self) -> str:
        """The server's base URL (no /v1), starting it first when needed."""
        if self.alive() and self.port:
            return self.base_url
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            if self.alive() and self.port:
                return self.base_url
            reason = missing_reason(self.spec.key)
            if reason:
                raise LocalModelMissing(reason)
            await _say(LOADING_LABEL)
            try:
                await self._start()
            finally:
                await _say(None)
        return self.base_url

    async def _start(self) -> None:
        self.ready = False
        self.port = free_port()
        cmd = command_for(self.spec, self.port)
        try:
            self.log_path.mkdir(parents=True, exist_ok=True)
            log = open(self.log_path / f"local-{self.spec.key}.log", "ab")
        except OSError:
            log = subprocess.DEVNULL  # type: ignore[assignment]
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(  # noqa: S603 - fixed argv, no shell input
            ["/bin/sh", "-c", _WATCHDOG, "sh", str(os.getpid()), *cmd],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
            env={k: v for k, v in os.environ.items() if k not in _KEY_NAMES} | _OFFLINE,
        )
        deadline = t0 + self.spec.ready_timeout_s
        url = f"{self.base_url}{self.spec.ready_path}"
        async with httpx.AsyncClient(trust_env=False, timeout=2.0) as c:
            while True:
                if self.proc is None or self.proc.poll() is not None:
                    self.proc = None
                    raise LocalModelMissing(
                        f"The local {self.spec.label} model stopped while loading. See {self.log_path}/local-{self.spec.key}.log."
                    )
                try:
                    r = await c.get(url)
                    if r.status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                if time.perf_counter() > deadline:
                    self.stop()
                    raise LocalModelMissing(f"The local {self.spec.label} model took too long to load.")
                await asyncio.sleep(0.25)
        self.last_start_s = time.perf_counter() - t0
        self.ready = True

    def stop(self) -> None:
        proc, self.proc = self.proc, None
        self.ready = False
        if proc is None or proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


# API keys never reach a local model server.
_KEY_NAMES = {
    "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "CLAUDE_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY",
    "OPENROUTER_API_KEY", "DEEPSEEK_API_KEY", "AI_GATEWAY_API_KEY", "OPENAI_COMPATIBLE_API_KEY",
    "DEEPGRAM_API_KEY", "TYPESAFE_API_KEY", "DASHSCOPE_API_KEY",
}  # fmt: skip

# A model server never goes to the Hugging Face hub or anywhere else for files.
_OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1"}

_servers: dict[str, LocalServer] = {}


def server(key: str) -> LocalServer:
    if key not in _servers:
        _servers[key] = LocalServer(CATALOG[key])
    return _servers[key]


def shutdown_all() -> None:
    for s in list(_servers.values()):
        s.stop()


atexit.register(shutdown_all)

__all__ = [
    "CATALOG", "LOADING_LABEL", "LocalModelMissing", "LocalServer", "available", "missing_reason",
    "models_dir", "server", "set_status_hook", "shutdown_all",
]  # fmt: skip
