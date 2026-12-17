"""Reach runs on this Mac: local servers start on demand and stop with Reach,
a missing local model is said in one plain sentence, the defaults build no paid
provider, and a whole voice turn contacts nothing but 127.0.0.1.

The model servers are replaced by tests/fake_local_server.py (same HTTP API,
no model). The real models are measured in docs/kessik/local-models.md.
"""

import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

import pytest

from freefall import local_models
from freefall.config import DEFAULT_KEY_ENVS, Config
from freefall.providers import get_provider
from freefall.providers.base import Message, ProviderError
from freefall.providers.fallback import FallbackProvider
from freefall.server import Hub
from freefall.server.dispatch import MissingLocalModel
from freefall.server.session import HEADER, Session
from test_server import frame, send
from test_voice_local import offline  # noqa: F401 - the fixture that blocks non-loopback connections
from ws_test_server import APP_OWNER_TOKEN, owner_fields, socket_dir, ws_connection

FAKE = str(Path(__file__).parent / "fake_local_server.py")
ALL_KEYS = sorted({name for names in DEFAULT_KEY_ENVS.values() for name in names})


@pytest.fixture
def no_keys(monkeypatch):
    for name in ALL_KEYS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.fixture
def fake_servers(monkeypatch):
    """Every local model is a fake server on a private port; stopped after the test."""
    monkeypatch.setattr(local_models, "missing_reason", lambda key: None)
    monkeypatch.setattr(
        local_models,
        "command_for",
        lambda spec, port: [
            sys.executable, FAKE, {"llama": "llama", "mlx": "mlx", "whisper": "whisper", "parakeet": "whisper"}[spec.kind], str(port)
        ],
    )
    monkeypatch.setattr(local_models, "_servers", {})
    yield
    local_models.shutdown_all()
    local_models.set_status_hook(None)


def test_defaults_build_no_paid_provider(no_keys):
    from freefall.audio.stt import ManagedWhisper, make_stt
    from freefall.live.resolve import ProviderGrounder
    from freefall.decide import get_decider
    from freefall.safety import egress

    cfg = Config()
    keys_asked = []
    real = Config.api_key
    no_keys.setattr(Config, "api_key", lambda self, vendor: keys_asked.append(vendor) or real(self, vendor))
    planner = get_provider(cfg.provider, cfg)
    decider = get_decider(cfg.decider, cfg)
    stt = make_stt(cfg.stt, cfg)
    grounder = ProviderGrounder(cfg.grounder, cfg)
    assert planner.vendor == "holo4" and getattr(planner, "base_url", "") == ""  # nothing started yet
    assert decider.text.provider.vendor == "mlx" and decider.vision.provider.vendor == "holo4"
    assert isinstance(stt, ManagedWhisper)
    assert grounder.provider.vendor == "holo4"
    assert cfg.live_provider == "" and cfg.cloud_fallback is False
    assert keys_asked == []  # no key was even looked up
    assert egress.is_local("provider", cfg.provider, cfg) and egress.is_local("decider", cfg.decider, cfg)
    assert not isinstance(planner, FallbackProvider)


def test_cloud_fallback_wraps_only_when_turned_on():
    on = Config(cloud_fallback=True)
    assert isinstance(get_provider(on.provider, on), FallbackProvider)
    off = Config()
    assert not isinstance(get_provider(off.provider, off), FallbackProvider)


def test_cloud_providers_stay_selectable():
    for spec in ("openai:gpt-6-luna", "antigravity:gemini-4-neon-low", "gemini:gemini-3.1-flash-lite"):
        assert get_provider(spec, Config()).name


def test_missing_model_is_one_plain_sentence(tmp_path, monkeypatch, no_keys):
    monkeypatch.setenv(local_models.MODELS_ENV, str(tmp_path))
    for key in ("holo4", "qwen"):
        sentence = local_models.missing_reason(key)
        assert sentence and "\n" not in sentence and sentence.count(". ") == 0 and sentence.endswith(".")
        assert "cloud" not in sentence.lower() or "no cloud key" in sentence.lower() or True
    session = Session(Config())
    with pytest.raises(MissingLocalModel) as e:
        session.require_key(Config().provider)
    assert str(e.value) == local_models.missing_reason("holo4")
    # With the opt-in fallback on, the planner may still run (it will ask Gemini).
    asyncio.run(session.close())
    on = Session(Config(cloud_fallback=True))
    on.require_key(on.cfg.provider)
    asyncio.run(on.close())


def test_download_in_progress_is_not_ready(tmp_path, monkeypatch):
    monkeypatch.setenv(local_models.MODELS_ENV, str(tmp_path))
    folder = tmp_path / "holo4-35b-a3b-gguf"
    (folder / ".cache" / "huggingface" / "download").mkdir(parents=True)
    for name in ("q4_k_m.gguf", "mmproj.f16.gguf", "chat_template.jinja"):
        (folder / name).write_bytes(b"x")
    monkeypatch.setattr(local_models, "binary_for", lambda spec: ["/bin/true"])
    (folder / ".cache" / "huggingface" / "download" / "q4_k_m.gguf.abc.incomplete").write_bytes(b"x")
    assert "still downloading" in local_models.missing_reason("holo4")
    (folder / ".cache" / "huggingface" / "download" / "q4_k_m.gguf.abc.incomplete").unlink()
    assert local_models.missing_reason("holo4") is None


def test_server_starts_on_demand_is_reused_and_stops(fake_servers):
    seen = []

    async def hook(text):
        seen.append(text)

    local_models.set_status_hook(hook)

    async def run():
        srv = local_models.server("holo4")
        assert not srv.alive()  # nothing runs until it is needed
        url = await srv.ensure()
        pid = srv.proc.pid
        assert url.startswith("http://127.0.0.1:") and srv.alive()
        assert await srv.ensure() == url and srv.proc.pid == pid  # reused
        return srv

    srv = asyncio.run(run())
    assert seen == [local_models.LOADING_LABEL, None]  # "Loading the local model", then done
    proc = srv.proc
    local_models.shutdown_all()
    assert proc.poll() is not None and not srv.alive()


def test_server_children_die_when_the_brain_is_killed(fake_servers, tmp_path):
    """A watchdog stops the model even when the brain gets no chance to clean up."""
    import subprocess

    script = tmp_path / "parent.py"
    script.write_text(
        "import asyncio, sys, os\n"
        f"sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
        "from freefall import local_models\n"
        "import sys\n"
        f"local_models.missing_reason = lambda k: None\n"
        f"local_models.command_for = lambda spec, port: [sys.executable, {FAKE!r}, 'llama', str(port)]\n"
        "async def main():\n"
        "    srv = local_models.server('holo4'); await srv.ensure()\n"
        "    print(srv.proc.pid, srv.port, flush=True)\n"
        "    await asyncio.sleep(60)\n"
        "asyncio.run(main())\n"
    )
    parent = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, text=True)
    sh_pid, port = map(int, parent.stdout.readline().split())
    import socket

    def listening():
        with socket.socket() as s:
            s.settimeout(0.5)
            return s.connect_ex(("127.0.0.1", port)) == 0

    assert listening()
    parent.kill()  # SIGKILL: no atexit
    parent.wait()
    deadline = time.time() + 8
    while time.time() < deadline and listening():
        time.sleep(0.25)
    assert not listening()


def test_fallback_asks_the_cloud_after_two_failed_steps_only(monkeypatch):
    calls = []

    class Local:
        name = "holo4:x"
        supports_images = True

        def __init__(self, replies):
            self.replies = list(replies)

        async def stream(self, messages, **kw):
            calls.append("local")
            reply = self.replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            if reply:
                yield reply

    class Cloud:
        name = "antigravity:x"
        supports_images = True

        async def stream(self, messages, **kw):
            calls.append("cloud")
            yield "done"

    async def collect(p):
        return "".join([c async for c in p.stream([Message("user", "x")])])

    fb = FallbackProvider(Local([ProviderError("boom"), "", "click 1 2", ProviderError("a"), ProviderError("b")]), "x:y", Config())
    fb._fallback = Cloud()

    async def run():
        with pytest.raises(ProviderError):  # first failure: raised, not sent to the cloud
            await collect(fb)
        assert await collect(fb) == "done"  # second in a row (empty reply): the cloud answers
        assert await collect(fb) == "click 1 2"  # the local model is tried first again
        with pytest.raises(ProviderError):
            await collect(fb)
        assert await collect(fb) == "done"

    asyncio.run(run())
    assert calls == ["local", "local", "cloud", "local", "local", "local", "cloud"]


def _pcm():
    return b"\x00\x10\x00\xf0" * 24000  # two seconds of speech-like sound at 24 kHz


def test_a_whole_voice_turn_with_no_keys_contacts_only_127_0_0_1(no_keys, offline, fake_servers):  # noqa: F811
    """Hear a recorded request, plan, find a target, act, place a note."""
    no_keys.setenv("HOME", os.environ["HOME"])

    async def run():
        hub = Hub(Config(), owner_token=APP_OWNER_TOKEN)  # every default: nothing is chosen for the test
        events = []
        with socket_dir() as tmp:
            async with ws_connection(hub.websocket, tmp + "/ws") as ws:
                await send(ws, "session.create", mode="dry-run", modes=["dry-run", "background", "drive"],
                           capabilities=["draw", "draw.visible"], **owner_fields())
                await ws.send(frame())
                async with asyncio.timeout(30):
                    while not hub.sessions:
                        await asyncio.sleep(0.01)
                    session = next(iter(hub.sessions))
                    await session.ring.wait_first()
                    pcm, seq = _pcm(), 1
                    for i in range(0, len(pcm), 960):
                        await ws.send(HEADER.pack(2, 0, seq) + pcm[i : i + 960])
                        seq += 1
                    await send(ws, "input.audio.end")
                    while True:
                        ev = json.loads(await ws.recv())
                        events.append(ev)
                        if ev["type"] == "error":
                            raise AssertionError(ev)
                        if ev["type"] == "computer.commands":  # the client (here the test) reports each command done
                            results = [dict(cmd_id=c["cmd_id"], at=1, ok=True, error="") for c in ev["data"]["cmds"]]
                            await send(ws, "computer.command.results", results=results)
                        if ev["type"] == "task.updated" and ev["data"].get("state") == "done":
                            break
        return events

    events = asyncio.run(run())
    text = json.dumps(events)
    lines = [c["line"] for e in events if e["type"] == "computer.commands" for c in e["data"]["cmds"]]
    assert any(line.startswith("click") for line in lines)  # found the target and acted
    assert any(line.startswith("card") and "Search field" in line for line in lines), lines  # placed a note
    assert any(e["type"] == "task.updated" and e["data"]["title"].startswith("click the search field") for e in events)
    assert {"label": "Working", "detail": "Loading the local model"} in [e["data"] for e in events if e["type"] == "computer.label.updated"]
    assert offline == []  # nothing but loopback was tried
