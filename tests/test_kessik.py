"""Kessik on Freefall: the Claude Code plan provider, the gate rules and the notes.

No network, no model and no OS input: the Claude Code CLI is a fake script, the
executor is the dry-run backend and frames are synthetic pixels.
"""

import asyncio
import os
import shutil
import stat
import struct
import subprocess
import sys
import textwrap

import pytest

from freefall.act.executor import Executor
from freefall.act.quartz import DryRunBackend
from freefall.brain import Brain, BrainConfig
from freefall.capture.ring import FrameRing
from freefall.clock import SessionClock
from freefall.commands import parse_line
from freefall.decide.fake import FakeDecider
from freefall.notes import COLORS, NoteBook, Pixels
from freefall.providers import get_provider
from freefall.providers.base import Message
from freefall.providers.claude_code import ClaudeCodeProvider, build_content, child_env
from freefall.providers.fake import FakeProvider
from freefall.safety import kessik
from freefall.safety.gate import SafetyGate
from freefall.safety.killswitch import KillSwitch
from freefall.types import DisplayGeometry, Frame

from brain_host import as_brain_host

DISPLAY = DisplayGeometry(1, 0, 0, 1512, 982, 2.0)


@pytest.fixture(autouse=True)
def macos_brain(monkeypatch):
    as_brain_host(monkeypatch, "macos")  # the gates below are macOS gates


# ------------------------------------------------------------ Claude Code provider
FAKE_CLI = textwrap.dedent(
    """
    import json, os, sys, time
    log = os.environ["FAKE_LOG"]
    line = sys.stdin.readline()
    msg = json.loads(line)
    with open(log, "a") as f:
        f.write(json.dumps({"argv": sys.argv[1:], "msg": msg, "env": sorted(os.environ)}) + "\\n")
    def ev(d):
        sys.stdout.write(json.dumps(d) + "\\n"); sys.stdout.flush()
    ev({"type": "system", "subtype": "init"})
    reply = os.environ.get("FAKE_REPLY", "click 10 10\\ndone \\"ok\\"\\n")
    for i in range(0, len(reply), 6):
        ev({"type": "stream_event", "event": {"type": "content_block_delta",
            "delta": {"type": "text_delta", "text": reply[i:i + 6]}}})
        time.sleep(float(os.environ.get("FAKE_DELAY", "0")))
    ev({"type": "result", "subtype": "success", "is_error": False, "result": reply,
        "usage": {"input_tokens": 1200, "output_tokens": 9}})
    """
)


def fake_cli(tmp_path, reply=None, delay=0.0):
    script = tmp_path / "claude_fake.py"
    script.write_text(FAKE_CLI)
    log = tmp_path / "log.jsonl"
    env = {"PATH": os.environ["PATH"], "FAKE_LOG": str(log), "FAKE_DELAY": str(delay)}
    if reply is not None:
        env["FAKE_REPLY"] = reply
    return [sys.executable, str(script), "--model", "sonnet"], env, log


async def collect(p, **kw):
    out = []
    async for d in p.stream([Message("system", "rules"), Message("user", "task")], **kw):
        out.append(d)
    return "".join(out)


def test_claude_code_streams_text_and_sends_the_screenshot_inline(tmp_path):
    argv, env, log = fake_cli(tmp_path)
    p = ClaudeCodeProvider("sonnet", argv=argv, env=env)
    frame = Frame(b"\xff\xd8jpegbytes", 1280, 831, 0.0)

    async def go():
        await p.warm()  # a spare process is ready before the request
        text = await collect(p, images=[frame])
        await p.close()
        return text

    text = asyncio.run(go())
    assert text == 'click 10 10\ndone "ok"\n'
    assert p.timing.input_tokens == 1200 and p.timing.output_tokens == 9
    rec = [__import__("json").loads(x) for x in log.read_text().splitlines()][0]
    content = rec["msg"]["message"]["content"]
    assert content[0]["type"] == "image" and content[0]["source"]["media_type"] == "image/jpeg"
    assert content[-1]["type"] == "text" and "rules" in content[-1]["text"] and "task" in content[-1]["text"]


def test_claude_code_kills_the_process_when_the_turn_stops(tmp_path):
    argv, env, _ = fake_cli(tmp_path, reply="click 10 10\n" + "x" * 600 + "\n", delay=0.02)
    p = ClaudeCodeProvider("sonnet", argv=argv, env=env)

    async def go():
        gen = p.stream([Message("user", "task")])
        first = await gen.__anext__()
        procs = list(p.live)
        await gen.aclose()  # Stop: the brain closes the stream
        await asyncio.sleep(0.05)
        await p.close()
        return first, procs

    first, procs = asyncio.run(go())
    assert first
    assert procs and all(pr.returncode is not None for pr in procs)  # no late reply can arrive


def test_claude_code_child_gets_no_api_key(tmp_path):
    env = child_env("/usr/bin/true", env={"HOME": "/x", "ANTHROPIC_API_KEY": "k", "OPENAI_API_KEY": "k", "LANG": "C"})
    assert "ANTHROPIC_API_KEY" not in env and "OPENAI_API_KEY" not in env and env["HOME"] == "/x"


def test_local_holo4_is_the_default_provider_and_anthropic_is_not():
    from freefall.config import Config

    # Everything runs on this Mac by default; Gemini through Antigravity is the opt-in fallback.
    assert Config().provider == "holo4:35b-a3b"
    assert Config().fallback_provider == "antigravity:gemini-4-neon-low" and Config().cloud_fallback is False
    assert not Config().provider.startswith("anthropic")
    p = get_provider("claude-code:", Config())
    assert isinstance(p, ClaudeCodeProvider) and p.model == "sonnet"


def test_build_content_puts_images_first():
    blocks = build_content([Message("system", "S"), Message("user", "U")], [Frame(b"j", 2, 2, 0.0)])
    assert [b["type"] for b in blocks] == ["image", "text"]


# ------------------------------------------------------------ Antigravity Gemini provider
FAKE_AGY = textwrap.dedent(
    """
    import json, os, re, sys, time
    log = os.environ["FAKE_LOG"]
    argv = sys.argv[1:]
    prompt = argv[argv.index("-p") + 1] if "-p" in argv else ""
    paths = re.findall(r"Screenshot image file: (\\S+)", prompt)
    img_bytes = [open(p, "rb").read().decode("latin1") for p in paths if os.path.exists(p)]
    with open(log, "a") as f:
        f.write(json.dumps({"argv": argv, "paths": paths, "img_bytes": img_bytes, "env": sorted(os.environ)}) + "\\n")
    reply = os.environ.get("FAKE_REPLY", 'click 10 10\\ndone "ok"\\n')
    for line in reply.splitlines(keepends=True):
        sys.stdout.write(line)
        sys.stdout.flush()
        time.sleep(float(os.environ.get("FAKE_DELAY", "0")))
    """
)


def fake_agy(tmp_path, reply=None, delay=0.0):
    script = tmp_path / "agy_fake.py"
    script.write_text(FAKE_AGY)
    log = tmp_path / "agy_log.jsonl"
    env = {"PATH": os.environ["PATH"], "FAKE_LOG": str(log), "FAKE_DELAY": str(delay)}
    if reply is not None:
        env["FAKE_REPLY"] = reply
    return [sys.executable, str(script)], env, log


def test_antigravity_command_line_uses_agy_print_model_and_image_path():
    from freefall.providers.antigravity import build_prompt, launch_argv, normalize_model

    prompt = build_prompt([Message("system", "rules"), Message("user", "click save")], ["/tmp/shot.jpg"])
    assert "/tmp/shot.jpg" in prompt and "rules" in prompt and "click save" in prompt

    low = launch_argv("/Users/me/.local/bin/agy", "gemini-4-neon-low", prompt)
    assert low[:5] == ["/Users/me/.local/bin/agy", "-p", prompt, "--model", "gemini-4-neon-low"]
    assert "--disable-slash-commands" in low

    med = launch_argv("/Users/me/.local/bin/agy", "gemini-4-neon-medium", prompt)
    assert med[:5] == ["/Users/me/.local/bin/agy", "-p", prompt, "--model", "gemini-4-neon-medium"]

    assert normalize_model("") == "gemini-4-neon-low"
    assert normalize_model("low") == "gemini-4-neon-low"
    assert normalize_model("medium") == "gemini-4-neon-medium"


def test_antigravity_streams_commands_with_image_path_and_cleans_up_temp_image(tmp_path):
    from freefall.providers.antigravity import AntigravityProvider

    prefix, env, log = fake_agy(tmp_path)
    p = AntigravityProvider("gemini-4-neon-medium", argv_prefix=prefix, env=env)
    frame = Frame(b"\xff\xd8jpegbytes", 1280, 831, 0.0)

    async def go():
        text = await collect(p, images=[frame])
        await p.close()
        return text

    text = asyncio.run(go())
    assert text == 'click 10 10\ndone "ok"\n'
    rec = [__import__("json").loads(x) for x in log.read_text().splitlines()][0]
    assert "-p" in rec["argv"] and "--model" in rec["argv"]
    assert rec["argv"][rec["argv"].index("--model") + 1] == "gemini-4-neon-medium"
    assert len(rec["paths"]) == 1 and rec["paths"][0].endswith(".jpg")
    assert rec["img_bytes"] == ["\xff\xd8jpegbytes"]
    # Temp screenshot is deleted right after the turn finishes.
    assert not os.path.exists(rec["paths"][0])


def test_antigravity_kills_process_when_turn_stops(tmp_path):
    from freefall.providers.antigravity import AntigravityProvider

    prefix, env, _ = fake_agy(tmp_path, reply="click 10 10\n" + "wait 50\n" * 40, delay=0.02)
    p = AntigravityProvider("gemini-4-neon-low", argv_prefix=prefix, env=env)

    async def go():
        gen = p.stream([Message("user", "task")])
        first = await gen.__anext__()
        procs = list(p.live)
        await gen.aclose()
        await asyncio.sleep(0.05)
        await p.close()
        return first, procs

    first, procs = asyncio.run(go())
    assert first.strip() == "click 10 10"
    assert procs and all(pr.returncode is not None for pr in procs)


def test_antigravity_child_gets_no_api_key_and_needs_none():
    from freefall.cli import _key_vendor
    from freefall.config import Config
    from freefall.providers.antigravity import AntigravityProvider, child_env

    env = child_env(
        "/usr/bin/true",
        env={
            "HOME": "/x",
            "GEMINI_API_KEY": "k",
            "GOOGLE_API_KEY": "k",
            "ANTHROPIC_API_KEY": "k",
            "OPENAI_API_KEY": "k",
            "LANG": "C",
        },
    )
    for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        assert key not in env
    assert env["HOME"] == "/x"

    p_default = get_provider("antigravity:", Config())
    assert isinstance(p_default, AntigravityProvider) and p_default.model == "gemini-4-neon-low"
    p_med = get_provider("agy:gemini-4-neon-medium", Config())
    assert isinstance(p_med, AntigravityProvider) and p_med.model == "gemini-4-neon-medium"
    assert _key_vendor("antigravity:gemini-4-neon-low") is None
    assert _key_vendor("agy:gemini-4-neon-medium") is None


# ------------------------------------------------------------ deny list and gate
@pytest.mark.parametrize("app", ["Passwords", "Keychain Access", "Health", "com.apple.SecurityAgent"])
def test_open_a_denied_app_is_refused_even_with_full_access(app):
    gate = SafetyGate(None, platform="macos")
    v = gate.rule_check(parse_line(f'open "{app}"'))
    assert v is not None and v.action == "deny" and "deny list" in v.reason


def test_open_an_ordinary_app_is_not_refused_by_the_deny_list():
    gate = SafetyGate(None, platform="macos")
    assert gate.kessik_check(parse_line('open "TextEdit"')) is None


def test_policy_full_access_and_allow_list():
    full = kessik.AccessPolicy(full_access=True)
    assert full.check_app("com.apple.TextEdit") is None
    assert "deny list" in full.check_app("com.apple.Passwords")
    narrow = kessik.AccessPolicy(full_access=False, allow_apps=["com.apple.TextEdit"])
    assert narrow.check_app("com.apple.TextEdit") is None
    assert "allow_apps" in narrow.check_app("com.google.Chrome")
    assert "password prompt" in full.frame_refusal("com.apple.finder", ["com.apple.finder", "com.apple.SecurityAgent"])


def test_password_field_and_edited_field_are_refused():
    gate = SafetyGate(None, platform="macos")
    secure = {"role": "AXSecureTextField", "title": "Password", "value": ""}
    assert gate.kessik_check(_el_type(secure)).action == "deny"
    field = {"role": "AXTextField", "title": "Name", "value": "draft"}
    gate.fields.observe([field])
    assert gate.kessik_check(_el_type(field)) is None
    gate.fields.observe([{**field, "value": "the person typed this"}])  # Reach did not type it
    v = gate.kessik_check(_el_type(field))
    assert v is not None and "edited" in v.reason
    # A change Reach made itself does not count as an edit.
    g2 = SafetyGate(None, platform="macos")
    g2.fields.observe([field])
    g2.fields.typed(field)
    g2.fields.observe([{**field, "value": "Reach typed this"}])
    assert g2.kessik_check(_el_type(field)) is None


def _el_type(el):
    from freefall.commands import Command

    return Command("el_type", {"element": el, "text": "x", "id": 1}, 'type #1 "x"', 0)


def make(script, delay=0.0, **cfg):
    clock = SessionClock()
    ring = FrameRing()
    ring.push(Frame(b"\xff\xd8jpeg", 1280, 831, clock.now(), display=DISPLAY))
    backend = DryRunBackend()
    ks = KillSwitch()
    provider = FakeProvider(script=script, chunk=4, delay_s=delay)
    decider = FakeDecider({"risk": 0, "step_done": 0.9})
    brain = Brain(
        provider=provider,
        decider=decider,
        ring=ring,
        executor=Executor(backend, clock, ks),
        gate=SafetyGate(decider, platform="macos"),
        clock=clock,
        killswitch=ks,
        config=BrainConfig(**{"max_turns": 2, "platform": "macos", **cfg}),
        printer=lambda msg: None,
    )
    return brain, provider, backend, ks


def test_a_frame_showing_a_denied_app_never_reaches_the_model():
    brain, provider, backend, ks = make('click 10 10\ndone "ok"\n')
    brain.ring.newest().meta["visible_apps"] = ["com.apple.finder", "com.apple.Passwords"]
    asyncio.run(brain.run("look at my passwords"))
    assert provider.calls == []  # nothing was sent to the planner
    assert ks.stopped and "Passwords" in (ks.reason or "")
    assert backend.posted == []


def test_the_client_front_app_is_checked_too():
    brain, provider, backend, ks = make('done "ok"\n', app_client=True)
    brain.client_front = lambda: "com.apple.keychainaccess"
    asyncio.run(brain.run("open my keychain"))
    assert provider.calls == [] and ks.stopped


def test_no_action_runs_after_stop_in_a_streaming_turn():
    # The model is still streaming lines when the person stops (Esc twice, Stop,
    # a takeover). Every line that arrives after the stop is skipped, never sent.
    script = "click 10 10\n" + "wait 50\n" + "x" * 300 + "\nclick 20 20\ntype \"late\"\nclick 30 30\n"
    brain, provider, backend, ks = make(script, delay=0.01, verify_done=False)
    downs = []

    real_post = backend.post

    def post(ev):
        real_post(ev)
        if ev.kind == "mouse_down":
            downs.append(ev)
            ks.trigger("Stop")  # the person stops right after the first click

    backend.post = post
    asyncio.run(brain.run("test"))
    assert len(downs) == 1
    assert not any(e.kind == "unicode" for e in backend.posted)


# ------------------------------------------------------------ notes
VIDEO = (100, 60, 400, 225)  # the stand-in video, frame px


def canvas(w=900, h=700):
    return [[(250, 250, 250)] * w for _ in range(h)]


def fill(img, box, c):
    x, y, w, h = box
    for yy in range(y, y + h):
        row = img[yy]
        for xx in range(x, x + w):
            row[xx] = c


def to_pixels(img):
    h, w = len(img), len(img[0])
    return Pixels(w, h, bytes(v for row in img for p in row for v in p))


def hexrgb(name):
    v = COLORS[name]
    return (v >> 16) & 0xFF, (v >> 8) & 0xFF, v & 0xFF


def screen(note_box=None, bg=None, ink=None, text_box=None):
    img = canvas()
    fill(img, VIDEO, (20, 20, 20))
    if note_box:
        fill(img, note_box, hexrgb(bg) if bg else (235, 235, 240))
    if text_box and ink:
        fill(img, text_box, hexrgb(ink))
    return to_pixels(img)


def frame_at(t):
    return Frame(b"", 900, 700, t)


def card(line, book, t):
    cmd = parse_line(line, width=900, height=700)
    assert cmd.verb == "card", cmd
    book.sent(cmd, t)
    return cmd


def test_owner_note_sequence_is_verified_from_fresh_captures():
    """Note below the video; text red; larger; green background. Each step is
    checked against a new capture, and a step that did not happen is reported."""
    book = NoteBook()
    below = VIDEO[1] + VIDEO[3] + 20  # the model read the video's bottom edge from the screenshot

    # 1. A plain note below the video: sent, and the model is told to look itself.
    card(f'card 300 {below} "Watch this part" @n1 keep', book, 1.0)
    out = book.verify(frame_at(2.0), screen((200, below, 220, 60)))
    assert "plain glass note" in out[0] and book.last == "n1"

    # 2. "Make the text red": the red text is found below the video.
    card(f'card 300 {below} "Watch this part" @n1 keep color=red', book, 3.0)
    out = book.verify(frame_at(4.0), screen((200, below, 220, 60), ink="red", text_box=(215, below + 25, 120, 12)))
    assert out[0].startswith("note @n1: seen, red text at")
    seen_y = book.notes["n1"].seen[1]
    assert seen_y >= VIDEO[1] + VIDEO[3]  # below the video, from pixels

    # 3. "Make it larger": the text region must grow, or the check says so.
    card(f'card 300 {below} "Watch this part" @n1 keep color=red size=20', book, 5.0)
    out = book.verify(frame_at(6.0), screen((200, below, 220, 60), ink="red", text_box=(215, below + 25, 120, 12)))
    assert "Problem: not larger than before" in out[0]  # the overlay did not change: never claimed
    card(f'card 300 {below} "Watch this part" @n1 keep color=red size=20', book, 7.0)
    book.notes["n1"].grew = True
    book.notes["n1"].seen = (215, below + 25, 120, 12)
    out = book.verify(frame_at(8.0), screen((200, below, 320, 90), ink="red", text_box=(215, below + 30, 200, 22)))
    assert "larger than before" in out[0] and "Problem" not in out[0]

    # 4. "Give it a green background": the green fill holds the red text.
    card(f'card 300 {below} "Watch this part" @n1 keep color=red size=20 bg=green', book, 9.0)
    out = book.verify(
        frame_at(10.0), screen((200, below, 320, 90), bg="green", ink="red", text_box=(215, below + 30, 200, 22))
    )
    assert "green fill at" in out[0] and "red text inside" in out[0] and "Problem" not in out[0]
    x, y, w, h = book.notes["n1"].seen
    assert y >= VIDEO[1] + VIDEO[3] and w >= 300

    # A note missing from the capture is reported as not seen.
    card(f'card 300 {below} "Watch this part" @n1 keep color=red size=20 bg=green', book, 11.0)
    out = book.verify(frame_at(12.0), screen())
    assert "NOT seen" in out[0]

    # Remove: erase @n1 forgets it.
    book.sent(parse_line("erase @n1"), 13.0)
    assert book.notes == {} and book.last is None


def test_a_frame_from_before_the_note_is_not_used_to_verify_it():
    book = NoteBook()
    card('card 300 320 "x" @n1 keep bg=green', book, 5.0)
    assert book.verify(frame_at(5.05), screen()) == []  # not yet drawn: wait for a newer capture


def test_note_options_round_trip_through_the_parser():
    cmd = parse_line('card 300 320 "Hi" @n1 keep color=red bg=green size=20 layer=back', width=900, height=700)
    assert cmd.args["bg"] == "green" and cmd.args["size"] == 20 and cmd.args["layer"] == "back"
    again = parse_line(cmd.raw, width=900, height=700)
    assert again.args == cmd.args
    assert parse_line('card 1 1 "x" size=99', width=900, height=700).reason.startswith("size must be")
    assert parse_line('card 1 1 "x" bg=nope', width=900, height=700).reason.startswith("unknown bg")


def test_per_note_layer_tracked_independently_in_notebook():
    book = NoteBook()
    card('card 100 100 "First" @n1 keep', book, 1.0)
    card('card 200 200 "Second" @n2 keep', book, 2.0)
    assert book.notes["n1"].layer == "front" and book.notes["n2"].layer == "front"
    # Send only @n1 to the back; @n2 stays in front.
    card('card 100 100 "First" @n1 keep layer=back', book, 3.0)
    assert book.notes["n1"].layer == "back" and book.notes["n2"].layer == "front"
    # Updating @n1's colour without layer= keeps @n1 in the back.
    card('card 100 100 "First" @n1 keep color=red', book, 4.0)
    assert book.notes["n1"].layer == "back" and book.notes["n2"].layer == "front"
    # Bringing @n1 forward changes only @n1.
    card('card 100 100 "First" @n1 keep color=red layer=front', book, 5.0)
    assert book.notes["n1"].layer == "front" and book.notes["n2"].layer == "front"


@pytest.mark.skipif(shutil.which("sips") is None, reason="macOS sips reads the JPEG")
def test_pixels_read_a_real_jpeg(tmp_path):
    w, h = 64, 48
    row = (w * 3 + 3) & ~3
    body = bytearray()
    g = hexrgb("green")
    for y in range(h):
        line = bytearray()
        for x in range(w):
            r, gg, b = g if x < 32 else (255, 255, 255)
            line += bytes((b, gg, r))
        body += line + b"\0" * (row - len(line))
    bmp = b"BM" + struct.pack("<IHHI", 54 + len(body), 0, 0, 54) + struct.pack(
        "<IiiHHIIiiII", 40, w, h, 1, 24, 0, len(body), 2835, 2835, 0, 0
    ) + bytes(body)
    (tmp_path / "a.bmp").write_bytes(bmp)
    subprocess.run(["sips", "-s", "format", "jpeg", str(tmp_path / "a.bmp"), "--out", str(tmp_path / "a.jpg")],
                   check=True, capture_output=True)
    px = Pixels.from_jpeg((tmp_path / "a.jpg").read_bytes())
    assert px is not None and (px.width, px.height) == (w, h)
    r, gg, b = px.at(5, 5)
    assert abs(r - g[0]) < 40 and abs(gg - g[1]) < 40 and abs(b - g[2]) < 40
    assert px.at(60, 5)[0] > 200


FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "kessik_notes")


@pytest.mark.skipif(shutil.which("sips") is None, reason="macOS sips reads the JPEG")
def test_verifier_on_the_overlay_s_own_renders():
    """The four JPEGs are the overlay's real note view, rendered offscreen by
    app/Tests/FreefallClientTests/KessikNoteRenderTests.swift (KESSIK_NOTE_SHOTS)
    below a stand-in video at 100 60 400 225, then saved at JPEG quality 70."""
    steps = [
        ("1-plain", "", "plain glass note"),
        ("2-red", " color=red", "seen, red text at"),
        ("3-larger", " color=red size=22", "larger than before"),
        ("4-green", " color=red size=22 bg=green", "green fill at"),
        ("2-red", " color=red size=22 bg=green", "NOT seen"),  # the fill never appeared
    ]
    book = NoteBook()
    for i, (name, opts, want) in enumerate(steps):
        card(f'card 300 297 "Watch this part" @n1 keep{opts}', book, 2.0 * i)
        with open(os.path.join(FIXTURES, name + ".jpg"), "rb") as f:
            out = book.verify(Frame(f.read(), 900, 700, 2.0 * i + 1))
        assert want in out[0], (name, out)
        assert "Problem" not in out[0], out
        if book.notes["n1"].seen:
            assert book.notes["n1"].seen[1] >= 285  # below the video's bottom edge
    # The plain render does not pass for red text: only its accent stripe is red-ish.
    book = NoteBook()
    card('card 300 297 "Watch this part" @n1 keep color=red', book, 0.0)
    with open(os.path.join(FIXTURES, "1-plain.jpg"), "rb") as f:
        assert "NOT seen" in book.verify(Frame(f.read(), 900, 700, 1.0))[0]
