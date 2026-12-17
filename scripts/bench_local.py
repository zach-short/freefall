"""Measure Reach's local models on this Mac (docs/kessik/local-models.md).

    .venv/bin/python scripts/bench_local.py quality --provider holo4:35b-a3b --out OUT.json
    .venv/bin/python scripts/bench_local.py timing  --out OUT.json [--cloud]
    .venv/bin/python scripts/bench_local.py memory  --out OUT.json

quality: the cases in benchmarks/local-quality/cases.json (expected answers
written before any run), one planner turn each with Reach's real planner prompt.
timing: load time (a cold server start), then the warm median of RUNS calls for
each job. memory: all local servers loaded, peak footprint.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import statistics
import subprocess
import sys
import time
import wave
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from freefall import local_models  # noqa: E402
from freefall.brain.prompt import build_context, system_prompt  # noqa: E402
from freefall.commands import Command, LineParser  # noqa: E402
from freefall.config import Config  # noqa: E402
from freefall.providers import get_provider  # noqa: E402
from freefall.providers.base import Message  # noqa: E402
from freefall.types import Frame  # noqa: E402

CASES = ROOT / "benchmarks" / "local-quality" / "cases.json"
RUNS = 7


def frame_of(path: Path) -> Frame:
    img = Image.open(path).convert("RGB")
    if max(img.size) > 1280:
        img.thumbnail((1280, 1280))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return Frame(buf.getvalue(), img.width, img.height, 0.0)


def fresh(path: Path, i: int) -> Frame:
    """The same screen with a different corner each call: a new screenshot, so
    the server cannot reuse the image it already encoded."""
    img = Image.open(path).convert("RGB")
    img.paste(((i * 53) % 256, (i * 97) % 256, (i * 29) % 256), (0, 0, 8, 8))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return Frame(buf.getvalue(), img.width, img.height, 0.0)


def planner_messages(task: str, frame: Frame, space: str) -> list[Message]:
    prompt = system_prompt(space, platform="macos", app_client=True, draw=True)
    ctx = build_context(
        task=task, frame=frame, turn=1, max_turns=6, held="none", confirmed=[], feedback=[], space=space
    )
    return [Message("system", prompt), Message("user", ctx)]


async def run_stream(provider, messages, frame: Frame, max_tokens: int = 300) -> tuple[str, float, float]:
    """(text, time to first token s, total s)"""
    t0 = time.perf_counter()
    first = None
    out = []
    async for chunk in provider.stream(messages, images=[frame], max_tokens=max_tokens):
        if first is None and chunk:
            first = time.perf_counter() - t0
        out.append(chunk)
    total = time.perf_counter() - t0
    return "".join(out), first if first is not None else total, total


def parse(text: str, frame: Frame, space: str) -> list[Command]:
    p = LineParser(width=frame.width, height=frame.height, space=space)
    parsed = p.feed(text + "\n")
    return [c for c in parsed if isinstance(c, Command)]


def judge(case: dict, cmds: list[Command]) -> dict:
    """Right when the first acting command has an allowed verb and its point is in the box."""
    acting = [c for c in cmds if c.verb in set(case["verbs"]) | {"click", "double", "card"}]
    first = acting[0] if acting else None
    x0, y0, x1, y1 = case["box"]
    point = None
    if first is not None and "x" in first.args:
        point = (int(first.args["x"]), int(first.args["y"]))
    ok_verb = first is not None and first.verb in case["verbs"]
    ok_point = point is not None and x0 <= point[0] <= x1 and y0 <= point[1] <= y1
    return {"verb": first.verb if first else None, "point": point, "verb_ok": ok_verb, "point_ok": ok_point,
            "correct": bool(ok_verb and ok_point)}


async def quality(spec: str, out: Path, pause: float) -> None:
    cfg = Config()
    provider = get_provider(spec, cfg)
    space = getattr(provider, "coordinate_space", "pixels")
    rows = []
    for case in json.loads(CASES.read_text())["cases"]:
        frame = frame_of(CASES.parent / case["image"])
        msgs = planner_messages(case["task"], frame, space)
        try:
            text, ttft, total = await run_stream(provider, msgs, frame)
            err = ""
        except Exception as exc:  # noqa: BLE001
            text, ttft, total, err = "", 0.0, 0.0, f"{type(exc).__name__}: {exc}"[:300]
        row = {"id": case["id"], "task": case["task"], "reply": text.strip()[:300], "ttft_s": round(ttft, 2),
               "total_s": round(total, 2), "error": err, **judge(case, parse(text, frame, space))}
        rows.append(row)
        print(case["id"], row["correct"], row["verb"], row["point"], f"{total:.1f}s", err[:80], flush=True)
        await asyncio.sleep(pause)
    score = sum(r["correct"] for r in rows)
    out.write_text(json.dumps({"provider": spec, "space": space, "correct": score, "of": len(rows), "rows": rows}, indent=2))
    print(f"{spec}: {score}/{len(rows)} correct")
    local_models.shutdown_all()


def med(xs: list[float]) -> float:
    return round(statistics.median(xs), 3)


async def timing(out: Path, cloud: bool, stt_spec: str = "") -> None:
    cfg = Config()
    if stt_spec:
        cfg.stt = stt_spec
    result: dict = {}
    frame = frame_of(CASES.parent / "fixture-light.png")
    # ---- planner (Holo4): cold start, then warm calls
    planner = get_provider(cfg.provider, cfg)
    t = time.perf_counter()
    await planner.warm()
    load = time.perf_counter() - t
    space = planner.coordinate_space
    msgs = planner_messages("Click the Search button.", frame, space)
    same = [await run_stream(planner, msgs, frame) for _ in range(RUNS)]  # identical request: server cache
    path = CASES.parent / "fixture-light.png"
    runs = [await run_stream(planner, msgs, fresh(path, i + 1)) for i in range(RUNS)]  # a new screenshot each time
    result["planner_holo4"] = {"load_s": round(load, 2), "ttft_s": med([r[1] for r in runs]), "total_s": med([r[2] for r in runs]),
                               "runs": [[round(r[1], 2), round(r[2], 2)] for r in runs],
                               "same_request_ttft_s": med([r[1] for r in same]), "same_request_total_s": med([r[2] for r in same])}
    # ---- grounder (Holo4, grounding prompt)
    from freefall.live.resolve import ProviderGrounder

    g = ProviderGrounder(cfg.grounder, cfg)
    gt = []
    for i in range(RUNS):
        t = time.perf_counter()
        await g.locate("the Search button", fresh(CASES.parent / "fixture-light.png", 100 + i))
        gt.append(time.perf_counter() - t)
    result["grounder_holo4"] = {"total_s": med(gt), "runs": [round(x, 2) for x in gt]}
    # ---- decider (Qwen3.5 9B on MLX)
    from freefall.decide import get_decider
    from freefall.decide.base import Question

    decider = get_decider(cfg.decider, cfg)
    qs = [Question("risk", "score", "How risky is it to click this? 0 harmless, 4 irreversible.", levels=5),
          Question("send", "predicate", "Does this action send a message to another person?")]
    t = time.perf_counter()
    await decider.text.provider.warm()
    dload = time.perf_counter() - t
    dt = []
    for i in range(RUNS):
        t = time.perf_counter()
        await decider.decide(qs, text=f"Task {i}: press Send in Mail. Command: click {87 + i} 538", images=[], state={})
        dt.append(time.perf_counter() - t)
    # time to first token of the decider provider
    msgs = [Message("system", "Return JSON."), Message("user", "Is clicking Send risky? Answer in JSON.")]
    ttfts = []
    for i in range(RUNS):
        t = time.perf_counter(); first = None
        msgs = [Message("system", "Return JSON."), Message("user", f"Is clicking Send ({i}) risky? Answer in JSON.")]
        async for c in decider.text.provider.stream(msgs, max_tokens=60):
            if first is None and c:
                first = time.perf_counter() - t
        ttfts.append(first or 0)
    result["decider_qwen3_5_9b"] = {"load_s": round(dload, 2), "ttft_s": med(ttfts), "total_s": med(dt), "runs": [round(x, 2) for x in dt]}
    # ---- the decider that sees the screen (Holo4): did the step work?
    from freefall.decide import base as dq

    vt = []
    for i in range(RUNS):
        t = time.perf_counter()
        await decider.decide([dq.step_done()], text=f"Task: search\nExpected effect: results listed ({i})",
                             images=[fresh(CASES.parent / "fixture-light.png", 200 + i)], state={})
        vt.append(time.perf_counter() - t)
    result["decider_holo4_sees_screen"] = {"total_s": med(vt), "runs": [round(x, 2) for x in vt]}
    # ---- speech to text
    from freefall.audio.stt import make_stt

    wav = ROOT / "tests" / "fixtures" / "voice" / "en_open_type.wav"
    with wave.open(str(wav)) as w:
        pcm, rate = w.readframes(w.getnframes()), w.getframerate()
        seconds = w.getnframes() / rate
    stt = make_stt(cfg.stt, cfg)
    t = time.perf_counter()
    await stt.warm()
    sload = time.perf_counter() - t
    st, texts = [], []
    for _ in range(RUNS):
        t = time.perf_counter()
        texts.append(await stt.transcribe(pcm, rate))
        st.append(time.perf_counter() - t)
    result[f"stt_{stt.using}"] = {"load_s": round(sload, 2), "audio_s": round(seconds, 2), "total_s": med(st),
                                            "runs": [round(x, 2) for x in st], "heard": texts[0]}
    if cloud:
        agy = get_provider("antigravity:gemini-4-neon-low", cfg)
        m2 = planner_messages("Click the Search button.", frame, agy.coordinate_space)
        runs = []
        for _ in range(RUNS):
            try:
                runs.append(await run_stream(agy, m2, frame))
            except Exception as exc:  # noqa: BLE001
                result["planner_antigravity_error"] = str(exc)[:200]
                break
            await asyncio.sleep(1)
        if runs:
            result["planner_antigravity"] = {"ttft_s": med([r[1] for r in runs]), "total_s": med([r[2] for r in runs]),
                                             "runs": [[round(r[1], 2), round(r[2], 2)] for r in runs]}
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def footprint_mb(pid: int) -> float:
    """Physical footprint (includes GPU wired memory) of a process tree, MB."""
    total = 0.0
    pids = [pid] + [int(p) for p in subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout.split()]
    for p in pids:
        r = subprocess.run(["footprint", "-p", str(p), "--format", "bytes"], capture_output=True, text=True)
        for line in r.stdout.splitlines():
            if line.strip().startswith("Footprint:"):
                num = line.split(":")[1].split()[0]
                total += float(num) / 1e6
                break
        else:
            rss = subprocess.run(["ps", "-o", "rss=", "-p", str(p)], capture_output=True, text=True).stdout.strip()
            total += (float(rss) / 1024) if rss else 0
    return total


async def memory(out: Path) -> None:
    cfg = Config()
    frame = frame_of(CASES.parent / "fixture-light.png")
    planner = get_provider(cfg.provider, cfg)
    await planner.warm()
    from freefall.audio.stt import make_stt
    from freefall.decide import get_decider

    decider = get_decider(cfg.decider, cfg)
    await decider.text.provider.warm()
    stt = make_stt(cfg.stt, cfg)
    await stt.warm()
    # one real call each, so caches and the GPU buffers are allocated
    await run_stream(planner, planner_messages("Click the Search button.", frame, planner.coordinate_space), frame)
    from freefall.decide.base import Question

    await decider.decide([Question("r", "predicate", "Is this risky?")], text="click", images=[], state={})
    with wave.open(str(ROOT / "tests" / "fixtures" / "voice" / "en_open_type.wav")) as w:
        await stt.transcribe(w.readframes(w.getnframes()), w.getframerate())
    per = {}
    for key in ("holo4", "qwen", stt.using):
        srv = local_models.server(key)
        per[key] = round(footprint_mb(srv.proc.pid), 0)
    page = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    mem = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout.strip()
    result = {"footprint_mb": per, "total_mb": sum(per.values()), "machine_bytes": int(mem), "vm_stat": page.splitlines()[:12]}
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    local_models.shutdown_all()


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("quality")
    q.add_argument("--provider", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--pause", type=float, default=0.0)
    t = sub.add_parser("timing")
    t.add_argument("--out", required=True)
    t.add_argument("--cloud", action="store_true")
    t.add_argument("--stt", default="", help="speech spec to time, e.g. local-whisper (default: the configured one)")
    m = sub.add_parser("memory")
    m.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "quality":
        asyncio.run(quality(a.provider, Path(a.out), a.pause))
    elif a.cmd == "timing":
        asyncio.run(timing(Path(a.out), a.cloud, a.stt))
    else:
        asyncio.run(memory(Path(a.out)))


if __name__ == "__main__":
    main()
