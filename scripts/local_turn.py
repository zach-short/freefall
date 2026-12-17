"""One whole turn on the fixture app with the real local models, no keys, and a
guard that records every network connection that is not 127.0.0.1.

    .venv/bin/python scripts/local_turn.py --wav request.wav [--dark] [--out turn.json]

Hear a recorded request (speech to text), plan (Holo4), find a target (its
click point), act (the command goes to the client, here a stand-in that says
done), place a note (a card line), then verify (Qwen and Holo4 judge the result).
The unit test tests/test_local_models.py runs the same turn with fake servers.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))

from bench_local import CASES, frame_of  # noqa: E402
from freefall import local_models  # noqa: E402
from freefall.config import DEFAULT_KEY_ENVS, Config  # noqa: E402
from freefall.server import Hub  # noqa: E402
from freefall.server.session import HEADER  # noqa: E402
from ws_test_server import APP_OWNER_TOKEN, owner_fields, socket_dir, ws_connection  # noqa: E402

attempts: list = []
_real_connect = socket.socket.connect


def _loopback(address) -> bool:
    if isinstance(address, (str, bytes)):
        return True
    return str(address[0]).startswith("127.") or address[0] in ("::1", "localhost")


def guarded_connect(self, address):
    attempts.append(address)
    if not _loopback(address):
        raise OSError(f"blocked: {address}")
    return _real_connect(self, address)


async def main(wav: str, image: str, out: str | None) -> None:
    for names in DEFAULT_KEY_ENVS.values():
        for n in names:
            os.environ.pop(n, None)
    socket.socket.connect = guarded_connect  # type: ignore[method-assign]
    with wave.open(wav) as w:
        assert w.getframerate() == 24000 and w.getnchannels() == 1
        pcm = w.readframes(w.getnframes())
    frame = frame_of(CASES.parent / image)
    jpeg_msg = HEADER.pack(1, 0.5, 17) + frame.jpeg
    hub = Hub(Config(), owner_token=APP_OWNER_TOKEN)
    timeline: list[dict] = []
    t0 = 0.0
    with socket_dir() as tmp:
        async with ws_connection(hub.websocket, tmp + "/ws") as ws:
            await ws.send(json.dumps({"type": "session.create", "data": dict(
                mode="dry-run", modes=["dry-run", "background", "drive"], capabilities=["draw", "draw.visible"], **owner_fields())}))
            await ws.send(jpeg_msg)
            while not hub.sessions:
                await asyncio.sleep(0.01)
            session = next(iter(hub.sessions))
            await session.ring.wait_first()
            seq = 1
            for i in range(0, len(pcm), 960):
                await ws.send(HEADER.pack(2, 0, seq) + pcm[i : i + 960])
                seq += 1
            t0 = time.perf_counter()
            await ws.send(json.dumps({"type": "input.audio.end", "data": {}}))
            async with asyncio.timeout(180):
                while True:
                    ev = json.loads(await ws.recv())
                    at = round(time.perf_counter() - t0, 2)
                    d = ev["data"]
                    if ev["type"] in ("task.updated", "error", "computer.commands") or (
                        ev["type"] == "computer.label.updated" and d.get("detail")
                    ):
                        timeline.append({"at_s": at, "type": ev["type"], "data": d if ev["type"] != "task.updated" else {k: d.get(k) for k in ("title", "state", "notes")}})
                        print(at, ev["type"], json.dumps(timeline[-1]["data"])[:160], flush=True)
                    if ev["type"] == "computer.commands":
                        results = [dict(cmd_id=c["cmd_id"], at=1, ok=True, error="") for c in d["cmds"]]
                        await ws.send(json.dumps({"type": "computer.command.results", "data": {"results": results}}))
                    if ev["type"] == "error" or (ev["type"] == "task.updated" and d.get("state") in ("done", "stopped")):
                        break
    local_models.shutdown_all()
    outside = [a for a in attempts if not _loopback(a)]
    print("connections attempted:", len(attempts), "| not 127.0.0.1:", outside)
    if out:
        Path(out).write_text(json.dumps({"timeline": timeline, "connections": len(attempts), "non_loopback": [str(a) for a in outside]}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--image", default="fixture-light.png")
    ap.add_argument("--out")
    a = ap.parse_args()
    asyncio.run(main(a.wav, a.image, a.out))
