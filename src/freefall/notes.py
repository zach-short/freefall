"""Kessik notes: the user's on-screen notes, checked against a fresh capture.

A note is a `card X Y "text" @id keep` line, with `color=` (text and accent), `bg=`
(fill), `size=` (text points) and `layer=`. The same @id updates it and `erase @id`
removes it. The model reads X Y from the screenshot ("below the video"), so the note
is anchored to what it found there.

The client lets drawings into capture (`draw.visible`). After a note line runs,
the next screenshot is checked here: the fill colour must be on screen near the
anchor, the text colour inside that fill, and a larger `size=` must make the note
larger. The result goes back to the model as feedback, so a note is never
reported as done only because the line was sent.

Pixels are read with macOS `sips` (no new dependency): the JPEG goes to a private
temporary folder, is converted and both files are deleted at once.
"""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass, field

from .types import Frame

COLORS = {
    "red": 0xFF3B30, "orange": 0xFF9500, "yellow": 0xFFCC00, "green": 0x34C759, "mint": 0x00C7BE,
    "teal": 0x30B0C7, "cyan": 0x32ADE6, "blue": 0x007AFF, "indigo": 0x5856D6, "purple": 0xAF52DE,
    "pink": 0xFF2D55, "brown": 0xA2845E, "gray": 0x8E8E93, "white": 0xFFFFFF, "black": 0x000000,
}
TOLERANCE = 48  # per channel: JPEG and the card's glass edge shift colours a little
MIN_FILL_PX = 200
MIN_TEXT_PX = 6


def rgb(name: str | None) -> tuple[int, int, int] | None:
    if not name:
        return None
    if name in COLORS:
        v = COLORS[name]
    elif name.startswith("#") and len(name) in (7, 9):
        v = int(name[1:7], 16)
    else:
        return None
    return (v >> 16) & 0xFF, (v >> 8) & 0xFF, v & 0xFF


class Pixels:
    """RGB pixels of a frame, row-major, top row first."""

    def __init__(self, width: int, height: int, data: bytes):
        self.width, self.height, self.data = width, height, data

    def at(self, x: int, y: int) -> tuple[int, int, int]:
        i = (y * self.width + x) * 3
        return self.data[i], self.data[i + 1], self.data[i + 2]

    @classmethod
    def from_jpeg(cls, jpeg: bytes) -> "Pixels | None":
        sips = shutil.which("sips") or ("/usr/bin/sips" if os.path.exists("/usr/bin/sips") else None)
        if sips is None:
            return None
        d = tempfile.mkdtemp(prefix="freefall-note-")
        try:
            src, out = os.path.join(d, "f.jpg"), os.path.join(d, "f.bmp")
            with open(src, "wb") as f:
                f.write(jpeg)
            r = subprocess.run([sips, "-s", "format", "bmp", src, "--out", out], capture_output=True, timeout=10)
            if r.returncode != 0 or not os.path.exists(out):
                return None
            with open(out, "rb") as f:
                return cls.from_bmp(f.read())
        finally:
            shutil.rmtree(d, ignore_errors=True)

    @classmethod
    def from_bmp(cls, b: bytes) -> "Pixels | None":
        if b[:2] != b"BM":
            return None
        off = struct.unpack_from("<I", b, 10)[0]
        w, h = struct.unpack_from("<ii", b, 18)
        bpp = struct.unpack_from("<H", b, 28)[0]
        if bpp not in (24, 32):
            return None
        step = bpp // 8
        row = (w * step + 3) & ~3
        top_down = h < 0
        h = abs(h)
        out = bytearray(w * h * 3)
        for y in range(h):
            src = off + (y if top_down else h - 1 - y) * row
            for x in range(w):
                p = src + x * step
                i = (y * w + x) * 3
                out[i], out[i + 1], out[i + 2] = b[p + 2], b[p + 1], b[p]
        return cls(w, h, bytes(out))


def _near(p: tuple[int, int, int], c: tuple[int, int, int]) -> bool:
    return all(abs(a - b) <= TOLERANCE for a, b in zip(p, c))


def find_fill(px: Pixels, color: tuple[int, int, int], around: tuple[int, int], reach: int = 420,
              step: int = 2, min_px: int = MIN_FILL_PX) -> tuple[int, int, int, int, int] | None:
    """(x, y, w, h, count) of the pixels of `color` within `reach` of the anchor, or None."""
    ax, ay = around
    x0, x1 = max(0, ax - reach), min(px.width, ax + reach)
    y0, y1 = max(0, ay - reach), min(px.height, ay + reach)
    xs: list[int] = []
    ys: list[int] = []
    for y in range(y0, y1, step):
        for x in range(x0, x1, step):
            if _near(px.at(x, y), color):
                xs.append(x)
                ys.append(y)
    if len(xs) * step * step < min_px:
        return None
    xs.sort()
    ys.sort()
    # Trim stray pixels (JPEG noise, a matching control nearby): the middle 96 %.
    k = len(xs) // 50
    lo_x, hi_x, lo_y, hi_y = xs[k], xs[-1 - k], ys[k], ys[-1 - k]
    return lo_x, lo_y, hi_x - lo_x + 1, hi_y - lo_y + 1, len(xs) * step * step


def count_color(px: Pixels, color: tuple[int, int, int], box: tuple[int, int, int, int]) -> int:
    x, y, w, h = box
    n = 0
    for yy in range(max(0, y), min(px.height, y + h)):
        for xx in range(max(0, x), min(px.width, x + w)):
            if _near(px.at(xx, yy), color):
                n += 1
    return n


@dataclass
class Note:
    id: str
    x: int
    y: int
    text: str
    color: str | None = None
    bg: str | None = None
    size: int | None = None
    sent_t: float = 0.0
    layer: str = "front"
    checked: bool = False
    seen: tuple[int, int, int, int] | None = None  # last verified fill box, frame px
    grew: bool = False  # this version asked for a larger size


@dataclass
class NoteBook:
    """The notes on screen, by id, and what each must look like in the next capture."""

    notes: dict[str, Note] = field(default_factory=dict)
    last: str | None = None  # "it", "that note": the last note made or changed

    def sent(self, cmd, t: float) -> None:
        a = cmd.args
        if cmd.verb == "card" and a.get("id") and "x" in a:
            old = self.notes.get(a["id"])
            layer = a.get("layer") or (old.layer if old is not None else "front")
            n = Note(a["id"], a["x"], a["y"], a.get("text", ""), a.get("color"), a.get("bg"), a.get("size"), t, layer=layer)
            if old is not None:
                n.seen = old.seen
                n.grew = (n.size or 12) > (old.size or 12)
            self.notes[n.id] = n
            self.last = n.id
        elif cmd.verb == "erase" and a.get("id"):
            self.notes.pop(a["id"], None)
            if self.last == a["id"]:
                self.last = None
        elif cmd.verb == "clear":
            self.notes.clear()
            self.last = None

    def pending(self, frame: Frame) -> list[Note]:
        # The overlay draws within a frame or two of the line; give it 0.15 s.
        return [n for n in self.notes.values() if not n.checked and frame.t > n.sent_t + 0.15]

    def verify(self, frame: Frame, pixels: Pixels | None = None) -> list[str]:
        """Feedback lines for every note sent before this frame and not yet checked."""
        todo = self.pending(frame)
        if not todo:
            return []
        px = pixels or Pixels.from_jpeg(frame.jpeg)
        out = []
        for n in todo:
            n.checked = True
            out.append(self._check(n, px))
        return out

    def _check(self, n: Note, px: Pixels | None) -> str:
        if px is None:
            return f"note @{n.id}: could not read the new screenshot, so it is not verified."
        fill, ink = rgb(n.bg), rgb(n.color)
        if fill is None and ink is None:
            return (f"note @{n.id}: sent, not checked by pixels (a plain glass note). "
                    "Look for it in this screenshot yourself.")
        # The fill when there is one, else the coloured text itself.
        look, what = (fill, f"{n.bg} fill") if fill is not None else (ink, f"{n.color} text")
        found = find_fill(px, look, (n.x, n.y), min_px=MIN_FILL_PX if fill is not None else MIN_TEXT_PX * 4)
        if found is not None and fill is None and found[2] < 40:
            # Only the card's accent stripe and header icon: not a line of text.
            found = None
        if found is None:
            n.seen = None
            return f"note @{n.id}: NOT seen. No {what} near {n.x} {n.y} in the new screenshot."
        x, y, w, h, _ = found
        parts = [f"note @{n.id}: seen, {what} at {x} {y} {w} {h}"]
        problems = []
        if fill is not None and ink is not None:
            # The text body only: skip the accent stripe (left) and the header icon (top).
            if count_color(px, ink, (x + 12, y + 24, w - 12, h - 24)) >= MIN_TEXT_PX:
                parts.append(f"{n.color} text inside")
            else:
                problems.append(f"no {n.color} text inside the fill")
        if n.grew and n.seen is not None:
            ow, oh = n.seen[2], n.seen[3]
            if w * h > ow * oh * 1.1:
                parts.append(f"larger than before ({ow}x{oh} to {w}x{h})")
            else:
                problems.append(f"not larger than before ({ow}x{oh}, now {w}x{h})")
        elif n.grew:
            problems.append("no earlier checked size to compare with")
        n.seen = (x, y, w, h)
        line = ", ".join(parts) + "."
        if problems:
            line += " Problem: " + "; ".join(problems) + "."
        return line
