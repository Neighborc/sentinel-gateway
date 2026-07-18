"""Render demo.py's live output into an animated terminal GIF.

Runs the demo as a subprocess, records its stdout byte-stream with real
arrival timestamps, then replays it through a tiny ANSI-aware terminal
emulator rendered frame-by-frame with Pillow. Deterministic, no screen
recorder involved.

Usage (Pillow is only needed for this script, not the gateway):

    uv run --with pillow python scripts/record_demo_gif.py

Writes assets/demo.gif (and assets/demo_final.png, the last frame).
"""

from __future__ import annotations

import codecs
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "assets"

COLS = 96
ROWS = 30
FONT_SIZE = 16
CELL_H = 22
PAD = 16
TITLEBAR_H = 40
TITLE = "sentinel-gateway — uv run python demo.py"

# GitHub-dark-ish terminal theme.
BG = (13, 17, 23)
TITLEBAR_BG = (22, 27, 34)
FG = (201, 209, 217)
THEME = {
    "dim": (139, 148, 158),
    "green": (63, 185, 80),
    "yellow": (210, 153, 34),
    "cyan": (86, 182, 194),
}

MIN_FRAME_MS = 40
MAX_GAP_MS = 1100  # compress long waits (server boot, embedder load)
SECTION_HOLD_MS = 2000  # linger on a finished section before the next banner
END_HOLD_MS = 4000

_ANSI_RE = re.compile(r"\x1b\[([0-9;]*)m")


@dataclass(frozen=True)
class Style:
    bold: bool = False
    dim: bool = False
    color: str | None = None  # key into THEME


@dataclass
class Terminal:
    """Just enough terminal: newline, soft wrap, SGR bold/dim/color/reset."""

    lines: list[list[tuple[str, Style]]] = field(default_factory=lambda: [[]])
    style: Style = Style()

    def feed(self, text: str) -> None:
        pos = 0
        for match in _ANSI_RE.finditer(text):
            self._write(text[pos:match.start()])
            self._apply_sgr(match.group(1))
            pos = match.end()
        self._write(text[pos:])

    def _apply_sgr(self, params: str) -> None:
        for code in (params or "0").split(";"):
            if code in ("", "0"):
                self.style = Style()
            elif code == "1":
                self.style = replace(self.style, bold=True)
            elif code == "2":
                self.style = replace(self.style, dim=True)
            elif code == "32":
                self.style = replace(self.style, color="green")
            elif code == "33":
                self.style = replace(self.style, color="yellow")
            elif code == "36":
                self.style = replace(self.style, color="cyan")

    def _write(self, text: str) -> None:
        for ch in text:
            if ch == "\n":
                self.lines.append([])
            elif ch == "\r":
                continue
            else:
                if len(self.lines[-1]) >= COLS:
                    self.lines.append([])  # soft wrap
                self.lines[-1].append((ch, self.style))

    def snapshot(self) -> list[list[tuple[str, Style]]]:
        return [line.copy() for line in self.lines[-ROWS:]]


def record() -> list[tuple[float, bytes]]:
    """Run demo.py, returning (arrival_seconds, raw_bytes) events."""
    env = os.environ | {"PYTHONUNBUFFERED": "1"}
    proc = subprocess.Popen(
        [sys.executable, "demo.py"],
        cwd=REPO,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    assert proc.stdout is not None
    events: list[tuple[float, bytes]] = []
    start = time.perf_counter()
    while True:
        chunk = proc.stdout.raw.read(4096)  # type: ignore[union-attr]
        if not chunk:
            break
        events.append((time.perf_counter() - start, chunk))
    if proc.wait(timeout=30) != 0:
        raise SystemExit("demo.py exited non-zero — fix the demo before recording")
    return events


def build_frames(
    events: list[tuple[float, bytes]],
) -> list[tuple[list[list[tuple[str, Style]]], int]]:
    """Replay events through the emulator → (snapshot, duration_ms) frames."""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    term = Terminal()
    stamped: list[tuple[float, str, list[list[tuple[str, Style]]]]] = []
    for t, chunk in events:
        text = decoder.decode(chunk)
        term.feed(text)
        stamped.append((t, text, term.snapshot()))

    frames: list[tuple[list[list[tuple[str, Style]]], int]] = []
    for i, (t, _text, snap) in enumerate(stamped):
        if i + 1 < len(stamped):
            gap_ms = (stamped[i + 1][0] - t) * 1000
            duration = int(min(max(gap_ms, MIN_FRAME_MS), MAX_GAP_MS))
            # Hold on a completed section so it can be read before the next
            # banner scrolls in.
            if "── " in stamped[i + 1][1]:
                duration = max(duration, SECTION_HOLD_MS)
        else:
            duration = END_HOLD_MS
        frames.append((snap, duration))
    return frames


def render(frames: list[tuple[list[list[tuple[str, Style]]], int]]) -> None:
    font = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", FONT_SIZE)
    font_bold = ImageFont.truetype("C:/Windows/Fonts/consolab.ttf", FONT_SIZE)
    cell_w = font.getlength("M")

    width = int(PAD * 2 + cell_w * COLS)
    height = TITLEBAR_H + PAD * 2 + CELL_H * ROWS

    images: list[Image.Image] = []
    durations: list[int] = []
    for snap, duration in frames:
        img = Image.new("RGB", (width, height), BG)
        draw = ImageDraw.Draw(img)

        # Window chrome: title bar + traffic lights.
        draw.rectangle((0, 0, width, TITLEBAR_H), fill=TITLEBAR_BG)
        for i, dot in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
            x = 18 + i * 22
            draw.ellipse((x, 14, x + 12, 26), fill=dot)
        draw.text(
            (width / 2, TITLEBAR_H / 2), TITLE,
            font=font, fill=THEME["dim"], anchor="mm",
        )

        y = TITLEBAR_H + PAD
        for line in snap:
            x = float(PAD)
            for ch, style in line:
                color = THEME.get(style.color or "", FG)
                if style.dim and style.color is None:
                    color = THEME["dim"]
                f = font_bold if style.bold else font
                draw.text((x, y), ch, font=f, fill=color)
                x += cell_w
            y += CELL_H

        images.append(img.quantize(colors=64, dither=Image.Dither.NONE))
        durations.append(duration)

    OUT_DIR.mkdir(exist_ok=True)
    gif = OUT_DIR / "demo.gif"
    images[0].save(
        gif,
        save_all=True,
        append_images=images[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    frames_dir_final = OUT_DIR / "demo_final.png"
    images[-1].convert("RGB").save(frames_dir_final)
    total_s = sum(durations) / 1000
    print(f"wrote {gif} — {len(images)} frames, {total_s:.1f}s, "
          f"{gif.stat().st_size / 1_048_576:.2f} MB")


def main() -> None:
    print("recording demo.py output …")
    events = record()
    frames = build_frames(events)
    print(f"captured {len(events)} chunks → {len(frames)} frames; rendering …")
    render(frames)


if __name__ == "__main__":
    main()
