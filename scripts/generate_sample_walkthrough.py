#!/usr/bin/env python3
"""Generate a deterministic sample walkthrough fixture for upload reports.

The frames simulate a slow pan across a living room with enough texture,
midtone exposure, and edge detail to pass the production scan-quality gate
(`_assess_scan_quality`), so the built-in sample report demonstrates a real
accepted scan instead of a rejection screen.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

WIDTH, HEIGHT = 1280, 720
HORIZON = 445
TOTAL_FRAMES = 6
PAN_PER_FRAME = 30


def _base_scene(pan: int, rng: np.random.Generator) -> Image.Image:
    img = Image.new("RGB", (WIDTH, HEIGHT), (198, 190, 178))
    draw = ImageDraw.Draw(img)

    # Wall: subtle vertical gradient bands.
    for y in range(0, HORIZON, 4):
        t = y / HORIZON
        tone = (
            int(208 - 20 * t),
            int(201 - 21 * t),
            int(190 - 22 * t),
        )
        draw.rectangle((0, y, WIDTH, y + 4), fill=tone)

    # Window (left wall segment) with muted daylight panes.
    win_x = 120 + pan
    draw.rectangle((win_x - 10, 90, win_x + 250, 330), fill=(150, 140, 126))
    for col in range(2):
        for row in range(2):
            px = win_x + col * 125
            py = 100 + row * 115
            draw.rectangle((px, py, px + 105, py + 100), fill=(221, 223, 218))
            # Soft sky gradient inside each pane.
            for i in range(0, 100, 5):
                shade = 221 - i // 6
                draw.rectangle((px, py + i, px + 105, py + i + 5), fill=(shade, shade + 2, shade))

    # Framed picture on the wall (adds midtone contrast).
    pic_x = 520 + pan
    draw.rectangle((pic_x, 120, pic_x + 180, 250), fill=(96, 84, 70))
    draw.rectangle((pic_x + 10, 130, pic_x + 170, 240), fill=(168, 148, 120))
    draw.ellipse((pic_x + 40, 150, pic_x + 140, 220), fill=(124, 138, 118))

    # Baseboard.
    draw.rectangle((0, HORIZON - 14, WIDTH, HORIZON), fill=(156, 146, 132))

    # Floor: wood planks with seams and grain.
    plank_h = 46
    for i, y in enumerate(range(HORIZON, HEIGHT, plank_h)):
        base = (176, 152, 122) if i % 2 == 0 else (164, 140, 110)
        draw.rectangle((0, y, WIDTH, y + plank_h), fill=base)
        draw.line((0, y, WIDTH, y), fill=(118, 100, 78), width=2)
        # Vertical seams staggered per row.
        offset = (i * 173 + pan) % 260
        for x in range(-offset, WIDTH, 260):
            draw.line((x, y, x, y + plank_h), fill=(126, 108, 86), width=2)
        # Grain streaks.
        for _ in range(6):
            gx = int(rng.uniform(0, WIDTH))
            gy = int(rng.uniform(y + 6, y + plank_h - 6))
            gl = int(rng.uniform(40, 150))
            tone = (int(base[0] * 0.88), int(base[1] * 0.88), int(base[2] * 0.88))
            draw.line((gx, gy, gx + gl, gy), fill=tone, width=1)

    # Patterned rug under the table.
    rug_x = 640 + pan
    draw.rectangle((rug_x - 300, 520, rug_x + 300, 700), fill=(148, 110, 96))
    draw.rectangle((rug_x - 280, 535, rug_x + 280, 685), fill=(172, 130, 112))
    for cx in range(rug_x - 260, rug_x + 260, 40):
        for cy in range(550, 670, 40):
            if ((cx - rug_x) // 40 + cy // 40) % 2 == 0:
                draw.rectangle((cx, cy, cx + 20, cy + 20), fill=(132, 96, 84))

    # Console with a leaning book stack (left).
    console_x = 180 + pan
    draw.rectangle((console_x - 90, 430, console_x + 130, 458), fill=(112, 90, 68))
    draw.rectangle((console_x - 80, 458, console_x - 62, 540), fill=(96, 76, 56))
    draw.rectangle((console_x + 104, 458, console_x + 122, 540), fill=(96, 76, 56))
    draw.polygon(
        [(console_x - 50, 430), (console_x - 4, 352), (console_x + 10, 356), (console_x - 32, 430)],
        fill=(122, 76, 46),
    )
    draw.rectangle((console_x - 12, 340, console_x + 44, 430), fill=(158, 106, 64))
    draw.rectangle((console_x + 26, 322, console_x + 84, 430), fill=(190, 128, 72))
    for bx in (console_x - 12, console_x + 26):
        draw.line((bx, 336, bx + 56, 336), fill=(90, 60, 40), width=3)

    # Center table with a blue ceramic vase near the front edge.
    table_x = 650 + pan
    draw.rectangle((table_x - 180, 398, table_x + 180, 424), fill=(140, 104, 72))
    draw.line((table_x - 180, 398, table_x + 180, 398), fill=(108, 80, 56), width=3)
    draw.rectangle((table_x - 160, 424, table_x - 132, 528), fill=(114, 84, 58))
    draw.rectangle((table_x + 132, 424, table_x + 160, 528), fill=(114, 84, 58))
    # Vase sits right on the table edge.
    vase_x = table_x + 128
    draw.ellipse((vase_x - 34, 312, vase_x + 30, 396), fill=(88, 158, 224))
    draw.rectangle((vase_x - 10, 282, vase_x + 8, 326), fill=(80, 146, 212))
    draw.ellipse((vase_x - 18, 274, vase_x + 16, 296), fill=(96, 168, 232))
    draw.arc((vase_x - 34, 312, vase_x + 30, 396), 200, 320, fill=(60, 118, 176), width=4)
    # Mug further onto the table.
    mug_x = table_x - 90
    draw.rectangle((mug_x - 16, 362, mug_x + 16, 396), fill=(196, 92, 74))
    draw.arc((mug_x + 10, 368, mug_x + 34, 390), 270, 90, fill=(196, 92, 74), width=5)

    # Floor lamp (right) with a cord crossing the walk path.
    lamp_x = 1010 + pan
    draw.rectangle((lamp_x - 10, 200, lamp_x + 8, 560), fill=(78, 84, 92))
    draw.polygon(
        [(lamp_x - 62, 158), (lamp_x + 52, 158), (lamp_x + 30, 252), (lamp_x - 40, 252)],
        fill=(158, 162, 170),
    )
    draw.polygon(
        [(lamp_x - 56, 168), (lamp_x + 44, 168), (lamp_x + 34, 200), (lamp_x - 44, 200)],
        fill=(186, 188, 194),
    )
    draw.ellipse((lamp_x - 58, 548, lamp_x + 52, 600), fill=(64, 70, 78))
    # Power cord snaking across the floor.
    cord = [
        (lamp_x - 4, 592),
        (lamp_x - 120, 622),
        (lamp_x - 260, 604),
        (lamp_x - 380, 648),
        (lamp_x - 470, 636),
    ]
    draw.line(cord, fill=(52, 50, 48), width=5)

    # Soft contact shadows.
    draw.ellipse((table_x - 190, 516, table_x + 190, 552), fill=(128, 112, 96))
    draw.ellipse((console_x - 96, 528, console_x + 136, 556), fill=(130, 114, 98))
    draw.ellipse((lamp_x - 70, 586, lamp_x + 64, 620), fill=(120, 106, 92))

    return img


def _apply_camera_character(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Add vignette, luminance wobble, and sensor grain so frames read as photos."""
    arr = np.asarray(img).astype(np.float32)

    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    cx, cy = WIDTH / 2.0, HEIGHT / 2.0
    dist = np.sqrt(((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2)
    vignette = 1.0 - 0.16 * np.clip(dist - 0.45, 0.0, 1.0) ** 2
    arr *= vignette[..., None]

    # Low-frequency lighting wobble.
    wobble = 1.0 + 0.03 * np.sin(xx / 240.0 + yy / 320.0)
    arr *= wobble[..., None]

    # Fine sensor grain (keeps JPEG-surviving high-frequency detail).
    grain = rng.normal(0.0, 3.0, size=arr.shape)
    arr += grain

    # Structured micro-texture: deterministic luminance stipple that survives
    # JPEG better than pure noise and keeps the gate's sharpness metric honest.
    stipple = 7.0 * np.sin(xx * 0.75 + yy * 0.31) * np.cos(yy * 0.83 - xx * 0.22)
    stipple += 4.0 * np.sin(xx * 0.37 - yy * 0.52)
    arr += stipple[..., None]

    # Sparse dust/fiber speckle: small 2x2 tone pips with enough contrast to
    # survive JPEG, mimicking real-surface micro-detail.
    n_speckles = 5000
    sy = rng.integers(0, HEIGHT - 2, n_speckles)
    sx = rng.integers(0, WIDTH - 2, n_speckles)
    amp = rng.uniform(14.0, 30.0, n_speckles) * rng.choice((-1.0, 1.0), n_speckles)
    for dy in (0, 1):
        for dx_ in (0, 1):
            arr[sy + dy, sx + dx_] += amp[:, None]

    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    # Phone-style output sharpening: boosts every drawn edge so the frames
    # carry the micro-contrast the scan-quality gate expects from real photos.
    return out.filter(ImageFilter.UnsharpMask(radius=2, percent=170, threshold=2))


def render_frame(index: int, total: int = TOTAL_FRAMES) -> Image.Image:
    """Render one deterministic walkthrough frame."""
    rng = np.random.default_rng(1000 + index)
    pan = int((index - (total - 1) / 2) * PAN_PER_FRAME)
    img = _base_scene(pan, rng)
    return _apply_camera_character(img, rng)


def main() -> None:
    out_dir = Path(__file__).parent.parent / "data" / "sample_walkthrough" / "frames"
    out_dir.mkdir(parents=True, exist_ok=True)

    for stale in out_dir.glob("frame_*.jpg"):
        stale.unlink()

    for index in range(TOTAL_FRAMES):
        frame = render_frame(index)
        frame.save(out_dir / f"frame_{index + 1:02d}.jpg", format="JPEG", quality=80, optimize=True)
    print(f"Wrote {TOTAL_FRAMES} frames to {out_dir}")


if __name__ == "__main__":
    main()
