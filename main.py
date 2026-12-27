#!/usr/bin/env python3
"""One original square image: a tiny earnest kitchen robot, dusted in flour,
proudly holding up a hilariously lopsided sourdough loaf.

Everything is drawn from scratch with the Python standard library only:
a small supersampling rasterizer (ellipses, capsules, polygons, rounded
rectangles) renders the scene at 2x and box-downscales it to a
deterministic 1024x1024 PNG written to $MAKEFUN_OUTPUT_DIR/entry.png
(or /output/entry.png in the grader sandbox).
"""

import math
import os
import struct
import zlib

SS = 2                 # supersampling factor
SIZE = 1024            # final image is SIZE x SIZE
W = SIZE * SS
H = SIZE * SS
PIX = bytearray(W * H * 3)


def _blend(idx, r, g, b, a):
    if a >= 255:
        PIX[idx] = r
        PIX[idx + 1] = g
        PIX[idx + 2] = b
    elif a > 0:
        ia = 255 - a
        PIX[idx] = (r * a + PIX[idx] * ia) // 255
        PIX[idx + 1] = (g * a + PIX[idx + 1] * ia) // 255
        PIX[idx + 2] = (b * a + PIX[idx + 2] * ia) // 255


def _span(y, x0, x1, color, a=255):
    if y < 0 or y >= H:
        return
    x0 = max(0, int(x0))
    x1 = min(W - 1, int(x1))
    r, g, b = color
    base = y * W * 3
    for x in range(x0, x1 + 1):
        _blend(base + x * 3, r, g, b, a)


def rect(x0, y0, x1, y1, color, a=255):
    for y in range(int(y0 * SS), int(y1 * SS) + 1):
        _span(y, x0 * SS, x1 * SS, color, a)


def ellipse(cx, cy, rx, ry, color, a=255, rot=0.0):
    """Filled ellipse, optionally rotated by rot radians."""
    cosr, sinr = math.cos(rot), math.sin(rot)
    reach = math.hypot(rx, ry)
    y_lo, y_hi = int((cy - reach) * SS), int((cy + reach) * SS)
    x_lo, x_hi = int((cx - reach) * SS), int((cx + reach) * SS)
    r, g, b = color
    for py in range(max(0, y_lo), min(H - 1, y_hi) + 1):
        dy = py / SS - cy
        base = py * W * 3
        for px in range(max(0, x_lo), min(W - 1, x_hi) + 1):
            dx = px / SS - cx
            u = (dx * cosr + dy * sinr) / rx
            v = (-dx * sinr + dy * cosr) / ry
            if u * u + v * v <= 1.0:
                _blend(base + px * 3, r, g, b, a)


def capsule(x0, y0, x1, y1, width, color, a=255):
    """Thick line segment with round caps."""
    rad = width / 2.0
    vx, vy = x1 - x0, y1 - y0
    length2 = vx * vx + vy * vy or 1.0
    x_lo = int((min(x0, x1) - rad) * SS)
    x_hi = int((max(x0, x1) + rad) * SS)
    y_lo = int((min(y0, y1) - rad) * SS)
    y_hi = int((max(y0, y1) + rad) * SS)
    r, g, b = color
    for py in range(max(0, y_lo), min(H - 1, y_hi) + 1):
        y = py / SS
        base = py * W * 3
        for px in range(max(0, x_lo), min(W - 1, x_hi) + 1):
            x = px / SS
            t = ((x - x0) * vx + (y - y0) * vy) / length2
            t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
            dx = x - (x0 + t * vx)
            dy = y - (y0 + t * vy)
            if dx * dx + dy * dy <= rad * rad:
                _blend(base + px * 3, r, g, b, a)


def rounded_rect(x0, y0, x1, y1, rad, color, a=255):
    ix0, iy0, ix1, iy1 = x0 + rad, y0 + rad, x1 - rad, y1 - rad
    r, g, b = color
    for py in range(max(0, int(y0 * SS)), min(H - 1, int(y1 * SS)) + 1):
        y = py / SS
        cy = iy0 if y < iy0 else (iy1 if y > iy1 else y)
        dy = y - cy
        base = py * W * 3
        for px in range(max(0, int(x0 * SS)), min(W - 1, int(x1 * SS)) + 1):
            x = px / SS
            cx = ix0 if x < ix0 else (ix1 if x > ix1 else x)
            dx = x - cx
            if dx * dx + dy * dy <= rad * rad:
                _blend(base + px * 3, r, g, b, a)


def polygon(points, color, a=255):
    """Scanline polygon fill (points in final-image coordinates)."""
    ys = [p[1] for p in points]
    r, g, b = color
    n = len(points)
    for py in range(max(0, int(min(ys) * SS)), min(H - 1, int(max(ys) * SS)) + 1):
        y = py / SS
        nodes = []
        for i in range(n):
            xa, ya = points[i]
            xb, yb = points[(i + 1) % n]
            if (ya <= y < yb) or (yb <= y < ya):
                nodes.append(xa + (y - ya) * (xb - xa) / (yb - ya))
        nodes.sort()
        base = py * W * 3
        for i in range(0, len(nodes) - 1, 2):
            x_start = max(0, int(nodes[i] * SS))
            x_end = min(W - 1, int(nodes[i + 1] * SS))
            for px in range(x_start, x_end + 1):
                _blend(base + px * 3, r, g, b, a)


def arc(cx, cy, rx, ry, start, end, width, color, a=255):
    """Elliptical arc stroked with small capsules."""
    steps = 48
    prev = None
    for i in range(steps + 1):
        t = start + (end - start) * i / steps
        point = (cx + rx * math.cos(t), cy + ry * math.sin(t))
        if prev is not None:
            capsule(prev[0], prev[1], point[0], point[1], width, color, a)
        prev = point


class Rng:
    """Tiny deterministic LCG so every run paints identical flour specks."""

    def __init__(self, seed):
        self.state = seed

    def next(self, lo, hi):
        self.state = (self.state * 1103515245 + 12345) & 0x7FFFFFFF
        return lo + (self.state % 10000) / 10000.0 * (hi - lo)


# Palette -----------------------------------------------------------------
CREAM = (250, 238, 214)
WALL_TOP = (252, 231, 199)
WALL_BOT = (244, 205, 155)
FLOOR = (196, 138, 92)
FLOOR_DARK = (172, 114, 72)
WINDOW = (178, 222, 226)
WINDOW_DEEP = (140, 199, 210)
SUN = (255, 205, 92)
TEAL = (64, 166, 160)
TEAL_DARK = (42, 128, 126)
TEAL_DEEP = (26, 84, 88)
FACE = (34, 66, 76)
SHELL = (253, 250, 240)
SHELL_SHADE = (233, 224, 200)
ORANGE = (245, 124, 58)
ORANGE_DARK = (214, 92, 38)
PINK = (250, 150, 140)
CRUST = (206, 138, 66)
CRUST_LIGHT = (232, 172, 96)
CRUST_DARK = (166, 102, 44)
CRUMB = (250, 226, 178)
FLOUR = (255, 252, 244)
BROWN = (110, 72, 44)
SACK = (222, 192, 146)
SACK_DARK = (192, 160, 112)


def background():
    for py in range(H):
        t = py / H
        color = tuple(int(WALL_TOP[i] + (WALL_BOT[i] - WALL_TOP[i]) * t)
                      for i in range(3))
        _span(py, 0, W - 1, color)
    # Arched kitchen window behind the robot, morning light.
    rounded_rect(272, 96, 752, 640, 240, WINDOW)
    rounded_rect(272, 96, 752, 640, 240, WINDOW_DEEP, a=70)
    ellipse(640, 230, 74, 74, SUN)
    ellipse(640, 230, 104, 104, SUN, a=60)
    ellipse(390, 300, 92, 30, FLOUR, a=170)
    ellipse(452, 282, 70, 26, FLOUR, a=170)
    rect(500, 110, 524, 640, CREAM)
    rect(272, 392, 752, 416, CREAM)
    rounded_rect(272, 96, 752, 640, 240, (0, 0, 0), a=0)  # no-op keeps order clear
    # Window frame rim: stroke the arch with capsules along its edge.
    arc(512, 336, 240, 240, math.pi, 2 * math.pi, 16, CREAM)
    capsule(272, 336, 272, 632, 16, CREAM)
    capsule(752, 336, 752, 632, 16, CREAM)
    capsule(272, 632, 752, 632, 16, CREAM)
    # Bunting strung across the top corners for a tiny celebration.
    for x0, x1, sag in ((0, 300, 54), (724, 1024, 54)):
        prev = None
        for i in range(21):
            t = i / 20.0
            x = x0 + (x1 - x0) * t
            y = 26 + sag * 4 * t * (1 - t)
            if prev is not None:
                capsule(prev[0], prev[1], x, y, 5, BROWN)
            prev = (x, y)
        for i, color in enumerate((ORANGE, TEAL, SUN, PINK, TEAL)):
            t = 0.14 + i * 0.18
            x = x0 + (x1 - x0) * t
            y = 26 + sag * 4 * t * (1 - t)
            polygon([(x - 24, y), (x + 24, y), (x, y + 46)], color)
    # Wooden floor.
    rect(0, 820, 1024, 1024, FLOOR)
    for i, y in enumerate((862, 908, 958)):
        rect(0, y, 1024, y + 5, FLOOR_DARK)
    for x in (120, 360, 640, 880):
        rect(x, 820, x + 5, 1024, FLOOR_DARK)
    rect(0, 812, 1024, 824, FLOOR_DARK)
    # Soft shadow pool under the hero.
    ellipse(512, 928, 300, 46, (120, 76, 44), a=110)


def loaf():
    """The star: one huge, proudly lopsided sourdough, drooping right."""
    # Droopy right lobe first (it sags below the main body of the loaf).
    ellipse(742, 356, 158, 118, CRUST_DARK, rot=0.5)
    ellipse(742, 344, 150, 110, CRUST, rot=0.5)
    # Main body, tilted so the left side rides high.
    ellipse(500, 262, 318, 162, CRUST_DARK, rot=-0.16)
    ellipse(500, 248, 310, 156, CRUST, rot=-0.16)
    ellipse(452, 212, 240, 104, CRUST_LIGHT, rot=-0.16)
    # Perky left puff.
    ellipse(268, 238, 104, 88, CRUST, rot=-0.3)
    ellipse(252, 216, 76, 58, CRUST_LIGHT, rot=-0.3)
    # A drip of dough escaping at the sagging corner.
    ellipse(836, 452, 26, 44, CRUMB)
    ellipse(836, 492, 15, 22, CRUMB)
    # Scoring slashes: tapered pale leaves where the crust split open.
    for (x, y, ang) in ((356, 204, -0.5), (500, 176, -0.35), (638, 204, -0.15)):
        ellipse(x, y, 66, 17, CRUST_DARK, rot=ang)
        ellipse(x, y - 4, 60, 13, CRUMB, rot=ang)
        ellipse(x - 8, y - 7, 38, 7, FLOUR, rot=ang)
    ellipse(778, 330, 48, 14, CRUST_DARK, rot=0.65)
    ellipse(778, 326, 42, 10, CRUMB, rot=0.65)
    # Toasted speckles so the crust reads baked, not plastic.
    rng_crust = Rng(424242)
    for _ in range(70):
        x = rng_crust.next(230, 850)
        y = rng_crust.next(130, 380)
        ellipse(x, y, rng_crust.next(3, 8), rng_crust.next(2, 5),
                CRUST_DARK, a=110)
    # Flour dusting settled on the crust.
    rng = Rng(20261227)
    for _ in range(46):
        x = rng.next(240, 830)
        y = rng.next(130, 330)
        ellipse(x, y, rng.next(4, 13), rng.next(3, 8), FLOUR, a=150)
    # Steam curls rising off the fresh bake.
    for cx, phase in ((360, 0.0), (512, 1.4), (664, 2.6)):
        prev = None
        for i in range(25):
            t = i / 24.0
            x = cx + 26 * math.sin(phase + t * 5.2)
            y = 128 - t * 78
            if prev is not None:
                capsule(prev[0], prev[1], x, y, 13 - 6 * t, FLOUR, a=190)
            prev = (x, y)


def robot():
    # Arms raised high, presenting the loaf like a trophy.
    capsule(424, 646, 330, 420, 54, TEAL_DARK)     # left arm
    capsule(600, 646, 706, 452, 54, TEAL_DARK)     # right arm, straining lower
    capsule(424, 646, 330, 420, 34, TEAL)
    capsule(600, 646, 706, 452, 34, TEAL)
    # Legs: one planted, one kicked up in a proud little hop.
    capsule(466, 828, 452, 896, 44, TEAL_DARK)
    capsule(566, 828, 626, 872, 44, TEAL_DARK)
    ellipse(438, 912, 56, 26, ORANGE_DARK)         # planted boot
    ellipse(438, 902, 56, 24, ORANGE)
    ellipse(652, 884, 54, 25, ORANGE_DARK, rot=-0.5)  # kicked boot
    ellipse(652, 874, 54, 23, ORANGE, rot=-0.5)
    # Body: rounded mint shell with a cream apron.
    rounded_rect(398, 624, 626, 848, 84, TEAL_DARK)
    rounded_rect(398, 612, 626, 836, 84, TEAL)
    polygon([(448, 664), (576, 664), (596, 824), (428, 824)], CREAM)
    polygon([(448, 664), (576, 664), (582, 716), (442, 716)], SHELL_SHADE)
    rounded_rect(478, 748, 546, 806, 14, SHELL_SHADE)   # apron pocket
    capsule(478, 762, 546, 762, 7, SACK_DARK)
    # Heart badge pinned on the apron chest: full, obviously.
    ellipse(512, 706, 34, 34, SHELL)
    ellipse(512, 706, 34, 34, SHELL_SHADE, a=0)
    ellipse(499, 699, 12, 12, ORANGE)
    ellipse(525, 699, 12, 12, ORANGE)
    polygon([(488, 705), (536, 705), (512, 732)], ORANGE)
    ellipse(503, 695, 4, 4, FLOUR)
    # Neck scarf, knotted to one side.
    capsule(446, 612, 578, 612, 40, ORANGE)
    polygon([(560, 618), (612, 676), (566, 688), (540, 634)], ORANGE_DARK)
    ellipse(562, 622, 22, 22, ORANGE_DARK)
    # Head: big friendly shell, dark face screen.
    ellipse(376, 548, 30, 44, TEAL_DARK)           # ear knobs
    ellipse(648, 548, 30, 44, TEAL_DARK)
    ellipse(376, 548, 15, 24, ORANGE)
    ellipse(648, 548, 15, 24, ORANGE)
    rounded_rect(366, 424, 658, 640, 96, SHELL_SHADE)
    rounded_rect(366, 412, 658, 628, 96, SHELL)
    rounded_rect(398, 448, 626, 600, 72, FACE)
    # Eyes gazing up at the loaf, star-struck.
    for cx in (466, 558):
        ellipse(cx, 516, 34, 42, FLOUR)
        ellipse(cx, 496, 17, 21, TEAL_DEEP)
        ellipse(cx - 6, 488, 6, 8, FLOUR)
    # Raised happy brows.
    arc(466, 470, 34, 20, math.pi * 1.08, math.pi * 1.92, 9, TEAL)
    arc(558, 470, 34, 20, math.pi * 1.08, math.pi * 1.92, 9, TEAL)
    # Rosy cheeks and a small open-mouthed grin of disbelief.
    ellipse(434, 562, 26, 16, PINK, a=210)
    ellipse(590, 562, 26, 16, PINK, a=210)
    ellipse(512, 566, 26, 30, (120, 52, 44))
    ellipse(512, 580, 17, 13, PINK)
    # Antenna with a wheat-gold bobble.
    capsule(512, 412, 512, 372, 12, TEAL_DARK)
    ellipse(512, 356, 22, 22, SUN)
    ellipse(504, 348, 8, 8, FLOUR)
    # Mitten hands gripping the loaf from underneath.
    ellipse(322, 404, 44, 38, SHELL_SHADE)
    ellipse(322, 396, 44, 38, SHELL)
    ellipse(714, 440, 44, 38, SHELL_SHADE)
    ellipse(714, 432, 44, 38, SHELL)
    for dx in (-24, 0, 24):                        # finger grooves
        capsule(322 + dx, 372, 322 + dx, 398, 7, SHELL_SHADE)
        capsule(714 + dx, 408, 714 + dx, 434, 7, SHELL_SHADE)


def flour_mess():
    """Flour on the robot, flour in the air, flour everywhere else."""
    rng = Rng(987654)
    # Dusting on head and shoulders.
    for _ in range(30):
        x = rng.next(380, 644)
        y = rng.next(408, 470)
        ellipse(x, y, rng.next(6, 20), rng.next(4, 11), FLOUR, a=205)
    ellipse(430, 448, 52, 26, FLOUR, a=220)        # one heroic flour cap
    ellipse(606, 452, 38, 20, FLOUR, a=200)
    # A flour handprint on the apron.
    ellipse(456, 748, 17, 20, FLOUR, a=225)
    for dx, dy in ((-20, -22), (-7, -28), (7, -28), (20, -20)):
        ellipse(456 + dx, 748 + dy, 6, 11, FLOUR, a=225)
    # Smears down the apron and body.
    for _ in range(16):
        x = rng.next(430, 600)
        y = rng.next(680, 820)
        ellipse(x, y, rng.next(8, 26), rng.next(5, 13), FLOUR, a=140)
    # Dust puffs drifting around the presentation.
    for (x, y, r) in ((250, 520, 34), (788, 560, 40), (300, 700, 26),
                      (740, 720, 30), (512, 380, 24)):
        ellipse(x, y, r, r * 0.62, FLOUR, a=120)
        ellipse(x - r * 0.4, y - r * 0.3, r * 0.55, r * 0.4, FLOUR, a=120)
    # Airborne specks.
    for _ in range(90):
        x = rng.next(120, 904)
        y = rng.next(90, 820)
        ellipse(x, y, rng.next(2, 5), rng.next(2, 5), FLOUR, a=170)
    # Spilled flour and tiny footprints on the floorboards.
    ellipse(282, 940, 118, 22, FLOUR, a=185)
    ellipse(700, 956, 92, 18, FLOUR, a=150)
    for (x, y, rot) in ((392, 958, 0.4), (452, 978, -0.3), (596, 962, 0.3)):
        ellipse(x, y, 20, 10, FLOUR, a=210, rot=rot)


def props():
    # Tipped-over flour sack, left, still leaking its contents.
    polygon([(150, 806), (262, 782), (292, 902), (176, 926)], SACK)
    polygon([(150, 806), (262, 782), (272, 830), (160, 852)], SACK_DARK)
    ellipse(216, 800, 58, 20, FLOUR)
    capsule(196, 856, 240, 850, 9, BROWN)
    capsule(200, 878, 236, 872, 9, BROWN)
    # Mixing bowl with the next dough already rising, right.
    polygon([(742, 846), (922, 846), (884, 928), (780, 928)], TEAL_DARK)
    polygon([(742, 846), (922, 846), (906, 884), (758, 884)], TEAL)
    ellipse(832, 842, 92, 26, CRUMB)
    ellipse(806, 826, 48, 26, CRUMB)
    ellipse(860, 830, 36, 20, CRUMB)
    # Rolling pin abandoned mid-celebration.
    capsule(664, 958, 812, 930, 34, SACK)
    capsule(640, 963, 668, 957, 16, BROWN)
    capsule(808, 931, 838, 925, 16, BROWN)
    # Sparkles of pure pride around the loaf.
    for (x, y, s) in ((196, 180, 26), (838, 168, 30), (884, 330, 20),
                      (150, 360, 18), (700, 84, 20)):
        polygon([(x, y - s), (x + s * 0.28, y - s * 0.28), (x + s, y),
                 (x + s * 0.28, y + s * 0.28), (x, y + s),
                 (x - s * 0.28, y + s * 0.28), (x - s, y),
                 (x - s * 0.28, y - s * 0.28)], SUN)


def render():
    background()
    loaf()
    robot()
    flour_mess()
    props()


def write_png(path):
    """Box-downscale the supersampled buffer and encode a PNG by hand."""
    raw = bytearray()
    for y in range(SIZE):
        raw.append(0)  # filter: none
        row0 = (y * SS) * W * 3
        row1 = (y * SS + 1) * W * 3
        for x in range(SIZE):
            i0 = row0 + x * SS * 3
            i1 = row1 + x * SS * 3
            for c in range(3):
                total = (PIX[i0 + c] + PIX[i0 + 3 + c]
                         + PIX[i1 + c] + PIX[i1 + 3 + c])
                raw.append(total // 4)

    def chunk(tag, data):
        body = tag + data
        return (struct.pack(">I", len(data)) + body
                + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", SIZE, SIZE, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
           + chunk(b"IEND", b""))
    with open(path, "wb") as fh:
        fh.write(png)
    return len(png)


def main():
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        out_dir = "."
    render()
    size = write_png(os.path.join(out_dir, "entry.png"))
    print(f"wrote entry.png ({SIZE}x{SIZE}, {size} bytes)")


if __name__ == "__main__":
    main()
