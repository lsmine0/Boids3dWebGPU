"""Tiny 5x7 bitmap font + helpers for the FPS/TPS overlay."""

import numpy as np

# 5x7 glyphs, rows top->bottom, bit 4 = leftmost pixel
GLYPHS = {
    "0": (14, 17, 19, 21, 25, 17, 14),
    "1": (4, 12, 4, 4, 4, 4, 14),
    "2": (14, 17, 1, 2, 4, 8, 31),
    "3": (31, 2, 4, 2, 1, 17, 14),
    "4": (2, 6, 10, 18, 31, 2, 2),
    "5": (31, 16, 30, 1, 1, 17, 14),
    "6": (6, 8, 16, 30, 17, 17, 14),
    "7": (31, 1, 2, 4, 8, 8, 8),
    "8": (14, 17, 17, 14, 17, 17, 14),
    "9": (14, 17, 17, 15, 1, 2, 12),
    "A": (14, 17, 17, 31, 17, 17, 17),
    "B": (30, 17, 17, 30, 17, 17, 30),
    "C": (14, 17, 16, 16, 16, 17, 14),
    "D": (30, 17, 17, 17, 17, 17, 30),
    "E": (31, 16, 16, 30, 16, 16, 31),
    "F": (31, 16, 16, 30, 16, 16, 16),
    "G": (14, 17, 16, 23, 17, 17, 15),
    "H": (17, 17, 17, 31, 17, 17, 17),
    "I": (14, 4, 4, 4, 4, 4, 14),
    "L": (16, 16, 16, 16, 16, 16, 31),
    "M": (17, 27, 21, 21, 17, 17, 17),
    "N": (17, 25, 21, 19, 17, 17, 17),
    "O": (14, 17, 17, 17, 17, 17, 14),
    "P": (30, 17, 17, 30, 16, 16, 16),
    "R": (30, 17, 17, 30, 20, 18, 17),
    "S": (15, 16, 16, 14, 1, 1, 30),
    "T": (31, 4, 4, 4, 4, 4, 4),
    "U": (17, 17, 17, 17, 17, 17, 14),
    "W": (17, 17, 17, 21, 21, 21, 10),
    "Z": (31, 1, 2, 4, 8, 16, 31),
    "/": (1, 1, 2, 4, 8, 16, 16),
    ":": (0, 12, 12, 0, 12, 12, 0),
    ".": (0, 0, 0, 0, 0, 12, 12),
    "-": (0, 0, 0, 31, 0, 0, 0),
    " ": (0, 0, 0, 0, 0, 0, 0),
}

GLYPH_W, GLYPH_H = 5, 7
CELL_W, CELL_H = 6, 8
COLS = 16
CHARSET = "".join(GLYPHS.keys())
ROWS = (len(CHARSET) + COLS - 1) // COLS
ATLAS_W, ATLAS_H = COLS * CELL_W, ROWS * CELL_H
CHAR_INDEX = {c: i for i, c in enumerate(CHARSET)}


def build_atlas():
    """Returns (texture_bytes, atlas_w, atlas_h) as rgba8unorm, alpha=ink."""
    data = np.zeros((ATLAS_H, ATLAS_W, 4), dtype=np.uint8)
    data[..., :3] = 255
    for ch, rows in GLYPHS.items():
        ci = CHAR_INDEX[ch]
        cx = (ci % COLS) * CELL_W
        cy = (ci // COLS) * CELL_H
        for ry, bits in enumerate(rows):
            for rx in range(GLYPH_W):
                if bits & (1 << (GLYPH_W - 1 - rx)):
                    data[cy + ry, cx + rx, 3] = 255
    return data.tobytes(), ATLAS_W, ATLAS_H


def build_text_quads(text, x, y, scale=2.0):
    """Builds (float32 array, vertex count) for one line of text.

    Each vertex: px.x, px.y, u, v. Six vertices per glyph, y grows downward.
    """
    verts = []
    cx = float(x)
    for ch in text:
        if ch not in CHAR_INDEX:
            ch = " "
        ci = CHAR_INDEX[ch]
        u0 = (ci % COLS) * CELL_W / ATLAS_W
        v0 = (ci // COLS) * CELL_H / ATLAS_H
        u1 = u0 + GLYPH_W / ATLAS_W
        v1 = v0 + GLYPH_H / ATLAS_H
        w, h = GLYPH_W * scale, GLYPH_H * scale
        x0, y0 = cx, float(y)
        x1, y1 = cx + w, y0 + h
        verts.extend((
            x0, y0, u0, v0,
            x1, y0, u1, v0,
            x1, y1, u1, v1,
            x0, y0, u0, v0,
            x1, y1, u1, v1,
            x0, y1, u0, v1,
        ))
        cx += w + scale
    arr = np.asarray(verts, dtype=np.float32)
    return arr, len(arr) // 4
