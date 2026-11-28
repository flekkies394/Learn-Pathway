"""Small outline icons for the sidebar, drawn with Pillow at start-up.

Style follows the UI UX Pro Max icon guidance (Phosphor-style outline icons, one stroke
weight, decorative beside visible text). They are drawn at 4x and scaled down, so they
stay sharp at any Windows display scaling, and returned as PNG bytes for tk.PhotoImage.
"""
from __future__ import annotations

import base64
import io

from PIL import Image, ImageDraw

S = 400          # drawing canvas (4x a 100-unit grid)
W_ = 26          # stroke width on the 400 canvas (about 1.3 px at 20 px)


def _pt(x, y):
    return (x * 4, y * 4)


def _line(d, pts, c):
    d.line([_pt(*p) for p in pts], fill=c, width=W_, joint="curve")
    for p in (pts[0], pts[-1]):
        x, y = _pt(*p)
        r = W_ / 2
        d.ellipse([x - r, y - r, x + r, y + r], fill=c)


def _rect(d, x0, y0, x1, y1, c, r=8):
    d.rounded_rectangle([_pt(x0, y0), _pt(x1, y1)], radius=r * 4, outline=c, width=W_)


def _circle(d, cx, cy, r, c, fill=False):
    box = [_pt(cx - r, cy - r), _pt(cx + r, cy + r)]
    if fill:
        d.ellipse(box, fill=c)
    else:
        d.ellipse(box, outline=c, width=W_)


def _arc(d, cx, cy, r, a0, a1, c):
    d.arc([_pt(cx - r, cy - r), _pt(cx + r, cy + r)], a0, a1, fill=c, width=W_)


def _bezier(p0, p1, p2, p3, n=40):
    out = []
    for i in range(n + 1):
        t = i / n
        x = ((1 - t) ** 3) * p0[0] + 3 * ((1 - t) ** 2) * t * p1[0] + 3 * (1 - t) * t * t * p2[0] + t ** 3 * p3[0]
        y = ((1 - t) ** 3) * p0[1] + 3 * ((1 - t) ** 2) * t * p1[1] + 3 * (1 - t) * t * t * p2[1] + t ** 3 * p3[1]
        out.append((x, y))
    return out


# ---------------------------------------------------------------- icon shapes
def _import(d, c):       # tray with arrow down
    _line(d, [(50, 14), (50, 60)], c)
    _line(d, [(32, 44), (50, 62), (68, 44)], c)
    _line(d, [(16, 62), (16, 84), (84, 84), (84, 62)], c)


def _overview(d, c):     # four tiles
    for x0, y0 in ((14, 14), (54, 14), (14, 54), (54, 54)):
        _rect(d, x0, y0, x0 + 32, y0 + 32, c, r=6)


def _support(d, c):      # two people
    _circle(d, 38, 34, 14, c)
    _arc(d, 38, 90, 28, 200, 340, c)
    _circle(d, 70, 38, 11, c)
    _arc(d, 72, 88, 22, 215, 330, c)


def _profile(d, c):      # one person in a card
    _rect(d, 14, 14, 86, 86, c, r=10)
    _circle(d, 50, 42, 13, c)
    _arc(d, 50, 92, 26, 205, 335, c)


def _pathways(d, c):     # route between two stops
    _circle(d, 24, 24, 9, c)
    _circle(d, 76, 76, 9, c)
    _line(d, _bezier((30, 31), (60, 40), (40, 62), (69, 69)), c)


def _states(d, c):       # pulse
    _line(d, [(10, 52), (30, 52), (40, 26), (56, 78), (66, 52), (90, 52)], c)


def _detection(d, c):    # target
    _circle(d, 50, 50, 34, c)
    _circle(d, 50, 50, 18, c)
    _circle(d, 50, 50, 5, c, fill=True)


def _fairness(d, c):     # balance scale
    _line(d, [(50, 16), (50, 84)], c)
    _line(d, [(32, 84), (68, 84)], c)
    _line(d, [(18, 28), (82, 28)], c)
    _line(d, [(18, 28), (8, 54), (28, 54), (18, 28)], c)
    _line(d, [(82, 28), (72, 54), (92, 54), (82, 28)], c)


def _evaluation(d, c):   # clipboard with tick
    _rect(d, 20, 18, 80, 88, c, r=8)
    _rect(d, 36, 10, 64, 24, c, r=4)
    _line(d, [(34, 56), (46, 68), (68, 44)], c)


def _data(d, c):         # database
    d.ellipse([_pt(18, 12), _pt(82, 32)], outline=c, width=W_)
    _line(d, [(18, 22), (18, 78)], c)
    _line(d, [(82, 22), (82, 78)], c)
    d.arc([_pt(18, 68), _pt(82, 88)], 0, 180, fill=c, width=W_)
    d.arc([_pt(18, 40), _pt(82, 60)], 0, 180, fill=c, width=W_)


def _ethics(d, c):       # shield
    pts = [(50, 10), (84, 22), (84, 48)] + _bezier((84, 48), (84, 70), (64, 84), (50, 90))[1:] \
        + _bezier((50, 90), (36, 84), (16, 70), (16, 48))[1:] + [(16, 22), (50, 10)]
    _line(d, pts, c)


SHAPES = {"import": _import, "overview": _overview, "support": _support, "profile": _profile,
          "pathways": _pathways, "states": _states, "detection": _detection,
          "fairness": _fairness, "evaluation": _evaluation, "data": _data, "about": _ethics}


def png(name: str, size: int, color: str) -> bytes:
    """PNG bytes of one icon at `size` pixels in `color` (transparent background)."""
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    SHAPES.get(name, _overview)(d, color)
    img = img.resize((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def photo(master, name: str, size: int, color: str):
    """tk.PhotoImage for one icon; keep a reference to it while it is shown."""
    import tkinter as tk
    return tk.PhotoImage(master=master, data=base64.b64encode(png(name, size, color)).decode("ascii"))


__all__ = ["png", "photo", "SHAPES"]
