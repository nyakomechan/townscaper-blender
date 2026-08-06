"""Plan-view contact sheet of the 70 shapes a tileset author has to model.

Run it to regenerate ``docs/shapes.svg``::

    python docs/shapes_sheet.py docs/shapes.svg
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.occupancy import (  # noqa: E402
    CORNER_AIR,
    CORNER_BODY,
    CORNER_ROOF,
    CORNER_UNDER,
    SOLID_STATES,
    STATE_LETTERS,
    format_states,
    pack_key,
    rotate_states,
    rotation_classes,
)

L = STATE_LETTERS
FILL = {
    CORNER_AIR: "#f4f1ea",
    CORNER_ROOF: "#e0b878",
    CORNER_BODY: "#93765a",
    CORNER_UNDER: "#c3ccd4",
}

C = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
M = tuple(((C[d][0] + C[(d + 1) % 4][0]) / 2, (C[d][1] + C[(d + 1) % 4][1]) / 2) for d in range(4))
X = (0.5, 0.5)


def classes():
    """The 70 shapes, each with how many of the 256 orientations it covers."""
    return [
        (states, len({pack_key(rotate_states(states, r)) for r in range(4)}))
        for states in rotation_classes()
    ]


def segments(s):
    """(kind, d) per internal boundary: wall to eave, wall to ridge, or step."""
    out = []
    for d in range(4):
        a, b = s[d], s[(d + 1) % 4]
        sa, sb = a in SOLID_STATES, b in SOLID_STATES
        if sa != sb:
            solid = a if sa else b
            out.append(("ridge" if solid == CORNER_BODY else "eave", d))
        elif sa and a != b:
            out.append(("step", d))
    return out


COLS, S, PAD, TOP, GAP = 8, 96, 26, 34, 46


def draw(index, states, orbit, ox, oy, parts):
    def px(p):
        return (ox + p[0] * S, oy + (1.0 - p[1]) * S)

    for d in range(4):
        poly = [C[d], M[d], X, M[(d - 1) % 4]]
        pts = " ".join("%.1f,%.1f" % px(p) for p in poly)
        parts.append('<polygon points="%s" fill="%s" stroke="#cfc8bb" stroke-width="0.8"/>'
                     % (pts, FILL[states[d]]))

    parts.append('<rect x="%.1f" y="%.1f" width="%d" height="%d" fill="none" '
                 'stroke="#8a8378" stroke-width="1.4"/>' % (ox, oy, S, S))

    for kind, d in segments(states):
        a, b = px(M[d]), px(X)
        style = {
            "eave": 'stroke="#2f2a24" stroke-width="5" stroke-linecap="round"',
            "ridge": 'stroke="#2f2a24" stroke-width="5" stroke-linecap="round"',
            "step": 'stroke="#2f2a24" stroke-width="3.5" stroke-dasharray="4 3" stroke-linecap="round"',
        }[kind]
        parts.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" %s/>' % (a[0], a[1], b[0], b[1], style))
        if kind == "eave":
            mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            parts.append('<circle cx="%.1f" cy="%.1f" r="2.6" fill="#f6f4ef"/>' % (mx, my))

    for d in range(4):
        cx, cy = px(C[d])
        if states[d] == CORNER_ROOF:
            parts.append('<circle cx="%.1f" cy="%.1f" r="5.5" fill="none" stroke="#b4432f" stroke-width="2"/>' % (cx, cy))
        elif states[d] == CORNER_UNDER:
            parts.append('<circle cx="%.1f" cy="%.1f" r="5.5" fill="none" stroke="#4a6b86" '
                         'stroke-width="2" stroke-dasharray="3 2.5"/>' % (cx, cy))

    c0 = px(C[0])
    parts.append('<circle cx="%.1f" cy="%.1f" r="2.6" fill="#3b7dd8"/>' % c0)

    label = format_states(states)
    parts.append('<text x="%.1f" y="%.1f" font-family="monospace" font-size="12" '
                 'text-anchor="middle" fill="#2f2a24">%d. %s</text>' % (ox + S / 2, oy + S + 15, index, label))
    parts.append('<text x="%.1f" y="%.1f" font-family="monospace" font-size="10" '
                 'text-anchor="middle" fill="#8a8378">x%d</text>' % (ox + S / 2, oy + S + 27, orbit))


def build():
    cs = classes()
    rows = (len(cs) + COLS - 1) // COLS
    width = PAD * 2 + COLS * S + (COLS - 1) * GAP
    height = TOP + rows * (S + GAP) + 92
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">'
             % (width, height, width, height),
             '<rect width="100%" height="100%" fill="#faf8f4"/>',
             '<text x="%d" y="24" font-family="monospace" font-size="15" fill="#2f2a24">'
             'The 70 shapes to model &#183; A=empty  R=roofed  B=continues up  '
             'U=soffit under an arch</text>' % PAD]
    for i, (states, orbit) in enumerate(cs):
        ox = PAD + (i % COLS) * (S + GAP)
        oy = TOP + (i // COLS) * (S + GAP)
        draw(i + 1, states, orbit, ox, oy, parts)

    ly = TOP + rows * (S + GAP) + 14
    legend = [
        ('<rect x="%d" y="%d" width="16" height="12" fill="%s" stroke="#cfc8bb"/>' % (PAD, ly, FILL[CORNER_AIR]), "A  empty quarter"),
        ('<rect x="%d" y="%d" width="16" height="12" fill="%s" stroke="#cfc8bb"/>' % (PAD + 150, ly, FILL[CORNER_ROOF]), "R  solid, roof on top"),
        ('<rect x="%d" y="%d" width="16" height="12" fill="%s" stroke="#cfc8bb"/>' % (PAD + 330, ly, FILL[CORNER_BODY]), "B  solid, carries on up"),
        ('<rect x="%d" y="%d" width="16" height="12" fill="%s" stroke="#cfc8bb"/>' % (PAD + 520, ly, FILL[CORNER_UNDER]), "U  empty, solid above"),
    ]
    for shape, _ in legend:
        parts.append(shape)
    for i, (_, text) in enumerate(legend):
        x = PAD + [0, 150, 330, 520][i] + 22
        parts.append('<text x="%d" y="%d" font-family="monospace" font-size="11" fill="#2f2a24">%s</text>' % (x, ly + 10, text))

    ly2 = ly + 26
    parts.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#2f2a24" stroke-width="5" stroke-linecap="round"/>' % (PAD, ly2 + 5, PAD + 24, ly2 + 5))
    parts.append('<text x="%d" y="%d" font-family="monospace" font-size="11" fill="#2f2a24">wall (midpoint to centre)</text>' % (PAD + 32, ly2 + 9))
    parts.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#2f2a24" stroke-width="3.5" stroke-dasharray="4 3" stroke-linecap="round"/>' % (PAD + 260, ly2 + 5, PAD + 284, ly2 + 5))
    parts.append('<text x="%d" y="%d" font-family="monospace" font-size="11" fill="#2f2a24">step (eave to storey top)</text>' % (PAD + 292, ly2 + 9))
    parts.append('<circle cx="%d" cy="%d" r="5.5" fill="none" stroke="#b4432f" stroke-width="2"/>' % (PAD + 520, ly2 + 5))
    parts.append('<text x="%d" y="%d" font-family="monospace" font-size="11" fill="#2f2a24">roof cap (ridge on the grid vertex)</text>' % (PAD + 532, ly2 + 9))
    parts.append('<circle cx="%d" cy="%d" r="2.6" fill="#3b7dd8"/>' % (PAD, ly2 + 26))
    parts.append('<text x="%d" y="%d" font-family="monospace" font-size="11" fill="#2f2a24">'
                 'local corner 0 &#183; dashed ring = soffit &#183; xN = how many of the 256 '
                 'orientations this one shape covers</text>' % (PAD + 12, ly2 + 30))
    parts.append("</svg>")
    return "\n".join(parts)


if __name__ == "__main__":
    open(sys.argv[1], "w").write(build())
    print("wrote", sys.argv[1])
