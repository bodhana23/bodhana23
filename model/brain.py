"""The neural network that lives in this profile's README.

  python3 model/brain.py render              retrain and redraw everything
  python3 model/brain.py learn issues.json   absorb open "teach:" issues, then render

A 2-10-10-1 tanh network with hand-written backprop and Adam. Standard library
only, fixed seed: the same points.csv always gives the same model.
"""
import csv
import json
import math
import os
import random
import re
import sys
from pathlib import Path
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parent.parent
POINTS = ROOT / "model" / "points.csv"
README = ROOT / "README.md"
ASSETS = ROOT / "assets"
REPO = os.environ.get("GITHUB_REPOSITORY", "bodhana23/bodhana23")

COLS, ROWS = "abcdefgh", 6            # clickable squares
TILE_W, TILE_H, STEP = 120, 90, 10    # square size and dot pitch, in SVG units
W, H = len(COLS) * TILE_W, ROWS * TILE_H
COLOR = {"orange": "#FF6A1A", "blue": "#4C6FFF"}

HIDDEN, EPOCHS, RATE, DECAY = 10, 500, 0.03, 0.0005
SNAPSHOTS = [0, 6, 15, 30, 60, 120, 240, EPOCHS]
VISITOR_WEIGHT = 3      # one click should visibly matter against the seed data
MAX_VISITOR_POINTS = 150
MAX_PER_PERSON = 10     # nobody gets to own the model

TEACH = re.compile(r"teach:\s*([a-h])([1-6])\s+(orange|blue)\s*", re.I)
LOGIN = re.compile(r"[A-Za-z0-9-]{1,39}(\[bot\])?")


# ---------------------------------------------------------------- data

def load_points():
    with POINTS.open(newline="") as f:
        return [{**r, "x": float(r["x"]), "y": float(r["y"])} for r in csv.DictReader(f)]


def save_points(points):
    with POINTS.open("w", newline="") as f:
        out = csv.DictWriter(f, ["x", "y", "label", "by", "issue"], lineterminator="\n")
        out.writeheader()
        out.writerows(points)


def active(points):
    """Seed data plus recent visitor points, capped per person and overall."""
    kept, per_person = [], {}
    for p in reversed([p for p in points if p["issue"]]):
        n = per_person.get(p["by"], 0)
        if n < MAX_PER_PERSON and len(kept) < MAX_VISITOR_POINTS:
            per_person[p["by"]] = n + 1
            kept.append(p)
    return [p for p in points if not p["issue"]] + kept[::-1]


def scale(x, y):
    """SVG units to network inputs, centred and isotropic."""
    return (x - W / 2) / (H / 2), (y - H / 2) / (H / 2)


def cell_centre(cell):
    return (COLS.index(cell[0]) + 0.5) * TILE_W, (int(cell[1]) - 0.5) * TILE_H


# --------------------------------------------------------------- model

def forward(net, x, y):
    w1, w2, w3 = net
    a = [math.tanh(w[0] * x + w[1] * y + w[2]) for w in w1]
    b = [math.tanh(sum(p * q for p, q in zip(w, a)) + w[-1]) for w in w2]
    z = sum(p * q for p, q in zip(w3[0], b)) + w3[0][-1]
    return a, b, 1 / (1 + math.exp(-max(-40.0, min(40.0, z))))


def predict(net, x, y):
    """Probability that an SVG-space position is blue."""
    return forward(net, *scale(x, y))[2]


def belief(net, cell):
    return "blue" if predict(net, *cell_centre(cell)) >= 0.5 else "orange"


def train(points):
    """Full-batch Adam on weighted log loss. Returns the net at each snapshot."""
    rng = random.Random(23)

    def layer(n, inputs, gain):
        return [[rng.gauss(0, gain / math.sqrt(inputs)) for _ in range(inputs + 1)]
                for _ in range(n)]

    net = [layer(HIDDEN, 2, 2.0), layer(HIDDEN, HIDDEN, 1.0), layer(1, HIDDEN, 1.0)]
    m = [[[0.0] * len(w) for w in part] for part in net]
    v = [[[0.0] * len(w) for w in part] for part in net]
    data = [(*scale(p["x"], p["y"]), float(p["label"] == "blue"),
             VISITOR_WEIGHT if p["issue"] else 1) for p in points]
    total = sum(d[3] for d in data)
    snaps = []

    for t in range(EPOCHS + 1):
        if t in SNAPSHOTS:
            snaps.append([[w[:] for w in part] for part in net])
        g = [[[DECAY * x for x in w] for w in part] for part in net]
        for x, y, target, weight in data:
            a, b, p = forward(net, x, y)
            dz = (p - target) * weight / total
            db = [dz * net[2][0][j] * (1 - b[j] ** 2) for j in range(HIDDEN)]
            da = [sum(db[j] * net[1][j][i] for j in range(HIDDEN)) * (1 - a[i] ** 2)
                  for i in range(HIDDEN)]
            for part, deltas, inputs in ((0, da, (x, y, 1)), (1, db, a + [1]), (2, [dz], b + [1])):
                for row, d in zip(g[part], deltas):
                    for k, value in enumerate(inputs):
                        row[k] += d * value
        rate = RATE * math.sqrt(1 - 0.999 ** (t + 1)) / (1 - 0.9 ** (t + 1))
        for part, mp, vp, gp in zip(net, m, v, g):
            for w, mw, vw, gw in zip(part, mp, vp, gp):
                for k, d in enumerate(gw):
                    mw[k] = 0.9 * mw[k] + 0.1 * d
                    vw[k] = 0.999 * vw[k] + 0.001 * d * d
                    w[k] -= rate * mw[k] / (math.sqrt(vw[k]) + 1e-8)
    return snaps


# ------------------------------------------------------------- drawing

def dot(p, biggest):
    """Halftone: colour is the predicted class, size is the confidence."""
    sure = abs(p - 0.5) * 2
    return "blue" if p >= 0.5 else "orange", round(biggest * (0.16 + 0.84 * sure ** 0.8), 1)


def draw_tile(net, points, col, row):
    x0, y0 = col * TILE_W, row * TILE_H
    groups = {"orange": [], "blue": []}
    for j in range(TILE_H // STEP):
        for i in range(TILE_W // STEP):
            x, y = x0 + (i + 0.5) * STEP, y0 + (j + 0.5) * STEP
            colour, r = dot(predict(net, x, y), 4.3)
            groups[colour].append(f'<circle cx="{x:g}" cy="{y:g}" r="{r}"/>')
    marks = []
    for p in points:
        if x0 - 14 < p["x"] < x0 + TILE_W + 14 and y0 - 14 < p["y"] < y0 + TILE_H + 14:
            r, ring = (9, 4) if p["issue"] else (5.5, 2.5)
            marks.append(f'<circle cx="{p["x"]:g}" cy="{p["y"]:g}" r="{r + ring}" fill="#0B0D12"/>'
                         f'<circle cx="{p["x"]:g}" cy="{p["y"]:g}" r="{r}" fill="#fff"/>'
                         f'<circle cx="{p["x"]:g}" cy="{p["y"]:g}" r="{r * 0.62:.1f}" fill="{COLOR[p["label"]]}"/>')
    body = "".join(f'<g fill="{COLOR[c]}">{"".join(d)}</g>' for c, d in groups.items() if d)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{x0} {y0} {TILE_W} {TILE_H}" '
            f'width="{TILE_W}" height="{TILE_H}">{body}{"".join(marks)}</svg>\n')


def draw_hero(snaps, ink, quiet):
    """Name on the left; on the right, the last training run replayed once."""
    pitch, nx, ny, left, top = 14, 32, 18, 540, 24
    times = ";".join(f"{i / (len(snaps) - 1):.3f}" for i in range(len(snaps)))
    timing = f'keyTimes="{times}" dur="5s" fill="freeze"'
    dots = []
    for j in range(ny):
        for i in range(nx):
            fx, fy = (i + 0.5) / nx * W, (j + 0.5) / ny * H
            frames = [dot(predict(s, fx, fy), 6.1) for s in snaps]
            colours = [COLOR[c] for c, _ in frames]
            motion = f'<animate attributeName="r" values="{";".join(str(r) for _, r in frames)}" {timing}/>'
            if len(set(colours)) > 1:
                motion += f'<animate attributeName="fill" values="{";".join(colours)}" {timing}/>'
            dots.append(f'<circle cx="{left + (i + 0.5) * pitch:g}" cy="{top + (j + 0.5) * pitch:g}" '
                        f'r="{frames[-1][1]}" fill="{colours[-1]}">{motion}</circle>')
    font = "-apple-system, 'Segoe UI', 'Helvetica Neue', Helvetica, Arial, sans-serif"
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 300" width="1000" height="300" role="img" aria-label="Bodhana Jayawickrama, software engineer intern at Torch Labs">
<g font-family="{font}" fill="{ink}">
<text x="0" y="112" font-size="74" font-weight="800" letter-spacing="-2.5">Bodhana</text>
<text x="0" y="184" font-size="74" font-weight="800" letter-spacing="-2.5" textLength="488" lengthAdjust="spacingAndGlyphs">Jayawickrama</text>
<text x="3" y="232" font-size="23" fill="{quiet}">Software engineer intern at Torch Labs</text>
</g>
{"".join(dots)}
</svg>
'''


def board(net):
    rows = []
    for row in range(1, ROWS + 1):
        tiles = ""
        for col in COLS:
            cell = f"{col}{row}"
            now = belief(net, cell)
            want = "orange" if now == "blue" else "blue"
            query = urlencode({
                "title": f"teach: {cell} {want}",
                "body": f"The model thinks {cell} is {now}. I say it is {want}.\n\n"
                        "Just press the submit button. The model retrains and replies here.",
            }).replace("&", "&amp;")
            tiles += (f'<a href="https://github.com/{REPO}/issues/new?{query}">'
                      f'<img src="./assets/field/{cell}.svg" width="12%" align="top" '
                      f'alt="{cell}: {now}" title="{cell} looks {now} to me. Disagree?"></a>')
        rows.append(tiles)
    return '<div align="center">\n' + "<br>\n".join(rows) + "\n</div>"


def status(net, points):
    used = active(points)
    right = sum((predict(net, p["x"], p["y"]) >= 0.5) == (p["label"] == "blue") for p in used)
    lessons = [p for p in points if p["issue"]]
    text = (f"**Right now:** trained on {len(used)} points, fits {100 * right / len(used):.0f}% of them, "
            f"corrected by visitors {len(lessons)} time{'' if len(lessons) == 1 else 's'}.")
    if not lessons:
        return text + " Nobody has argued with it yet. You could be first."
    recent = ", ".join(
        f'[{p["by"]}](https://github.com/{REPO}/issues/{p["issue"]}) ({p["label"]})'
        for p in lessons[:-6:-1])
    return f"{text}\n\n**Latest teachers:** {recent}"


def fill(text, name, content):
    pattern = re.compile(rf"(<!-- {name}:start -->\n).*?(<!-- {name}:end -->)", re.S)
    text, n = pattern.subn(lambda m: f"{m[1]}{content}\n{m[2]}", text)
    if n != 1:
        raise SystemExit(f"README.md needs exactly one {name} block, found {n}")
    return text


def render(points):
    used = active(points)
    snaps = train(used)
    net = snaps[-1]
    (ASSETS / "field").mkdir(parents=True, exist_ok=True)
    for c, col in enumerate(COLS):
        for r in range(ROWS):
            (ASSETS / "field" / f"{col}{r + 1}.svg").write_text(draw_tile(net, used, c, r))
    (ASSETS / "hero-dark.svg").write_text(draw_hero(snaps, "#F0F3F8", "#9AA4B2"))
    (ASSETS / "hero-light.svg").write_text(draw_hero(snaps, "#0B0D12", "#57606A"))
    text = README.read_text()
    text = fill(text, "board", board(net))
    text = fill(text, "status", status(net, points))
    README.write_text(text)
    return net


# ------------------------------------------------------------ learning

def learn(issues, points):
    """Append valid lessons to points. Returns [(issue number, cell, label)]."""
    seen = {p["issue"] for p in points}
    lessons = []
    for issue in sorted(issues, key=lambda i: i["number"]):
        number, login = str(int(issue["number"])), issue["author"]["login"]
        if not issue["title"].lower().startswith("teach:"):
            continue
        match = TEACH.fullmatch(issue["title"])
        if not match or not LOGIN.fullmatch(login):
            lessons.append((number, None, None))
            continue
        cell, label = (match[1] + match[2]).lower(), match[3].lower()
        lessons.append((number, cell, label))
        if number in seen:      # recorded by a run that died before replying
            continue
        rng = random.Random(int(number))
        x, y = cell_centre(cell)
        points.append({"x": round(x + rng.uniform(-40, 40), 1), "y": round(y + rng.uniform(-26, 26), 1),
                       "label": label, "by": login, "issue": number})
    return lessons


def reply(net, cell, label):
    if cell is None:
        return ("I couldn't read that one. Titles look like `teach: c4 blue`: "
                "a column a-h, a row 1-6, then orange or blue.")
    home = f"https://github.com/{REPO.split('/')[0]}"
    if belief(net, cell) == label:
        verdict = f"You convinced me. **{cell} is {label}** now."
    else:
        verdict = (f"I took your point, but the evidence around {cell} still outweighs it. "
                   f"A second opinion for {label} might do it.")
    return f"{verdict}\n\nI retrained from scratch with your example included. [See the new field]({home}) (images can take a few minutes to refresh)."


def main(args):
    points = load_points()
    if args == ["render"]:
        render(points)
    elif len(args) == 2 and args[0] == "learn":
        lessons = learn(json.loads(Path(args[1]).read_text()), points)
        if not lessons:
            print("[]")
            return
        save_points(points)
        net = render(points)
        print(json.dumps([{"number": n, "body": reply(net, c, l)} for n, c, l in lessons]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
