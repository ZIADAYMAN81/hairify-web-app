"""
strands.py — Hair drawn strand by strand.

A hairstyle is a few guide curves in head coordinates. Thousands of strands follow the guides, each
with its own wander, wave and tone. Every point of a strand has a depth, so nearer hair hides the
hair behind it, and a tone that depends on how it catches the light.

Head coordinates: the origin is between the eyes, x runs right and y runs down, and 1 is the distance
from the eyes to the mouth. The chin is near y = 1.7 and the top of the skull near y = -1.7.
"""

from typing import Sequence, Tuple

import numpy as np

# The drawing area, in head coordinates
LEFT, TOP, WIDTH, HEIGHT = -2.5, -2.7, 5.0, 6.5

_LIGHT = np.array([-0.38, -0.62, 0.69])  # from the upper left, in front of the face
_FINE = 2                                # drawn this many times larger, then averaged for soft edges


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

class StrandCanvas:
    """Collects strands and works out which one is in front at every pixel."""

    def __init__(self, width: int):
        self.w, self.h = width, int(round(width * HEIGHT / WIDTH))
        self._scale = width * _FINE / WIDTH
        self._points = []

    def add(self, points: np.ndarray, tone: np.ndarray, thickness: int = 1) -> None:
        """
        points    : (strands, steps, 3) x, y in head coordinates and depth (higher is nearer).
                    Steps with x = NaN are left out.
        tone      : (strands, steps), 0 = black, 1 = the hair colour, above 1 = shine
        thickness : in fine pixels
        """
        xy = (points[:, :, :2] - (LEFT, TOP)) * self._scale
        steps = xy.shape[1]
        longest = np.nansum(np.hypot(*np.moveaxis(np.diff(xy, axis=1), 2, 0)), axis=1).max()
        at = np.linspace(0, steps - 1, int(longest * 1.05) + 2)      # one sample per fine pixel
        i = np.minimum(at.astype(int), steps - 2)
        f = (at - i).astype(np.float32)
        x, y, depth, tone = ((v[:, i] * (1 - f) + v[:, i + 1] * f).ravel() for v in
                             (a.astype(np.float32) for a in (xy[:, :, 0], xy[:, :, 1], points[:, :, 2], tone)))
        keep = np.isfinite(x)
        x, y, depth, tone = x[keep], y[keep], depth[keep], tone[keep]
        reach = range(-(thickness // 2), thickness - thickness // 2)
        for dx, dy in sorted({(o, 0) for o in reach} | {(0, o) for o in reach}):
            self._points.append((x + dx, y + dy, depth, tone))

    def render(self) -> Tuple[np.ndarray, np.ndarray]:
        """The finished drawing as (tone, alpha), each (h, w)."""
        W, H = self.w * _FINE, self.h * _FINE
        x, y, depth, tone = (np.concatenate(c) for c in zip(*self._points))
        x, y = np.rint(x).astype(np.int32), np.rint(y).astype(np.int32)
        inside = (x >= 0) & (y >= 0) & (x < W) & (y < H)
        pixel, depth, tone = (y * W + x)[inside], depth[inside], tone[inside]

        # Paint from back to front: the last strand written to a pixel is the nearest
        levels = ((depth - depth.min()) / max(np.ptp(depth), 1e-6) * 65535).astype(np.uint16)
        order = np.argsort(levels, kind="stable")
        fine_tone, fine_alpha = np.zeros(W * H, np.float32), np.zeros(W * H, np.float32)
        fine_tone[pixel[order]] = tone[order]
        fine_alpha[pixel] = 1

        def shrink(v):
            return v.reshape(self.h, _FINE, self.w, _FINE).mean(axis=(1, 3))

        alpha = shrink(fine_alpha)
        return np.where(alpha > 0, shrink(fine_tone) / np.maximum(alpha, 1e-6), 0), alpha


def paint(tone: np.ndarray, alpha: np.ndarray, color: Sequence[int]) -> np.ndarray:
    """Turn a drawing into an RGBA uint8 picture in the given hair colour."""
    color = np.asarray(color, dtype=float)
    dark, shine = color * 0.10, np.minimum(255, color * 1.5 + 62)
    t = np.clip(tone, 0, 2)[:, :, None]
    rgb = np.where(t < 1, dark + (color - dark) * t ** 1.25, color + (shine - color) * (t - 1))
    return np.dstack([rgb, alpha * 255]).clip(0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Curves and light
# ---------------------------------------------------------------------------

def curve(points, steps: int) -> np.ndarray:
    """Smooth curve through the points (Catmull-Rom), as evenly spaced steps."""
    p = np.asarray(points, dtype=float)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    t = np.linspace(0, 1, 24, endpoint=False)[:, None]
    parts = [0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3)
             for a, b, c, d in zip(p, p[1:], p[2:], p[3:])]
    line = np.vstack(parts + [p[-2:-1]])
    along = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    return np.stack([np.interp(np.linspace(0, along[-1], steps), along, line[:, k]) for k in (0, 1)], axis=1)


def _wander(rng, count: int, steps: int, knots: int) -> np.ndarray:
    """Smooth random curves, (count, steps), mostly between -1 and 1."""
    k = rng.normal(0, 0.55, (count, knots))
    x = np.linspace(0, knots - 1, steps)
    i = np.minimum(x.astype(int), knots - 2)
    f = x - i
    f = f * f * (3 - 2 * f)
    return k[:, i] * (1 - f) + k[:, i + 1] * f


def _across(guides_inner: np.ndarray, guides_outer: np.ndarray, share: np.ndarray) -> np.ndarray:
    """Paths between two guides; share 0 follows the inner one and 1 the outer one."""
    return guides_inner[None] * (1 - share[..., None]) + guides_outer[None] * share[..., None]


def _sideways(xy: np.ndarray) -> np.ndarray:
    """Unit vectors at right angles to each path."""
    t = np.gradient(xy, axis=1)
    t /= np.maximum(np.linalg.norm(t, axis=2, keepdims=True), 1e-9)
    return np.stack([-t[:, :, 1], t[:, :, 0]], axis=2)


def _catch_light(points: np.ndarray, sharpness: float) -> Tuple[np.ndarray, np.ndarray]:
    """Brightest where a strand runs across the light, after Kajiya and Kay. Returns (soft, shine)."""
    t = np.gradient(points, axis=1)
    t /= np.maximum(np.linalg.norm(t, axis=2, keepdims=True), 1e-9)
    soft = np.sqrt(np.clip(1 - (t @ _LIGHT) ** 2, 0, 1))
    return soft, soft ** sharpness


def _trim(points: np.ndarray, lengths: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Cut each strand at its own share of its length. Returns the strands and the share at each step."""
    steps = points.shape[1]
    at = np.linspace(0, 1, steps)[None] * lengths[:, None] * (steps - 1)
    at = np.minimum(at, steps - 1)
    i = np.minimum(at.astype(int), steps - 2)
    f = (at - i)[..., None]
    pick = lambda j: np.take_along_axis(points, j[..., None], axis=1)
    return pick(i) * (1 - f) + pick(i + 1) * f, at / (steps - 1)


def _face_edge(x, y):
    """Distance from the middle of the face, where 1 is its edge."""
    return np.hypot(x / 0.97, (y - 0.34) / 1.34)


def hairline(x):
    """Height of the hairline: across the forehead, then down in front of the ears."""
    x = np.abs(x)
    return -1.02 + 0.16 * (x / 0.8) ** 2 + 1.25 * np.clip((x - 0.80) / 0.20, 0, 1) ** 1.5


def _on_skull(x, y):
    return np.hypot(x / 1.10, (y + 0.22) / 1.47) < 1


def _skull_light(x, y) -> Tuple[np.ndarray, np.ndarray]:
    """How brightly the round of the head is lit at (x, y), and how near it is."""
    nx, ny = np.clip(x, -1.1, 1.1) / 1.12, (np.clip(y, -1.68, 0.4) + 0.22) / 1.50
    nz = np.sqrt(np.clip(1 - nx ** 2 - ny ** 2, 0.03, 1))
    return np.clip(nx * _LIGHT[0] + ny * _LIGHT[1] + nz * _LIGHT[2], 0, 1), nz


# ---------------------------------------------------------------------------
# Long hair
# ---------------------------------------------------------------------------

def long_hair(canvas: StrandCanvas, rng, side: int, inner, outer, locks: int = 95, per_lock: int = 30,
              wave: float = 0.0, waves: float = 3.0, frizz: float = 0.012, lock_width: float = 0.075,
              ends: Tuple[float, float] = (0.88, 1.0)) -> None:
    """
    Hair falling on one side of the parting (side is -1 for left, 1 for right).

    inner and outer are guides from the parting to the ends, along the face and along the outside.
    Locks are spread between them, and strands stay close to their own lock.
    """
    steps = 60
    T = np.linspace(0, 1, steps)
    inner, outer = curve(inner, steps) * (side, 1), curve(outer, steps) * (side, 1)

    # Each lock has a place between the guides, a depth, a brightness, a width and a wave of its own
    place = np.sort(rng.uniform(0, 1, locks))
    depth, bright = rng.uniform(0, 1, locks), rng.normal(1, 0.11, locks)
    width = lock_width * rng.uniform(0.6, 1.35, locks)
    phase = 2.4 * place + rng.normal(0, 0.55, locks) + side
    drift = _wander(rng, locks, steps, 4) * 0.05

    # Strands sit around the middle of their lock (off = 0) and close up towards the ends
    lock = np.repeat(np.arange(locks), per_lock)
    n = lock.size
    off = np.clip(rng.normal(0, 0.5, n), -1.2, 1.2)
    share = np.clip(place[lock][:, None] + (width[lock] * off)[:, None] * (1 - 0.55 * T ** 1.5) + drift[lock] * T,
                    -0.03, 1.03)
    swing = np.clip((T - 0.25) / 0.35, 0, 1) ** 1.2                    # the wave starts below the crown
    turn = 2 * np.pi * waves * T[None] + phase[lock][:, None] + 0.35 * off[:, None]
    xy = _across(inner, outer, share)
    xy = xy + _sideways(xy) * (wave * swing * np.sin(turn) + frizz * _wander(rng, n, steps, 9) * (0.3 + T)
                               + 0.012 * _wander(rng, n, steps, 14) * np.exp(-T / 0.05))[:, :, None]
    xy[:, :, 0] += rng.normal(0, 0.012, n)[:, None] * np.exp(-T / 0.04)  # an uneven parting
    z = (0.5 * depth + 0.22 * (1 - place))[lock][:, None] + 0.10 * (1 - off[:, None] ** 2) \
        + 1.3 * wave * swing * np.cos(turn) + rng.uniform(0, 0.10, n)[:, None]
    points, along = _trim(np.dstack([xy, z]), rng.uniform(*ends, locks)[lock] * rng.uniform(0.95, 1.03, n))

    # Light: darker at the edges of each lock, near the neck and at the parting; shine over the crown
    soft, shine = _catch_light(points, 16)
    x, y = points[:, :, 0], points[:, :, 1]
    round_ = 0.50 + 0.50 * np.sin(np.pi * (0.12 + 0.80 * np.clip(share, 0, 1)))
    uneven = rng.normal(0, 0.014, locks)[lock][:, None] + rng.normal(0, 0.006, n)[:, None]
    crown = np.exp(-((along - 0.17 - 0.05 * share - uneven) / 0.055) ** 2)
    lower = np.exp(-((along - 0.52 - 2 * uneven) / 0.13) ** 2)
    neck = 1 - 0.42 * np.clip((y - 0.8) / 0.9, 0, 1) * np.clip(1 - share / 0.5, 0, 1)
    parting = 1 - 0.45 * np.exp(-np.abs(x) / 0.05) * (y < -0.9)
    sparkle = rng.uniform(0.3, 1.3, n)[:, None]
    tone = (0.34 + 0.52 * soft) * bright[lock][:, None] * (1 - 0.36 * np.minimum(off ** 2, 1.2))[:, None] * neck
    tone = tone * round_ * rng.normal(1, 0.11, n)[:, None] + (0.62 * crown + 0.16 * lower) * round_ * sparkle
    if wave > 0.05:
        tone = tone + 0.55 * shine * swing * sparkle
    canvas.add(points, tone * parting * (1.12 if side < 0 else 1.0))

    # A dark layer underneath, so nothing shows through between the strands
    share = np.repeat(np.linspace(0.09, 0.91, 130)[:, None], steps, axis=1)
    xy = _across(inner, outer, share)
    xy = xy + _sideways(xy) * (wave * swing * np.sin(2 * np.pi * waves * T[None] + 2.4 * share + side))[:, :, None]
    stop = int(steps * ends[0])
    canvas.add(np.dstack([xy, np.full(share.shape, -1.0)])[:, :stop],
               (0.24 + 0.10 * np.sin(np.pi * share))[:, :stop], thickness=5)

    # A few loose hairs on top
    share = rng.uniform(0, 1.05, 26)[:, None] + _wander(rng, 26, steps, 5) * 0.09
    xy = _across(inner, outer, share)
    xy = xy + _sideways(xy) * (0.05 * T * _wander(rng, 26, steps, 7)
                               + wave * swing * np.sin(2 * np.pi * waves * T[None] + rng.uniform(0, 6, 26)[:, None]))[:, :, None]
    canvas.add(np.dstack([xy, np.full(share.shape, 2.0)])[:, :54], np.full((26, 54), 0.85))


def back_hair(canvas: StrandCanvas, rng, side: int, bottom: float, outer: float = 1.2, wave: float = 0.0) -> None:
    """Hair hanging behind the neck: dark, and hidden by the face and neck in front of it."""
    n, steps = 420, 60
    T = np.linspace(0, 1, steps)
    start, end = rng.uniform(0.66, 1.12, n)[:, None], rng.uniform(0.62, outer, n)[:, None]
    low = rng.triangular(bottom * 0.72, bottom * 0.95, bottom * 1.04, n)[:, None]
    x = start * (1 - T) + end * T + 0.06 * _wander(rng, n, steps, 5) + wave * np.sin(9 * T + 3 * start) * T
    y = -0.1 + (low + 0.1) * T
    seen = (_face_edge(x, y) > 1.02) & (x > 0.60 + 0.14 * np.abs(_wander(rng, n, steps, 4)) + 0.05 * T)
    tone = 0.22 + 0.14 * np.clip((x - 0.6) / 0.5, 0, 1) + rng.normal(0, 0.04, n)[:, None] - 0.06 * np.clip(y - 1.6, 0, 1)
    z = -2 + rng.uniform(0, 0.5, n)[:, None]
    canvas.add(np.dstack([np.where(seen, x * side, np.nan), y, np.broadcast_to(z, x.shape)]),
               np.clip(tone, 0.1, 1), thickness=2)


# ---------------------------------------------------------------------------
# Curls and coils
# ---------------------------------------------------------------------------

def curls(canvas: StrandCanvas, rng, side: int, inner, outer, locks: int = 105, per_lock: int = 20,
          radius: float = 0.085, pitch: float = 0.37, ends: Tuple[float, float] = (0.70, 1.0)) -> None:
    """Loose curls between two guides: each lock winds around its own path like a spring."""
    steps = 230
    T = np.linspace(0, 1, steps)
    inner, outer = curve(inner, steps) * (side, 1), curve(outer, steps) * (side, 1)
    place = rng.uniform(-0.02, 1.02, locks)
    path = _across(inner, outer, np.clip(place[:, None] + 0.10 * _wander(rng, locks, steps, 5) * (0.2 + T), -0.04, 1.06))
    length = np.hypot(*np.moveaxis(np.diff(path, axis=1), 2, 0)).sum(axis=1)
    winds = 2 * np.pi * length / (pitch * rng.uniform(0.8, 1.3, locks)) * rng.choice([-1, 1], locks)
    depth, bright = rng.uniform(0, 1.3, locks) + 0.5 * (1 - place), rng.normal(1, 0.13, locks)

    lock = np.repeat(np.arange(locks), per_lock)
    n = lock.size
    r = ((radius * rng.uniform(0.65, 1.35, locks))[lock] * rng.normal(1, 0.16, n))[:, None] * np.clip((T - 0.03) / 0.10, 0, 1)
    turn = winds[lock][:, None] * T[None] + (rng.uniform(0, 7, locks)[lock] + rng.normal(0, 0.42, n))[:, None] \
        + 0.5 * _wander(rng, n, steps, 6)
    xy = path[lock] + _sideways(path)[lock] * (r * np.cos(turn))[:, :, None]
    xy = xy + 0.010 * np.stack([_wander(rng, n, steps, 8), _wander(rng, n, steps, 8)], axis=2)
    points, along = _trim(np.dstack([xy, depth[lock][:, None] + 1.6 * r * np.sin(turn)]),
                          rng.uniform(*ends, locks)[lock] * rng.uniform(0.97, 1.02, n))

    # The near side of each curl is bright, the far side dark
    near = np.take_along_axis(np.sin(turn), np.minimum((along * (steps - 1)).astype(int), steps - 1), axis=1)
    soft, shine = _catch_light(points, 22)
    high = np.clip((0.4 - points[:, :, 1]) / 2.4, 0, 1)
    round_ = 0.55 + 0.45 * np.sin(np.pi * np.clip(0.10 + 0.82 * place[lock][:, None], 0, 1))
    tone = (0.20 + 0.34 * soft + 0.30 * np.clip(near, -0.4, 1)) * round_ * bright[lock][:, None] * (0.80 + 0.30 * high)
    tone = tone + 0.62 * shine * np.clip(near + 0.25, 0, 1) * (0.55 + 0.6 * high) * rng.uniform(0.4, 1.2, n)[:, None]
    tone = tone * rng.normal(1, 0.10, n)[:, None] * (0.62 + 0.38 * np.clip(depth[lock][:, None], 0, 1))
    canvas.add(points, tone * (1.10 if side < 0 else 1.0))

    share = np.repeat(np.linspace(0.07, 0.93, 150)[:, None], steps, axis=1)
    stop = int(steps * ends[0])
    canvas.add(np.dstack([_across(inner, outer, share), np.full(share.shape, -1.0)])[:, :stop],
               np.full((150, stop), 0.17), thickness=5)


def coils(canvas: StrandCanvas, rng, middle=(0.0, -0.62), size=(1.62, 1.62), low: float = 0.75, count: int = 11000) -> None:
    """A round mass of thousands of tight little coils, open at the face and below the ears."""
    (mx, my), (rx, ry) = middle, size
    angle, r = rng.uniform(0, 2 * np.pi, count), np.sqrt(rng.uniform(0, 1, count))
    r = r * (1 + 0.025 * np.sin(9 * angle) + 0.02 * np.sin(17 * angle + 1))
    x, y = mx + rx * r * np.cos(angle), my + ry * r * np.sin(angle)
    keep = (_face_edge(x, y) > 1.04) & (y < low + 0.15 * np.abs(x))
    x, y = x[keep], y[keep]
    n, steps = x.size, 44
    T = np.linspace(0, 1, steps)
    nx, ny = (x - mx) / rx, (y - my) / ry
    nz = np.sqrt(np.clip(1 - nx ** 2 - ny ** 2, 0.02, 1))
    lamp = np.clip(nx * _LIGHT[0] + ny * _LIGHT[1] + nz * _LIGHT[2], 0, 1)[:, None]

    # Every coil heads outwards, more or less, and winds as it goes
    heading = (np.arctan2(ny, nx) + rng.normal(0, 1.0, n))[:, None] + 0.05 * np.cumsum(_wander(rng, n, steps, 4), axis=1)
    length, q = rng.uniform(0.08, 0.20, n)[:, None], rng.uniform(0.024, 0.046, n)[:, None]
    turn = 2 * np.pi * rng.uniform(1.6, 3.0, n)[:, None] * T + rng.uniform(0, 7, n)[:, None]
    dx, dy = np.cos(heading), np.sin(heading)
    X = x[:, None] + length * T * dx - q * np.cos(turn) * dy
    Y = y[:, None] + length * T * dy + q * np.cos(turn) * dx
    top = rng.uniform(0, 1, n)[:, None]                                 # how far out of the mass it sits
    points = np.dstack([X, Y, nz[:, None] + 0.9 * top + 1.2 * q * np.sin(turn)])

    _, shine = _catch_light(points, 10)
    patchy = 0.5 + 0.5 * np.sin(7.1 * x + 1.3 * np.sin(5 * y)) * np.sin(6.3 * y + 1.7 * np.sin(4 * x))
    tone = (0.30 + 0.95 * lamp ** 1.2) * (0.25 + 0.95 * top ** 1.3) * (0.60 + 0.40 * np.sin(turn)) * (0.82 + 0.30 * patchy[:, None])
    tone = tone + 0.75 * shine * lamp ** 1.5 * top * np.clip(np.sin(turn) + 0.2, 0, 1)
    edge = _face_edge(X, Y)
    points[edge < 0.985] = np.nan
    canvas.add(points, tone * (0.5 + 0.5 * np.clip((edge - 1) / 0.20, 0, 1)), thickness=2)

    gx, gy = np.meshgrid(mx + rx * np.linspace(-0.97, 0.97, 420), my + ry * np.linspace(-0.97, 0.97, 420))
    inside = (np.hypot((gx - mx) / rx, (gy - my) / ry) < 0.95) & (_face_edge(gx, gy) > 1.05) & (gy < low - 0.03 + 0.15 * np.abs(gx))
    canvas.add(np.dstack([np.where(inside, gx, np.nan), gy, np.full(gx.shape, -1.0)]), np.full(gx.shape, 0.16), thickness=5)


# ---------------------------------------------------------------------------
# Short hair
# ---------------------------------------------------------------------------

def scalp(rng, count: int, sides: float = 0.38) -> Tuple[np.ndarray, np.ndarray]:
    """Roots spread over the part of the scalp that is seen from the front, down to the sideburns."""
    x, y = rng.uniform(-1.12, 1.12, count * 3), rng.uniform(-1.70, sides, count * 3)
    keep = _on_skull(x, y) & (y < hairline(x)) & ((y < -0.4) | (np.abs(x) > 0.93))
    return x[keep][:count], y[keep][:count]


def short_hair(canvas: StrandCanvas, rng, x, y, dx, dy, length, lift: float = 0.0, curl=0.0, bend: float = 0.25,
               depth: float = 0.0, tone: float = 1.0, gloss: float = 0.5) -> None:
    """Short strands from the roots (x, y), leaning along (dx, dy). curl turns them as they grow."""
    n, steps = x.size, 26
    T = np.linspace(0, 1, steps)[None]
    heading = np.arctan2(dy, dx)[:, None] + bend * _wander(rng, n, steps, 3) + np.asarray(curl).reshape(-1, 1) * T
    step = np.broadcast_to(length, (n,))[:, None] / steps
    X = x[:, None] + np.cumsum(np.cos(heading) * step, axis=1)
    Y = y[:, None] + np.cumsum(np.sin(heading) * step, axis=1) - lift * np.sin(np.pi / 2 * T)
    lamp, near = _skull_light(X, Y)
    points = np.dstack([X, Y, near + depth + 0.5 * T + rng.uniform(0, 0.5, n)[:, None]])
    soft, shine = _catch_light(points, 12)
    light = (0.22 + 0.50 * lamp) * (0.55 + 0.55 * soft) * (0.72 + 0.45 * T) * rng.normal(1, 0.16, n)[:, None]
    canvas.add(points, tone * (light + gloss * shine * lamp ** 1.3 * rng.uniform(0.3, 1.3, n)[:, None]))


def stubble(canvas: StrandCanvas, rng, count: int, density=None, length: float = 0.055, tone: float = 0.95) -> None:
    """Clipped hair. density(x, y) from 0 to 1 thins it out, for faded sides."""
    x, y = scalp(rng, count)
    chance = 0.25 + 0.75 * np.clip((hairline(x) - y) / 0.10, 0, 1)      # soft at the hairline
    if density is not None:
        chance = chance * density(x, y)
    keep = rng.uniform(0, 1, x.size) < chance
    x, y = x[keep], y[keep]
    short_hair(canvas, rng, x, y, 0.8 * x + rng.normal(0, 0.3, x.size), y + 1.9 + rng.normal(0, 0.3, x.size),
               length * rng.uniform(0.6, 1.3, x.size), tone=tone, gloss=0.25)


def undercoat(canvas: StrandCanvas, tone: float = 0.2, where=None) -> None:
    """Dark hair close to the scalp, so skin does not show between longer strands."""
    x, y = np.meshgrid(np.linspace(-1.12, 1.12, 380), np.linspace(-1.75, 0.4, 380))
    keep = (np.hypot(x / 1.09, (y + 0.22) / 1.46) < 1) & (y < hairline(x) - 0.04) & ((y < -0.4) | (np.abs(x) > 0.95))
    if where is not None:
        keep &= where(x, y)
    canvas.add(np.dstack([np.where(keep, x, np.nan), y, np.full(x.shape, -1.0)]), np.full(x.shape, tone), thickness=5)


def combed_hair(canvas: StrandCanvas, rng, root, middle, tip, shine_at: float = 0.5, depth=0.0) -> None:
    """Hair combed in one bend from root to tip by way of middle, each (strands, 2)."""
    n, steps = root.shape[0], 44
    T = np.linspace(0, 1, steps)[None, :, None]
    xy = (1 - T) ** 2 * root[:, None] + 2 * T * (1 - T) * middle[:, None] + T ** 2 * tip[:, None]
    xy = xy + 0.012 * np.stack([_wander(rng, n, steps, 5), _wander(rng, n, steps, 5)], axis=2) * np.sin(np.pi * T)
    T = T[:, :, 0]
    lamp, near = _skull_light(xy[:, :, 0], xy[:, :, 1])
    points = np.dstack([xy, near + np.asarray(depth).reshape(-1, 1) + rng.uniform(0, 0.3, n)[:, None]])
    soft, _ = _catch_light(points, 10)
    band = np.exp(-((T - shine_at - rng.normal(0, 0.03, n)[:, None]) / 0.13) ** 2)
    tone = (0.25 + 0.55 * lamp) * (0.60 + 0.50 * soft) * rng.normal(1, 0.13, n)[:, None] * (0.5 + 0.5 * np.clip(T / 0.08, 0, 1))
    canvas.add(points, tone + 0.55 * band * lamp * rng.uniform(0.3, 1.3, n)[:, None])


def bun(canvas: StrandCanvas, rng, x: float, y: float, rx: float, ry: float) -> None:
    """A knot of hair wound around itself."""
    n, steps = 3400, 60
    T = np.linspace(0, 1, steps)[None]
    r = np.clip(np.sqrt(rng.uniform(0, 1, n))[:, None] * 0.94 + 0.10 * (T - 0.5) + 0.03 * _wander(rng, n, steps, 5), 0.0, 1.0)
    turn = rng.uniform(0, 2 * np.pi, n)[:, None] + 2.0 * T
    u, v = r * np.cos(turn), r * np.sin(turn)
    nz = np.sqrt(np.clip(1 - r ** 2, 0.03, 1))
    lamp = np.clip(u * _LIGHT[0] + v * _LIGHT[1] + nz * _LIGHT[2], 0, 1)
    points = np.dstack([x + rx * u, y + ry * v, 3 + nz + rng.uniform(0, 0.25, n)[:, None]])
    soft, shine = _catch_light(points, 12)
    ring = 0.86 + 0.14 * np.sin(9 * r + 1.5 * np.sin(2 * turn))          # the turns of the knot
    canvas.add(points, (0.20 + 0.72 * lamp) * (0.55 + 0.5 * soft) * ring * rng.normal(1, 0.14, n)[:, None]
               + 0.6 * shine * lamp ** 1.5 * rng.uniform(0.3, 1.2, n)[:, None])


def braid(canvas: StrandCanvas, rng, path: np.ndarray, width: float, turns: float, depth: float = 0.0,
          tone=1.0, hide_behind_face: bool = False) -> None:
    """Three locks weaving over and under each other along a path of (steps, 2)."""
    steps, per_lock = path.shape[0], 13
    T = np.linspace(0, 1, steps)
    width = width * np.clip(T / 0.05, 0, 1) ** 0.5 * np.clip((1 - T) / 0.03, 0.35, 1)   # rounded start, thin tip
    off = np.linspace(-1, 1, per_lock)[:, None]
    for third in range(3):
        turn = 2 * np.pi * (turns * T + third / 3)
        over = 0.5 * np.cos(2 * turn)[None] + 0.25 * (1 - off ** 2)
        xy = path[None] + _sideways(path[None]) * ((0.62 * np.sin(turn)[None] + 0.42 * off) * width)[..., None]
        light = (0.44 + 0.46 * over) * (1 - 0.35 * off ** 2) + 0.5 * np.clip(over - 0.30, 0, 1) ** 1.5
        points = np.dstack([xy, depth + 0.3 * over])
        if hide_behind_face:
            points[_face_edge(xy[:, :, 0], xy[:, :, 1]) < 1.03] = np.nan
        canvas.add(points, light * tone * rng.normal(1, 0.10, per_lock)[:, None], thickness=3)
