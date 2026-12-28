"""Render the background film of the app: about a hundred thousand fine strands combed over slowly moving hills.

Everything is computed here with NumPy and Numba (no stock footage, no 3D package). Each strand is walked in small
steps over a height field, lit, and drawn into a depth buffer, so near hills hide far ones. Time only enters as a
point on a circle, so the last frame runs into the first one and the film loops without a jump. The app shows it out of
focus, as soft moving light, so the film is blurred and shrunk while it is written (--blur 0 keeps it sharp).

    python tools/render_film.py --still out.png         # one frame, to judge the look
    python tools/render_film.py --out agneskernel/static/film.mp4     # needs ffmpeg
"""
from __future__ import annotations

import argparse
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit

ASPECT = 1.6
GRID = 420                       # height field resolution per world unit
TILT = np.deg2rad(52)            # the camera looks down on the hills at this angle
PALETTE = np.array([[0.0, 5, 1, 1], [0.12, 20, 4, 3], [0.3, 62, 13, 6], [0.52, 128, 36, 11],   # light, r, g, b
                    [0.72, 188, 74, 25], [0.88, 232, 120, 54], [1.0, 255, 182, 122]])


def waves(x, y, turn, parts):
    """A smooth moving field: a sum of plane waves that sway back and forth once per loop."""
    sway = 2 * np.pi * turn
    return sum(a * np.sin(kx * x + ky * y + phase + 0.8 * np.sin(sway + m)) for a, kx, ky, phase, m in parts)


def ridge(x, y, crest, front, back, height):
    """One hill: a gentle slope towards the camera and a steep one behind its crest."""
    d = y - crest
    return height * np.exp(-np.where(d > 0, d / back, d / front) ** 2)


def fields(turn: float):
    """Height, sideways comb direction and light on a grid, for one moment of the loop (turn runs from 0 to 1)."""
    xs, ys = np.linspace(-0.3, ASPECT + 0.3, int((ASPECT + 0.6) * GRID)), np.linspace(-0.9, 1.9, int(2.8 * GRID))
    x, y = np.meshgrid(xs, ys)
    s = np.sin
    p, q = 0.75 * s(2 * np.pi * turn), 0.75 * np.cos(2 * np.pi * turn)      # two sways, a quarter loop apart
    c1 = -0.47 + 0.58 * np.clip((x - 0.72) / 0.9, 0, 1.4) ** 0.8 + 0.055 * s(3.1 * x + p) + 0.03 * s(7.3 * x - q + 1)
    c2 = 0.16 + 0.34 * (x - 0.9) + 0.09 * s(2.7 * x + 0.6 - q) + 0.035 * s(6.1 * x + p + 2.2)
    c3 = 0.98 - 0.42 * x + 0.09 * s(2.9 * x + 2.0 + p) + 0.03 * s(8.3 * x - q)
    rise = 0.25 + 0.75 / (1 + np.exp(-(x - 0.85) * 9))       # the second hill only stands up on the right
    h = (ridge(x, y, c1, 0.42, 0.12, 0.40) + ridge(x, y, c2, 0.40, 0.15, 0.30 * rise)
         + ridge(x, y, c3, 0.5, 0.17, 0.30)
         + waves(x, y, turn, [(0.035, 4.1, 3.0, 0.3, 1), (0.022, -6.3, 5.2, 1.9, -1), (0.012, 11.0, 7.0, 4.0, 1)]))
    comb = (0.95 * s(2.3 * x + 2.6 * y + 0.4) * (0.6 + 0.4 * s(1.7 * x - 1.9 * y + q))
            + waves(x, y, turn, [(0.42, 3.7, -4.4, 2.0, 1), (0.22, -5.9, 7.1, 0.7, -1)]))
    return xs, ys, h.astype(np.float32), comb.astype(np.float32)


@njit(cache=True, fastmath=False)
def bilinear(f, gx, gy):
    i, j = int(gy), int(gx)
    if i < 0 or j < 0 or i >= f.shape[0] - 1 or j >= f.shape[1] - 1:
        return 0.0
    a, b = gy - i, gx - j
    return (1 - a) * ((1 - b) * f[i, j] + b * f[i, j + 1]) + a * ((1 - b) * f[i + 1, j] + b * f[i + 1, j + 1])


@njit(cache=True)
def comb_strands(depth, lum, h, comb, roots, x_lo, y_lo, grid, scale, cos_t, sin_t):
    """Walk every strand up the hill, lit by its slope, keeping the nearest one at every pixel."""
    rows, cols = depth.shape
    ds = 1.0 / scale
    e = 2.0
    for k in range(roots.shape[0]):
        x, y, tone, length, lift, wide = roots[k]
        n = int(length * scale)
        for q in range(n):
            s = q / n
            gx, gy = (x - x_lo) * grid, (y - y_lo) * grid
            z = bilinear(h, gx, gy)
            v = bilinear(comb, gx, gy)
            hx = (bilinear(h, gx + e, gy) - bilinear(h, gx - e, gy)) * grid / (2 * e)
            hy = (bilinear(h, gx, gy + e) - bilinear(h, gx, gy - e)) * grid / (2 * e)
            up = z + lift * s * s                                    # tips rise off the surface: the furry edge
            r = 1.0 / np.sqrt(1 + v * v)
            tx, ty = v * r, r
            sx = x * scale
            sy = rows - (y * cos_t + up * sin_t) * scale - 1
            near = up * cos_t - y * sin_t
            step = ds / max(0.35, abs(ty * cos_t + (hx * tx + hy * ty) * sin_t) + abs(tx) * 0.7)
            x += tx * step
            y += ty * step
            row = int(sy)
            if row < 0 or row >= rows or sx < -4 or sx > cols + 4:
                continue
            if hy * sin_t + cos_t < 0.12:                            # this slope faces away from the camera
                continue
            # light from the upper right, in front: a surface part and a sheen along the strand
            nz = 1.0 / np.sqrt(1 + hx * hx + hy * hy)
            diffuse = max(0.0, (0.42 * hx * -1 + 0.62 * hy + 0.66) * nz)
            tz = hx * tx + hy * ty
            tl = np.sqrt(1 + tz * tz)
            along = (0.35 * tx - 0.45 * ty + 0.82 * tz) / tl
            sheen = max(0.0, 1 - along * along) ** 9
            level = min(1.0, max(0.0, (z + 0.02) / 0.42))            # valleys are dark, crests catch the light
            light = (0.12 + 0.56 * diffuse * diffuse) * (0.30 + 0.7 * level ** 1.4) + 0.30 * sheen * level * level
            light *= tone * (0.9 + 0.2 * s)
            a = max(0, int(sx - wide * (1 - 0.6 * s)))
            b = min(cols - 1, int(sx + wide * (1 - 0.6 * s)))
            for col in range(a, b + 1):
                if near > depth[row, col]:
                    depth[row, col] = near
                    lum[row, col] = light


def make_roots(count: int, seed: int = 7) -> np.ndarray:
    """The strands: where each is planted, how bright, long, lifted and wide it is. The same for every frame."""
    r = np.random.default_rng(seed)
    x, y = r.uniform(-0.3, ASPECT + 0.3, count), r.uniform(-0.9, 1.75, count)
    clump = sum(a * np.sin(f * x + p) for a, f, p in [(0.15, 41, 0), (0.15, 97, 2), (0.14, 211, 4), (0.10, 467, 1)])
    tone = np.clip(0.86 + clump + r.normal(0, 0.15, count), 0.22, 1.7)
    return np.stack([x, y, tone, r.uniform(0.30, 0.75, count), r.gamma(2.0, 0.009, count), r.uniform(0.8, 1.8, count)],
                    axis=1).astype(np.float32)


def frame(turn: float, height: int, count: int, ss: int = 2) -> np.ndarray:
    """One finished picture as height x width x 3 bytes."""
    rows, cols = height * ss, int(height * ASPECT) * ss
    xs, ys, h, comb = fields(turn)
    depth, lum = np.full((rows, cols), -9e9, np.float32), np.zeros((rows, cols), np.float32)
    comb_strands(depth, lum, h, comb, make_roots(count), xs[0], ys[0], 1 / (xs[1] - xs[0]), float(rows),
                 float(np.cos(TILT)), float(np.sin(TILT)))
    v = np.clip(lum, 0, 1.4) / 1.4
    rgb = np.stack([np.interp(v, PALETTE[:, 0], PALETTE[:, c]) for c in (1, 2, 3)], axis=-1)
    small = rgb.reshape(height, ss, cols // ss, ss, 3).mean(axis=(1, 3))
    return np.clip(small + 0.5, 0, 255).astype(np.uint8)


def _job(args) -> bytes:
    return frame(*args).tobytes()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--still", type=Path, help="write one frame as a picture and stop")
    p.add_argument("--turn", type=float, default=0.0, help="which moment of the loop the still shows (0 to 1)")
    p.add_argument("--out", type=Path, default=Path("agneskernel/static/film.mp4"))
    p.add_argument("--height", type=int, default=1200)
    p.add_argument("--strands", type=int, default=150_000)
    p.add_argument("--seconds", type=float, default=12)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--crf", type=int, default=16)
    p.add_argument("--blur", type=float, default=34, help="blur in pixels; the result is stored at a quarter size")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.still:
        from PIL import Image
        Image.fromarray(frame(a.turn, a.height, a.strands)).save(a.still)
        return
    n = int(a.seconds * a.fps)
    soften = ["-vf", f"gblur=sigma={a.blur}:steps=3,scale=trunc(iw/8)*2:trunc(ih/8)*2:flags=area"] if a.blur else []
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{int(a.height * ASPECT)}x{a.height}", "-r", str(a.fps), "-i", "-", *soften, "-c:v", "libx264",
           "-preset", "slow", "-crf", str(a.crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(a.out)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as ff, ProcessPoolExecutor(a.workers) as pool:
        for i, data in enumerate(pool.map(_job, [(i / n, a.height, a.strands) for i in range(n)])):
            ff.stdin.write(data)
            if i % 30 == 0:
                print(f"{i}/{n}", flush=True)
        ff.stdin.close()
    print(a.out, a.out.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
