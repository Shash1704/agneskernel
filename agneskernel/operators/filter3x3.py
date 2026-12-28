"""3x3 image filter: blur, sharpen, edge detection.

    out[i, j] = sum over a, b in 0..2 of  w[a, b] * img[i + a - 1, j + b - 1]

Each output pixel is a weighted sum of the 3x3 block around it. Outside the image the nearest edge
pixel is repeated (OpenCV calls this BORDER_REPLICATE). The weights are not flipped, as in image
libraries and in the convolution layers of neural networks. Pixels are decimals; one channel.

A spec shape [rows, cols] gives the image size. The traps are the ones people really hit: weights
flipped or transposed (invisible with a symmetric blur) and a dark frame from zeros at the border.
"""

from __future__ import annotations

import numpy as np

from agneskernel.types import Case, Relation

SIGNATURE = "def kernel(img: np.ndarray, w: np.ndarray) -> np.ndarray"


def reference(img: np.ndarray, w: np.ndarray) -> np.ndarray:
    """3x3 filter with repeated edge pixels, in the dtype of img.

    Whole-array NumPy. On this project's Mac it is faster than scipy.ndimage.correlate for float32
    and about level for float64, and SciPy silently drops weights below 2.2e-16."""
    rows, cols = img.shape
    p = np.pad(img, 1, mode="edge")
    with np.errstate(invalid="ignore", over="ignore"):
        out = w[0, 0] * p[:rows, :cols]
        for a in range(3):
            for b in range(3):
                if a or b:
                    out += w[a, b] * p[a:a + rows, b:b + cols]
    return np.ascontiguousarray(out)


def exact(img: np.ndarray, w: np.ndarray) -> np.ndarray:
    """The same sums in mpmath at the caller's precision (the oracle for small float64 cases).
    A pixel that touches a NaN or inf has no oracle value: the gate judges it against the reference."""
    import mpmath

    rows, cols = img.shape
    px = [[mpmath.mpf(float(v)) for v in r] for r in img]
    ws = [[mpmath.mpf(float(v)) for v in r] for r in w]
    out = np.empty((rows, cols), dtype=object)
    for i in range(rows):
        for j in range(cols):
            out[i, j] = mpmath.fsum([ws[a][b] * px[min(max(i + a - 1, 0), rows - 1)][min(max(j + b - 1, 0), cols - 1)]
                                     for a in range(3) for b in range(3)])
    return out


def error_scale(img: np.ndarray, w: np.ndarray) -> np.ndarray:
    """The size of the terms each pixel is made of: sum of |w| * |pixel|. Sharpening and edge weights
    subtract nearly equal pixels, and no order of additions can promise a few ULPs of the small rest."""
    return reference(np.abs(img.astype(np.float64)), np.abs(w.astype(np.float64)))


# Order matters: the random stream is drawn in this order, so a seed reproduces a run.
# The first case is also the benchmark input.
CASE_KINDS = (
    "normal",          # noise, nine different random weights: catches flipped or transposed weights
    "photo_blur",      # smooth shapes in 0..255 and the usual (symmetric) blur
    "photo_sharpen",   # sharpening: bright and dark pixels almost cancel, results leave 0..255
    "edge_detect",     # Sobel weights on a flat image with a little noise: heavy cancellation
    "only_corner",     # one weight of 1 in the top-left corner: the image shifted by one pixel
    "bright_border",   # a dark image with a bright, varied frame: catches border mix-ups
    "extreme_values",  # huge and tiny pixels (no overflow, no subnormals)
    "non_contiguous",  # image and weights both column-major (Fortran order)
    "with_nan_inf",    # NaN and inf spread to exactly their 3x3 block, also through a weight of 0
    "one_row",         # a 1 x N image: the rows above and below are both the border
)

BLUR = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 16
SHARPEN = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
SOBEL = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])


def _photo(rows: int, cols: int, rng: np.random.Generator) -> np.ndarray:
    """A picture-like image in 0..255: soft light, one bright rectangle and some grain."""
    y, x = np.mgrid[0:rows, 0:cols]
    img = 110 + 60 * np.sin(5 * x / cols + rng.uniform(0, 6)) * np.cos(4 * y / rows + rng.uniform(0, 6))
    img[rows // 4:rows // 2 + 1, cols // 3:cols // 2 + 1] += 70
    return np.clip(img + rng.normal(0, 4, (rows, cols)), 0, 255)


def _make(kind: str, rows: int, cols: int, dtype: np.dtype, rng: np.random.Generator) -> tuple:
    if kind == "one_row":
        rows = 1
    img, w = rng.standard_normal((rows, cols)), rng.uniform(0.1, 1.0, (3, 3)) * rng.choice([-1.0, 1.0], (3, 3))
    if kind == "photo_blur":
        img, w = _photo(rows, cols, rng), BLUR
    elif kind == "photo_sharpen":
        img, w = _photo(rows, cols, rng), SHARPEN
    elif kind == "edge_detect":
        img, w = 200 + 1e-2 * img, SOBEL
    elif kind == "only_corner":
        w = np.zeros((3, 3))
        w[0, 0] = 1.0
    elif kind == "bright_border":
        frame, img = rng.uniform(100, 200, (rows, cols)), np.zeros((rows, cols))
        img[0], img[-1], img[:, 0], img[:, -1] = frame[0], -frame[-1], 2 * frame[:, 0], -2 * frame[:, -1]
    elif kind == "extreme_values":
        # Nine terms never overflow, and products of tiny pixels stay normal, so doubling stays exact.
        big, small = (1e36, 1e-30) if dtype == np.float32 else (1e300, 1e-290)
        img = rng.uniform(1.0, 2.0, (rows, cols)) * np.where(rng.random((rows, cols)) < 0.5, big, small)
    elif kind == "with_nan_inf":
        w[rng.integers(3), rng.integers(3)] = 0.0
        for v in (np.nan, np.inf, -np.inf):
            img[rng.integers(rows), rng.integers(cols)] = v
    img, w = img.astype(dtype), w.astype(dtype)
    if kind == "non_contiguous":
        return np.asfortranarray(img), np.asfortranarray(w)
    return np.ascontiguousarray(img), np.ascontiguousarray(w)


def make_cases(dtype: np.dtype, shape: tuple, rng: np.random.Generator) -> list[Case]:
    """The hidden cases for one dtype and spec shape [rows, cols]."""
    if len(shape) != 2:
        raise ValueError(f"filter3x3 expects a shape [rows, cols], got {list(shape)}")
    rows, cols = (int(s) for s in shape)
    return [Case(kind, _make(kind, rows, cols, np.dtype(dtype), rng)) for kind in CASE_KINDS]


def bytes_moved(img: np.ndarray, w: np.ndarray) -> int:
    """Read the image once, write the output once (the nine weights do not count)."""
    return int(2 * img.nbytes)


def flops(img: np.ndarray, w: np.ndarray) -> int:
    """Nine multiplications and eight additions per pixel."""
    return int(17 * img.size)


# --- Metamorphic relations: linear in the image, and no preferred direction ---------------

def _keep_layout(like: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.asfortranarray(v) if like.flags.f_contiguous and not like.flags.c_contiguous else np.ascontiguousarray(v)


def _double(args: tuple, rng: np.random.Generator) -> list[tuple]:
    img, w = args
    return [(_keep_layout(img, img * img.dtype.type(2)), w)]


def _transpose(args: tuple, rng: np.random.Generator) -> list[tuple]:
    img, w = args
    return [(np.ascontiguousarray(img.T), np.ascontiguousarray(w.T))]


def _mirror(args: tuple, rng: np.random.Generator) -> list[tuple]:
    img, w = args
    return [(np.ascontiguousarray(img[:, ::-1]), np.ascontiguousarray(w[:, ::-1]))]


RELATIONS = [
    Relation(
        name="scale_by_two",
        description="an image twice as bright gives a result twice as bright, bit for bit (2 is exact in binary)",
        inputs=_double,
        check=lambda args, outs: (outs[1], outs[0] * outs[0].dtype.type(2)),
        exact=True,
    ),
    Relation(
        name="transpose",
        description="turning image and weights on their side turns the result on its side",
        inputs=_transpose,
        check=lambda args, outs: (outs[1], np.ascontiguousarray(outs[0].T)),
    ),
    Relation(
        name="mirror",
        description="mirroring image and weights left to right mirrors the result",
        inputs=_mirror,
        check=lambda args, outs: (outs[1], np.ascontiguousarray(outs[0][:, ::-1])),
    ),
]
