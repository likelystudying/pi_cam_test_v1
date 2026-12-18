"""Image-processing primitives shared by the camera simulator and the checks.

Everything here is pure numpy so the framework runs the same on a laptop, in CI
and on a Raspberry Pi. Frames are ``uint8`` arrays shaped ``(H, W, 3)`` in RGB
order unless stated otherwise; most helpers work in float64 internally.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ITU-R BT.601 luma weights, the same ones libcamera uses for its Y plane.
LUMA_WEIGHTS = np.array([0.299, 0.587, 0.114])


def to_float(frame: np.ndarray) -> np.ndarray:
    """Convert a uint8 frame to float64 in the range [0, 1]."""
    if frame.dtype == np.uint8:
        return frame.astype(np.float64) / 255.0
    return frame.astype(np.float64)


def to_uint8(frame: np.ndarray) -> np.ndarray:
    """Convert a float frame in [0, 1] back to uint8, clipping out-of-range values."""
    return np.clip(np.round(frame * 255.0), 0, 255).astype(np.uint8)


def luminance(frame: np.ndarray) -> np.ndarray:
    """Return the luma plane of a frame as float64 in [0, 1]."""
    f = to_float(frame)
    if f.ndim == 2:
        return f
    return f @ LUMA_WEIGHTS


def channel_means(frame: np.ndarray) -> np.ndarray:
    """Mean of each colour channel, as float64 in [0, 1]."""
    f = to_float(frame)
    if f.ndim == 2:
        m = float(f.mean())
        return np.array([m, m, m])
    return f.reshape(-1, f.shape[-1]).mean(axis=0)


def pad_reflect(img: np.ndarray, radius: int) -> np.ndarray:
    """Reflect-pad the first two axes of an image by ``radius`` pixels."""
    pad = [(radius, radius), (radius, radius)] + [(0, 0)] * (img.ndim - 2)
    return np.pad(img, pad, mode="reflect")


def convolve2d(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Same-size 2D correlation of a single-channel image with a small odd kernel."""
    kh, kw = kernel.shape
    if kh % 2 == 0 or kw % 2 == 0:
        raise ValueError("kernel dimensions must be odd")
    ry, rx = kh // 2, kw // 2
    padded = np.pad(img, ((ry, ry), (rx, rx)), mode="reflect")
    out = np.zeros_like(img, dtype=np.float64)
    h, w = img.shape
    for dy in range(kh):
        for dx in range(kw):
            k = kernel[dy, dx]
            if k != 0:
                out += k * padded[dy : dy + h, dx : dx + w]
    return out


def box_blur(img: np.ndarray, radius: int) -> np.ndarray:
    """Fast box blur using an integral image. Works on 2D or 3D arrays."""
    if radius <= 0:
        return img.astype(np.float64)
    f = img.astype(np.float64)
    padded = pad_reflect(f, radius)
    integral = padded.cumsum(axis=0).cumsum(axis=1)
    integral = np.pad(integral, [(1, 0), (1, 0)] + [(0, 0)] * (f.ndim - 2))
    size = 2 * radius + 1
    h, w = f.shape[:2]
    total = (
        integral[size : size + h, size : size + w]
        - integral[:h, size : size + w]
        - integral[size : size + h, :w]
        + integral[:h, :w]
    )
    return total / (size * size)


def gaussian_kernel(sigma: float) -> np.ndarray:
    """1D normalised Gaussian kernel truncated at three sigma."""
    if sigma <= 0:
        return np.array([1.0])
    radius = max(1, int(np.ceil(3 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-(x**2) / (2 * sigma**2))
    return k / k.sum()


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur on a 2D or 3D float image."""
    f = img.astype(np.float64)
    if sigma <= 0:
        return f
    k = gaussian_kernel(sigma)
    r = len(k) // 2
    h, w = f.shape[:2]
    # Horizontal pass
    padded = np.pad(f, [(0, 0), (r, r)] + [(0, 0)] * (f.ndim - 2), mode="reflect")
    tmp = np.zeros_like(f)
    for i, kv in enumerate(k):
        tmp += kv * padded[:, i : i + w]
    # Vertical pass
    padded = np.pad(tmp, [(r, r), (0, 0)] + [(0, 0)] * (f.ndim - 2), mode="reflect")
    out = np.zeros_like(f)
    for i, kv in enumerate(k):
        out += kv * padded[i : i + h, :]
    return out


LAPLACIAN = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = SOBEL_X.T


def laplacian_variance(gray: np.ndarray) -> float:
    """Variance of the Laplacian, the classic focus measure."""
    return float(convolve2d(gray, LAPLACIAN).var())


def gradient_magnitude(gray: np.ndarray) -> np.ndarray:
    """Sobel gradient magnitude of a single-channel image."""
    gx = convolve2d(gray, SOBEL_X)
    gy = convolve2d(gray, SOBEL_Y)
    return np.hypot(gx, gy)


def tenengrad(gray: np.ndarray) -> float:
    """Mean squared Sobel gradient, a second focus measure."""
    return float((gradient_magnitude(gray) ** 2).mean())


def median_filter(gray: np.ndarray, radius: int = 1) -> np.ndarray:
    """Median filter over a (2r+1)^2 window, using a sliding-window view."""
    padded = np.pad(gray, radius, mode="reflect")
    size = 2 * radius + 1
    windows = np.lib.stride_tricks.sliding_window_view(padded, (size, size))
    return np.median(windows.reshape(*gray.shape, size * size), axis=-1)


def local_std(gray: np.ndarray, radius: int) -> np.ndarray:
    """Local standard deviation over a box window."""
    mean = box_blur(gray, radius)
    mean_sq = box_blur(gray * gray, radius)
    return np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))


def histogram(gray: np.ndarray, bins: int = 256) -> np.ndarray:
    """Normalised histogram of a [0, 1] luma plane."""
    hist, _ = np.histogram(gray, bins=bins, range=(0.0, 1.0))
    return hist / max(1, hist.sum())


def entropy(gray: np.ndarray, bins: int = 256) -> float:
    """Shannon entropy in bits of a [0, 1] luma plane."""
    p = histogram(gray, bins)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def rms_contrast(gray: np.ndarray) -> float:
    """Root-mean-square contrast of a luma plane."""
    return float(gray.std())


def downsample(img: np.ndarray, factor: int) -> np.ndarray:
    """Average-pool by an integer factor, cropping any remainder."""
    if factor <= 1:
        return img.astype(np.float64)
    h, w = img.shape[:2]
    h2, w2 = h // factor, w // factor
    cropped = img[: h2 * factor, : w2 * factor].astype(np.float64)
    shape = (h2, factor, w2, factor) + img.shape[2:]
    return cropped.reshape(shape).mean(axis=(1, 3))


@dataclass(frozen=True)
class BBox:
    """Axis-aligned bounding box in pixel coordinates, ``x1``/``y1`` exclusive."""

    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) / 2.0, (self.y0 + self.y1) / 2.0)

    def iou(self, other: "BBox") -> float:
        ix0, iy0 = max(self.x0, other.x0), max(self.y0, other.y0)
        ix1, iy1 = min(self.x1, other.x1), min(self.y1, other.y1)
        inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def scaled(self, factor: float) -> "BBox":
        return BBox(
            int(round(self.x0 * factor)),
            int(round(self.y0 * factor)),
            int(round(self.x1 * factor)),
            int(round(self.y1 * factor)),
        )

    def to_dict(self) -> dict:
        return {"x0": self.x0, "y0": self.y0, "x1": self.x1, "y1": self.y1}


def connected_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Label 4-connected regions of a boolean mask.

    Uses a two-pass union-find, which is fast enough for the frame sizes the
    tests use and avoids a scipy dependency on the Pi.
    """
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    parent: list[int] = [0]

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    next_label = 1
    for y in range(h):
        row = mask[y]
        if not row.any():
            continue
        for x in np.flatnonzero(row):
            up = labels[y - 1, x] if y > 0 else 0
            left = labels[y, x - 1] if x > 0 else 0
            if up and left:
                ru, rl = find(up), find(left)
                labels[y, x] = min(ru, rl)
                if ru != rl:
                    parent[max(ru, rl)] = min(ru, rl)
            elif up or left:
                labels[y, x] = up or left
            else:
                labels[y, x] = next_label
                parent.append(next_label)
                next_label += 1

    if next_label == 1:
        return labels, 0
    roots = np.array([find(i) for i in range(next_label)], dtype=np.int32)
    unique_roots = np.unique(roots[1:])
    remap = np.zeros(next_label, dtype=np.int32)
    for new, root in enumerate(unique_roots, start=1):
        remap[roots == root] = new
    return remap[labels], len(unique_roots)


def component_boxes(labels: np.ndarray, count: int, min_area: int = 1) -> list[tuple[BBox, int]]:
    """Return ``(bbox, pixel_count)`` for each labelled component above ``min_area``."""
    boxes: list[tuple[BBox, int]] = []
    for label in range(1, count + 1):
        ys, xs = np.nonzero(labels == label)
        if len(ys) < min_area:
            continue
        boxes.append((BBox(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1), len(ys)))
    return boxes


def otsu_threshold(gray: np.ndarray, bins: int = 256) -> float:
    """Otsu's threshold for a [0, 1] luma plane."""
    hist = histogram(gray, bins)
    centers = (np.arange(bins) + 0.5) / bins
    w0 = np.cumsum(hist)
    w1 = 1.0 - w0
    mu0_num = np.cumsum(hist * centers)
    mu_total = mu0_num[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        mu0 = mu0_num / w0
        mu1 = (mu_total - mu0_num) / w1
        between = w0 * w1 * (mu0 - mu1) ** 2
    between = np.nan_to_num(between)
    return float(centers[int(np.argmax(between))])
