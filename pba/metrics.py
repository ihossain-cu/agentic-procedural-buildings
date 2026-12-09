"""Image similarity between a candidate render and a target image.

* Silhouette IoU: overlap of the building masks (taken from the alpha channel of
  transparent renders, or from non-background pixels otherwise). Captures
  massing and roof shape.
* SSIM: structural similarity of the grayscale images composited on white.
  Captures facade detail such as the window grid, door and balconies.

score = 0.5 * IoU + 0.5 * SSIM, in [0, 1] (SSIM is clipped at 0).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity


def _load(path: str | Path, size: tuple[int, int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (gray image on white in [0,1], boolean foreground mask)."""
    img = Image.open(path).convert("RGBA")
    if size is not None and img.size != size:
        img = img.resize(size, Image.LANCZOS)
    rgba = np.asarray(img).astype(np.float32) / 255.0
    rgb, alpha = rgba[..., :3], rgba[..., 3]
    if alpha.min() < 0.99:  # transparent background available
        mask = alpha > 0.5
    else:  # opaque image: treat near-white pixels as background
        mask = rgb.min(axis=-1) < 0.95
    on_white = rgb * alpha[..., None] + (1.0 - alpha[..., None])
    gray = 0.299 * on_white[..., 0] + 0.587 * on_white[..., 1] + 0.114 * on_white[..., 2]  # no BLAS call
    return gray, mask


def silhouette_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(a, b).sum() / union)


def compare_images(render_path: str | Path, target_path: str | Path) -> dict:
    with Image.open(render_path) as r:
        size = r.size
    g_r, m_r = _load(render_path)
    g_t, m_t = _load(target_path, size=size)
    iou = silhouette_iou(m_r, m_t)
    ssim = float(structural_similarity(g_r, g_t, data_range=1.0))
    score = 0.5 * iou + 0.5 * max(ssim, 0.0)
    return {"iou": round(iou, 4), "ssim": round(ssim, 4), "score": round(score, 4)}
