
"""
sift_simple.py — SIMPLE SIFT-LIKE (from scratch) with VERY CLEAR COMMENTS

This version is optimized enough to run a demo quickly, while still being easy to explain.

No advanced CV libs:
- ✅ numpy
- ✅ Pillow (I/O + drawing)

We implement:
- Gaussian blur (separable convolution)
- Gaussian pyramid + DoG pyramid
- Keypoint detection (vectorized extrema in scale-space)
- Orientation assignment
- 128-D descriptor
- Matching + ratio test
- RANSAC affine verification

This is educational (not a perfect clone of OpenCV SIFT).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Optional
import math
import random
import numpy as np
from PIL import Image, ImageDraw


# -------------------------
# Data structure
# -------------------------

@dataclass
class Keypoint:
    """
    A SIFT keypoint.
    x,y          : position in pixels
    octave       : pyramid octave (0 = original size, 1 = half size, ...)
    scale_index  : blur level within octave
    sigma        : approximate blur sigma
    response     : strength (bigger => more stable)
    angle        : orientation (radians), assigned later
    """
    x: float
    y: float
    octave: int
    scale_index: int
    sigma: float
    response: float
    angle: float = 0.0


# -------------------------
# Image utilities
# -------------------------

def pil_to_gray_np(img: Image.Image) -> np.ndarray:
    """PIL -> grayscale numpy float32 in [0,1]."""
    if img.mode != "L":
        img = img.convert("L")
    return (np.asarray(img).astype(np.float32) / 255.0)


def gray_np_to_pil(arr: np.ndarray) -> Image.Image:
    """grayscale numpy [0,1] -> PIL image."""
    a = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(a, mode="L")


# -------------------------
# Gaussian blur (separable)
# -------------------------

def gaussian_kernel1d(sigma: float, radius: Optional[int] = None) -> np.ndarray:
    """
    1D Gaussian kernel.
    radius default = ceil(3*sigma) (covers ~99% of Gaussian mass).
    """
    if sigma <= 0:
        return np.array([1.0], dtype=np.float32)
    if radius is None:
        radius = int(math.ceil(3.0 * sigma))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-(x * x) / (2.0 * sigma * sigma))
    k /= k.sum()
    return k.astype(np.float32)


def convolve1d_reflect(img: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    """
    1D convolution along axis with reflect padding.
    This is fast enough (loops only over rows or columns, not pixels).
    """
    r = len(kernel) // 2
    if r == 0:
        return img.copy()

    if axis == 0:
        padded = np.pad(img, ((r, r), (0, 0)), mode="reflect")
        out = np.empty_like(img, dtype=np.float32)
        for y in range(img.shape[0]):
            window = padded[y:y + 2 * r + 1, :]
            out[y, :] = (window * kernel[:, None]).sum(axis=0)
    else:
        padded = np.pad(img, ((0, 0), (r, r)), mode="reflect")
        out = np.empty_like(img, dtype=np.float32)
        for x in range(img.shape[1]):
            window = padded[:, x:x + 2 * r + 1]
            out[:, x] = (window * kernel[None, :]).sum(axis=1)

    return out


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """
    Gaussian blur = convolve in X then in Y (separable).
    """
    k = gaussian_kernel1d(sigma)
    tmp = convolve1d_reflect(img, k, axis=1)
    return convolve1d_reflect(tmp, k, axis=0)


def downsample_by2(img: np.ndarray) -> np.ndarray:
    """
    Downsample by factor 2 using 2x2 average.
    Used to build the next octave.
    """
    h, w = img.shape
    h2, w2 = h // 2, w // 2
    img = img[:h2 * 2, :w2 * 2]
    return ((img[0::2, 0::2] + img[1::2, 0::2] + img[0::2, 1::2] + img[1::2, 1::2]) * 0.25).astype(np.float32)


# -------------------------
# Pyramid construction
# -------------------------

def build_gaussian_pyramid(
    base: np.ndarray,
    num_octaves: int = 3,
    scales_per_octave: int = 5,
    sigma0: float = 1.6,
) -> Tuple[List[List[np.ndarray]], List[float]]:
    """
    Gaussian pyramid:
      - num_octaves octaves
      - each octave has scales_per_octave blurred images

    Returns:
      gauss_pyr : list[octave][scale] -> image
      sigmas    : sigma values for each scale inside an octave (relative)
    """
    # SIFT uses k = 2^(1/s) where s is number of intervals.
    # We keep "extra" scales, so DoG has enough images.
    k = 2 ** (1.0 / (scales_per_octave - 3))
    sigmas = [sigma0 * (k ** i) for i in range(scales_per_octave)]

    pyr: List[List[np.ndarray]] = []
    current = base
    for o in range(num_octaves):
        octave_imgs = [gaussian_blur(current, s) for s in sigmas]
        pyr.append(octave_imgs)
        # next octave base image: downsample from a mid-scale level (stable)
        current = downsample_by2(octave_imgs[scales_per_octave - 3])
    return pyr, sigmas


def build_dog_pyramid(gauss_pyr: List[List[np.ndarray]]) -> List[List[np.ndarray]]:
    """DoG pyramid: DoG = G(s+1) - G(s)."""
    out: List[List[np.ndarray]] = []
    for octave in gauss_pyr:
        out.append([(octave[i + 1] - octave[i]).astype(np.float32) for i in range(len(octave) - 1)])
    return out


# -------------------------
# Vectorized extrema detection helpers
# -------------------------

def max3x3(I: np.ndarray) -> np.ndarray:
    """Maximum over 3x3 neighborhood (including center), vectorized."""
    P = np.pad(I, ((1, 1), (1, 1)), mode="edge")
    neigh = [
        P[0:-2, 0:-2], P[0:-2, 1:-1], P[0:-2, 2:],
        P[1:-1, 0:-2], P[1:-1, 1:-1], P[1:-1, 2:],
        P[2:  , 0:-2], P[2:  , 1:-1], P[2:  , 2:],
    ]
    return np.maximum.reduce(neigh)


def min3x3(I: np.ndarray) -> np.ndarray:
    """Minimum over 3x3 neighborhood (including center), vectorized."""
    P = np.pad(I, ((1, 1), (1, 1)), mode="edge")
    neigh = [
        P[0:-2, 0:-2], P[0:-2, 1:-1], P[0:-2, 2:],
        P[1:-1, 0:-2], P[1:-1, 1:-1], P[1:-1, 2:],
        P[2:  , 0:-2], P[2:  , 1:-1], P[2:  , 2:],
    ]
    return np.minimum.reduce(neigh)


def max8_neighbors(I: np.ndarray) -> np.ndarray:
    """Max over the 8 neighbors (EXCLUDES center)."""
    P = np.pad(I, ((1, 1), (1, 1)), mode="edge")
    neigh = [
        P[0:-2, 0:-2], P[0:-2, 1:-1], P[0:-2, 2:],
        P[1:-1, 0:-2],                 P[1:-1, 2:],
        P[2:  , 0:-2], P[2:  , 1:-1], P[2:  , 2:],
    ]
    return np.maximum.reduce(neigh)


def min8_neighbors(I: np.ndarray) -> np.ndarray:
    """Min over the 8 neighbors (EXCLUDES center)."""
    P = np.pad(I, ((1, 1), (1, 1)), mode="edge")
    neigh = [
        P[0:-2, 0:-2], P[0:-2, 1:-1], P[0:-2, 2:],
        P[1:-1, 0:-2],                 P[1:-1, 2:],
        P[2:  , 0:-2], P[2:  , 1:-1], P[2:  , 2:],
    ]
    return np.minimum.reduce(neigh)


# -------------------------
# Keypoint detection
# -------------------------

def detect_keypoints(
    dog_pyr: List[List[np.ndarray]],
    sigmas: List[float],
    contrast_thresh: float = 0.03,
    edge_thresh: float = 10.0,
    max_keypoints: int = 600,
) -> List[Keypoint]:
    """
    Detect keypoints as DoG extrema in (x,y,scale), with:
    - contrast threshold (remove weak points)
    - edge threshold (remove edge-like unstable points)
    - keep top max_keypoints for speed
    """
    kps: List[Keypoint] = []
    for o, dogs in enumerate(dog_pyr):
        # We need prev/next scale, so skip first and last DoG images
        for s in range(1, len(dogs) - 1):
            prev, cur, nxt = dogs[s - 1], dogs[s], dogs[s + 1]

            # 1) Contrast threshold
            strong = np.abs(cur) >= contrast_thresh

            # 2) 3D extrema test (strict):
            #    cur is a maximum if it is greater than:
            #      - all 3x3 neighbors in prev scale
            #      - all 8 neighbors in the same scale
            #      - all 3x3 neighbors in next scale
            max_prev = max3x3(prev)
            max_cur8 = max8_neighbors(cur)
            max_next = max3x3(nxt)
            is_max = cur > np.maximum.reduce([max_prev, max_cur8, max_next])

            min_prev = min3x3(prev)
            min_cur8 = min8_neighbors(cur)
            min_next = min3x3(nxt)
            is_min = cur < np.minimum.reduce([min_prev, min_cur8, min_next])

            extrema = strong & (is_max | is_min)

            # 3) Remove borders (safe for later descriptor windows)
            extrema[:2, :] = False
            extrema[-2:, :] = False
            extrema[:, :2] = False
            extrema[:, -2:] = False

            # 4) Edge response filter (Hessian)
            #    Approx second derivatives
            dxx = cur[:, 2:] + cur[:, :-2] - 2 * cur[:, 1:-1]
            dyy = cur[2:, :] + cur[:-2, :] - 2 * cur[1:-1, :]
            # Match shapes by cropping to inner region
            dyy = dyy[:, 1:-1]
            dxx = dxx[1:-1, :]
            # cross derivative (inner region)
            dxy = (cur[2:, 2:] - cur[2:, :-2] - cur[:-2, 2:] + cur[:-2, :-2]) * 0.25

            tr = dxx + dyy
            det = dxx * dyy - dxy * dxy

            r = edge_thresh
            # SIFT edge test: (tr^2 / det) < ((r+1)^2 / r)
            ratio = (tr * tr) / (det + 1e-12)
            edge_ok = (det > 1e-12) & (ratio < ((r + 1) ** 2 / r))

            # Align edge_ok to full image size (it corresponds to pixels [1:-1, 1:-1])
            edge_mask = np.zeros_like(cur, dtype=bool)
            edge_mask[1:-1, 1:-1] = edge_ok

            final = extrema & edge_mask

            ys, xs = np.where(final)
            # Build keypoints list
            # sigma: base sigma scaled by octave and scale
            sigma = sigmas[s] * (2 ** o)
            for (y, x) in zip(ys.tolist(), xs.tolist()):
                kps.append(Keypoint(x=float(x), y=float(y), octave=o, scale_index=s, sigma=float(sigma), response=float(abs(cur[y, x]))))

    # Keep strongest
    kps.sort(key=lambda k: k.response, reverse=True)
    return kps[:max_keypoints]


# -------------------------
# Gradients (vectorized Sobel)
# -------------------------

def sobel_gradients(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute Sobel gradients (vectorized).

    Returns:
      mag : gradient magnitude
      ang : gradient angle in radians (-pi..pi)
    """
    P = np.pad(img, ((1, 1), (1, 1)), mode="reflect")

    # Sobel X and Y (scaled)
    gx = (
        -1 * P[0:-2, 0:-2] + 1 * P[0:-2, 2:] +
        -2 * P[1:-1, 0:-2] + 2 * P[1:-1, 2:] +
        -1 * P[2:  , 0:-2] + 1 * P[2:  , 2:]
    ) / 8.0

    gy = (
        -1 * P[0:-2, 0:-2] + -2 * P[0:-2, 1:-1] + -1 * P[0:-2, 2:] +
         1 * P[2:  , 0:-2] +  2 * P[2:  , 1:-1] +  1 * P[2:  , 2:]
    ) / 8.0

    mag = np.sqrt(gx * gx + gy * gy).astype(np.float32)
    ang = np.arctan2(gy, gx).astype(np.float32)
    return mag, ang


# -------------------------
# Orientation assignment
# -------------------------

def assign_orientations(
    gauss_pyr: List[List[np.ndarray]],
    keypoints: List[Keypoint],
    num_bins: int = 36,
) -> List[Keypoint]:
    """
    For each keypoint, compute dominant orientation using a histogram of gradient directions.
    This makes features rotation invariant.

    We also CACHE gradients per (octave, scale) so we do not recompute them many times.
    """
    out: List[Keypoint] = []
    grad_cache = {}

    for kp in keypoints:
        key = (kp.octave, kp.scale_index)
        if key not in grad_cache:
            img = gauss_pyr[kp.octave][kp.scale_index]
            grad_cache[key] = sobel_gradients(img)
        mag, ang = grad_cache[key]

        # neighborhood radius: ~3*sigma (scaled to octave)
        radius = int(round(3.0 * kp.sigma / (2 ** kp.octave)))
        radius = max(radius, 3)

        x0, y0 = int(round(kp.x)), int(round(kp.y))
        h, w = mag.shape
        if x0 - radius < 1 or x0 + radius >= w - 1 or y0 - radius < 1 or y0 + radius >= h - 1:
            continue

        # Gaussian weight window (for stability)
        weight_sigma = 1.5 * (kp.sigma / (2 ** kp.octave))
        # create simple 2D gaussian weights using formula
        ys = np.arange(-radius, radius + 1, dtype=np.float32)
        xs = np.arange(-radius, radius + 1, dtype=np.float32)
        XX, YY = np.meshgrid(xs, ys)
        W = np.exp(-(XX*XX + YY*YY) / (2 * weight_sigma * weight_sigma)).astype(np.float32)

        patch_mag = mag[y0 - radius:y0 + radius + 1, x0 - radius:x0 + radius + 1]
        patch_ang = ang[y0 - radius:y0 + radius + 1, x0 - radius:x0 + radius + 1]

        # map angles to [0, 2pi)
        A = patch_ang.copy()
        A[A < 0] += 2 * math.pi

        # histogram bins
        bin_idx = np.floor((A / (2 * math.pi)) * num_bins).astype(np.int32) % num_bins
        hist = np.zeros(num_bins, dtype=np.float32)

        # accumulate with weights
        for b in range(num_bins):
            hist[b] = float((patch_mag * W * (bin_idx == b)).sum())

        best = int(hist.argmax())
        angle = (best / num_bins) * (2 * math.pi)

        kp2 = Keypoint(**{**kp.__dict__})
        kp2.angle = float(angle)
        out.append(kp2)

    return out


# -------------------------
# Descriptor (128D)
# -------------------------

def build_descriptor_for_keypoint(
    img: np.ndarray,
    kp: Keypoint,
    mag: np.ndarray,
    ang: np.ndarray,
    cell_grid: int = 4,
    bins: int = 8,
    window_size: int = 16,
) -> Optional[np.ndarray]:
    """
    Build a SIFT-like descriptor:

    - Take window_size x window_size samples around the keypoint.
    - Rotate sample coordinates so descriptor is aligned to kp.angle.
    - Split window into 4x4 cells.
    - In each cell, build an 8-bin orientation histogram.
    - Concatenate -> 128 numbers.
    - Normalize -> illumination robustness.
    """
    x0, y0 = float(kp.x), float(kp.y)
    h, w = img.shape
    half = window_size / 2.0

    if x0 - half < 2 or x0 + half >= w - 2 or y0 - half < 2 or y0 + half >= h - 2:
        return None

    hist = np.zeros((cell_grid, cell_grid, bins), dtype=np.float32)

    cos_t = math.cos(kp.angle)
    sin_t = math.sin(kp.angle)

    # Gaussian weighting inside descriptor window
    weight_sigma = 0.5 * window_size

    for yy in range(window_size):
        for xx in range(window_size):
            dx = (xx - half + 0.5)
            dy = (yy - half + 0.5)

            # Rotate coordinates
            rx =  cos_t * dx + sin_t * dy
            ry = -sin_t * dx + cos_t * dy

            ix = int(round(x0 + rx))
            iy = int(round(y0 + ry))

            m = float(mag[iy, ix])
            a = float(ang[iy, ix]) - kp.angle

            # wrap angle to [0, 2pi)
            if a < 0:
                a += 2 * math.pi
            if a >= 2 * math.pi:
                a -= 2 * math.pi

            weight = math.exp(-(dx*dx + dy*dy) / (2 * weight_sigma * weight_sigma))
            m *= weight

            cx = min(max(int((xx / window_size) * cell_grid), 0), cell_grid - 1)
            cy = min(max(int((yy / window_size) * cell_grid), 0), cell_grid - 1)
            b = int((a / (2 * math.pi)) * bins) % bins
            hist[cy, cx, b] += m

    desc = hist.reshape(-1)  # 128D
    # normalize to unit length
    desc /= float(np.linalg.norm(desc) + 1e-12)
    # clamp and renormalize (SIFT trick)
    desc = np.clip(desc, 0.0, 0.2)
    desc /= float(np.linalg.norm(desc) + 1e-12)
    return desc.astype(np.float32)


def compute_descriptors(
    gauss_pyr: List[List[np.ndarray]],
    keypoints: List[Keypoint],
) -> Tuple[List[Keypoint], np.ndarray]:
    """
    Build descriptors for all keypoints.

    We cache gradients per pyramid level to avoid recomputation.
    """
    grad_cache = {}
    out_kps: List[Keypoint] = []
    out_desc: List[np.ndarray] = []

    for kp in keypoints:
        key = (kp.octave, kp.scale_index)
        if key not in grad_cache:
            img = gauss_pyr[kp.octave][kp.scale_index]
            grad_cache[key] = sobel_gradients(img)

        img = gauss_pyr[kp.octave][kp.scale_index]
        mag, ang = grad_cache[key]
        d = build_descriptor_for_keypoint(img, kp, mag, ang)
        if d is None:
            continue
        out_kps.append(kp)
        out_desc.append(d)

    if not out_desc:
        return [], np.zeros((0, 128), dtype=np.float32)
    return out_kps, np.stack(out_desc, axis=0)


# -------------------------
# Matching (ratio test)
# -------------------------

def match_descriptors(descA: np.ndarray, descB: np.ndarray, ratio: float = 0.75) -> List[Tuple[int, int, float]]:
    """
    Lowe ratio test:
      accept match if best_dist < ratio * second_best_dist
    """
    if len(descA) == 0 or len(descB) == 0:
        return []

    A2 = (descA * descA).sum(axis=1, keepdims=True)
    B2 = (descB * descB).sum(axis=1, keepdims=True).T
    D2 = A2 + B2 - 2.0 * (descA @ descB.T)
    D2 = np.maximum(D2, 0.0)
    D = np.sqrt(D2)

    matches = []
    for i in range(D.shape[0]):
        row = D[i]
        j1 = int(np.argmin(row))
        best = float(row[j1])
        row2 = row.copy()
        row2[j1] = 1e9
        j2 = int(np.argmin(row2))
        second = float(row2[j2])
        if best < ratio * second:
            matches.append((i, j1, best))

    matches.sort(key=lambda t: t[2])
    return matches


# -------------------------
# RANSAC affine verification
# -------------------------

def affine_from_3pts(src: np.ndarray, dst: np.ndarray) -> Optional[np.ndarray]:
    """
    Compute affine 2x3 matrix from 3 point matches.
    """
    if src.shape != (3, 2) or dst.shape != (3, 2):
        return None
    X = []
    Y = []
    for (x, y), (u, v) in zip(src, dst):
        X.append([x, y, 1, 0, 0, 0])
        X.append([0, 0, 0, x, y, 1])
        Y.append(u)
        Y.append(v)
    X = np.array(X, dtype=np.float32)
    Y = np.array(Y, dtype=np.float32)
    try:
        p, *_ = np.linalg.lstsq(X, Y, rcond=None)
    except np.linalg.LinAlgError:
        return None
    return np.array([[p[0], p[1], p[2]], [p[3], p[4], p[5]]], dtype=np.float32)


def apply_affine(A: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply affine matrix to Nx2 points."""
    ones = np.ones((pts.shape[0], 1), dtype=np.float32)
    P = np.concatenate([pts.astype(np.float32), ones], axis=1)
    return (A @ P.T).T.astype(np.float32)


def ransac_affine(
    ptsA: np.ndarray,
    ptsB: np.ndarray,
    max_iters: int = 300,
    inlier_thresh: float = 5.0,
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """
    RANSAC:
      - sample 3 matches -> affine
      - count inliers (reprojection error < threshold)
      - keep best
      - refit with all inliers
    """
    n = ptsA.shape[0]
    if n < 3:
        return None, np.zeros((n,), dtype=bool)

    best_inliers = np.zeros((n,), dtype=bool)
    best_A = None
    best_count = 0

    idxs = list(range(n))
    for _ in range(max_iters):
        sample = random.sample(idxs, 3)
        A = affine_from_3pts(ptsA[sample], ptsB[sample])
        if A is None:
            continue
        proj = apply_affine(A, ptsA)
        err = np.linalg.norm(proj - ptsB, axis=1)
        inliers = err < inlier_thresh
        c = int(inliers.sum())
        if c > best_count:
            best_count = c
            best_inliers = inliers
            best_A = A

    if best_A is None or best_count < 3:
        return best_A, best_inliers

    # refit with all inliers
    src = ptsA[best_inliers]
    dst = ptsB[best_inliers]
    X = []
    Y = []
    for (x, y), (u, v) in zip(src, dst):
        X.append([x, y, 1, 0, 0, 0])
        X.append([0, 0, 0, x, y, 1])
        Y.append(u)
        Y.append(v)
    X = np.array(X, dtype=np.float32)
    Y = np.array(Y, dtype=np.float32)
    p, *_ = np.linalg.lstsq(X, Y, rcond=None)
    best_A = np.array([[p[0], p[1], p[2]], [p[3], p[4], p[5]]], dtype=np.float32)
    return best_A, best_inliers


# -------------------------
# Full pipeline function
# -------------------------

def sift_like_features(
    img_gray: np.ndarray,
    num_octaves: int = 3,
    scales_per_octave: int = 5,
    contrast_thresh: float = 0.03,
    edge_thresh: float = 10.0,
    max_keypoints: int = 600,
) -> Tuple[List[Keypoint], np.ndarray]:
    """
    Full SIFT-like pipeline.

    Returns:
      keypoints  : list of Keypoint
      descriptors: Nx128 array
    """
    gauss_pyr, sigmas = build_gaussian_pyramid(img_gray, num_octaves=num_octaves, scales_per_octave=scales_per_octave)
    dog_pyr = build_dog_pyramid(gauss_pyr)
    kps = detect_keypoints(dog_pyr, sigmas, contrast_thresh=contrast_thresh, edge_thresh=edge_thresh, max_keypoints=max_keypoints)
    kps = assign_orientations(gauss_pyr, kps)
    kps, desc = compute_descriptors(gauss_pyr, kps)
    return kps, desc


# -------------------------
# Visualization
# -------------------------

def draw_keypoints_on_image(img: Image.Image, keypoints: List[Keypoint], color=(255, 0, 0)) -> Image.Image:
    """Draw small circles for keypoints."""
    vis = img.convert("RGB")
    dr = ImageDraw.Draw(vis)
    for kp in keypoints:
        x, y = kp.x, kp.y
        r = 2
        dr.ellipse((x - r, y - r, x + r, y + r), outline=color, width=1)
    return vis


def draw_matches_image(
    imgA: Image.Image,
    kpsA: List[Keypoint],
    imgB: Image.Image,
    kpsB: List[Keypoint],
    matches: List[Tuple[int, int, float]],
    inliers_mask: Optional[np.ndarray] = None,
    max_draw: int = 60,
) -> Image.Image:
    """
    Side-by-side match visualization.
    - If inliers_mask provided: green=inlier, red=outlier
    - Else: blue lines
    """
    imgA = imgA.convert("RGB")
    imgB = imgB.convert("RGB")
    wA, hA = imgA.size
    wB, hB = imgB.size
    H = max(hA, hB)
    canvas = Image.new("RGB", (wA + wB, H), (255, 255, 255))
    canvas.paste(imgA, (0, 0))
    canvas.paste(imgB, (wA, 0))

    dr = ImageDraw.Draw(canvas)
    ms = matches[:max_draw]
    for idx, (iA, iB, dist) in enumerate(ms):
        x1, y1 = kpsA[iA].x, kpsA[iA].y
        x2, y2 = kpsB[iB].x + wA, kpsB[iB].y

        if inliers_mask is None:
            col = (0, 0, 255)
        else:
            col = (0, 200, 0) if bool(inliers_mask[idx]) else (220, 0, 0)

        dr.line((x1, y1, x2, y2), fill=col, width=1)
        dr.ellipse((x1 - 2, y1 - 2, x1 + 2, y1 + 2), outline=col, width=1)
        dr.ellipse((x2 - 2, y2 - 2, x2 + 2, y2 + 2), outline=col, width=1)

    return canvas
