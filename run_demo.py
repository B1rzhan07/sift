
"""
run_demo.py (v2)

ONE input image: input.png
This script auto-generates variants and saves ALL outputs into outputs/.

Outputs are easy to show in a presentation:
- keypoints overlays
- matches (with inliers/outliers)

Libraries used:
- numpy, pillow
No OpenCV / scikit-image.
"""
from __future__ import annotations

import os
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

from sift_simple import (
    pil_to_gray_np,
    sift_like_features,
    match_descriptors,
    ransac_affine,
    draw_keypoints_on_image,
    draw_matches_image,
)

OUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")


def ensure_out_dir() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "variants"), exist_ok=True)


def make_default_input(path: str) -> None:
    """
    Create a simple synthetic image with corners + patterns (good for keypoints).
    """
    img = Image.new("RGB", (360, 260), (245, 245, 245))
    d = ImageDraw.Draw(img)

    d.rectangle((35, 35, 325, 225), outline=(0, 0, 0), width=4)
    d.rectangle((70, 70, 165, 165), outline=(20, 20, 20), width=3)
    d.ellipse((205, 80, 290, 165), outline=(20, 20, 20), width=3)

    d.line((70, 200, 165, 175), fill=(0, 0, 0), width=3)
    d.line((205, 175, 290, 200), fill=(0, 0, 0), width=3)

    # dot pattern
    for yy in range(95, 145, 10):
        for xx in range(90, 145, 10):
            d.ellipse((xx-2, yy-2, xx+2, yy+2), fill=(0, 0, 0))

    # simple "E" shape strokes
    d.line((215, 195, 215, 220), fill=(0, 0, 0), width=5)
    d.line((215, 195, 235, 195), fill=(0, 0, 0), width=5)
    d.line((215, 207, 232, 207), fill=(0, 0, 0), width=5)
    d.line((215, 220, 235, 220), fill=(0, 0, 0), width=5)

    # Extra grid pattern to create more stable keypoints
    for x in range(45, 320, 25):
        d.line((x, 45, x, 225), fill=(180, 180, 180), width=1)
    for y in range(45, 225, 25):
        d.line((45, y, 325, y), fill=(180, 180, 180), width=1)

    # Random-looking corner marks
    d.line((55, 55, 75, 55), fill=(0, 0, 0), width=3)
    d.line((55, 55, 55, 75), fill=(0, 0, 0), width=3)
    d.line((305, 205, 325, 205), fill=(0, 0, 0), width=3)
    d.line((325, 205, 325, 225), fill=(0, 0, 0), width=3)

    img.save(path)


def add_noise(img: Image.Image, sigma: float = 18.0) -> Image.Image:
    """Add Gaussian noise."""
    arr = np.asarray(img).astype(np.float32)
    noise = np.random.normal(0.0, sigma, size=arr.shape).astype(np.float32)
    out = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def scale_down(img: Image.Image, factor: float = 0.72) -> Image.Image:
    """Scale down and paste on same-size canvas (scale change)."""
    w, h = img.size
    nw, nh = int(w * factor), int(h * factor)
    small = img.resize((nw, nh), resample=Image.BICUBIC)
    canvas = Image.new("RGB", (w, h), (245, 245, 245))
    canvas.paste(small, ((w - nw)//2, (h - nh)//2))
    return canvas


def rotate(img: Image.Image, degrees: float = 15.0) -> Image.Image:
    """Rotate image (rotation change)."""
    return img.rotate(degrees, resample=Image.BICUBIC, expand=False, fillcolor=(245, 245, 245))


def darken(img: Image.Image, factor: float = 0.55) -> Image.Image:
    """Brightness change (illumination)."""
    return ImageEnhance.Brightness(img).enhance(factor)


def occlude(img: Image.Image) -> Image.Image:
    """Draw a rectangle to hide part of the object (occlusion)."""
    out = img.copy()
    d = ImageDraw.Draw(out)
    w, h = out.size
    d.rectangle((w*0.55, h*0.45, w*0.95, h*0.85), fill=(245, 245, 245))
    d.rectangle((w*0.55, h*0.45, w*0.95, h*0.85), outline=(120, 120, 120), width=2)
    return out


def main():
    ensure_out_dir()
    root = os.path.dirname(__file__)
    input_path = os.path.join(root, "input.png")

    # 1) Load ONE input image (or create it)
    if not os.path.exists(input_path):
        print("input.png not found -> creating demo input.")
        make_default_input(input_path)

    img0 = Image.open(input_path).convert("RGB")

    # Resize for speed (optional). Keep it small so demo runs fast.
    if img0.size[0] > 320:
        scale = 320 / img0.size[0]
        img0 = img0.resize((320, int(img0.size[1]*scale)), resample=Image.BICUBIC)

    img0.save(os.path.join(OUT_DIR, "input_used.png"))

    # 2) Variants
    variants = {
        "rotated": rotate(img0, 15.0),
        "scaled_down": scale_down(img0, 0.72),
        "darker": darken(img0, 0.55),
        "noisy": add_noise(img0, sigma=18.0),
        "occluded": occlude(img0),
    }
    for name, im in variants.items():
        im.save(os.path.join(OUT_DIR, "variants", f"{name}.png"))

    # 3) Features for original
    kps0, desc0 = sift_like_features(
        pil_to_gray_np(img0),
        num_octaves=3,
        scales_per_octave=5,
        contrast_thresh=0.02,
        edge_thresh=10.0,
        max_keypoints=900,
    )
    draw_keypoints_on_image(img0, kps0).save(os.path.join(OUT_DIR, "input_keypoints.png"))
    print(f"Original keypoints: {len(kps0)}")

    summary = []
    # 4) For each variant: features + match + RANSAC + save
    for name, im in variants.items():
        kps, desc = sift_like_features(
            pil_to_gray_np(im),
            num_octaves=3,
            scales_per_octave=5,
            contrast_thresh=0.02,
            edge_thresh=10.0,
            max_keypoints=900,
        )
        draw_keypoints_on_image(im, kps).save(os.path.join(OUT_DIR, f"{name}_keypoints.png"))

        matches = match_descriptors(desc0, desc, ratio=0.75)

        if len(matches) >= 3:
            ptsA = np.array([[kps0[iA].x, kps0[iA].y] for (iA, iB, dist) in matches], dtype=np.float32)
            ptsB = np.array([[kps[iB].x,  kps[iB].y]  for (iA, iB, dist) in matches], dtype=np.float32)
            A, inliers = ransac_affine(ptsA, ptsB, max_iters=300, inlier_thresh=5.0)
        else:
            A, inliers = None, np.zeros((len(matches),), dtype=bool)

        inlier_count = int(inliers.sum())
        summary.append(f"{name}: matches={len(matches)}, inliers={inlier_count}")

        # Draw matches (limit to keep readable)
        max_draw = 60
        inliers_draw = inliers[:min(len(matches), max_draw)] if len(matches) else None
        draw_matches_image(img0, kps0, im, kps, matches, inliers_mask=inliers_draw, max_draw=max_draw)\
            .save(os.path.join(OUT_DIR, f"{name}_matches.png"))

    with open(os.path.join(OUT_DIR, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("SIFT-like demo summary\n======================\n")
        f.write("\n".join(summary) + "\n")

    print("\n".join(summary))
    print(f"\nDone. Open outputs/: {OUT_DIR}")


if __name__ == "__main__":
    main()
