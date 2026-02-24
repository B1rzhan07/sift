
# SIFT-like from scratch (simple + well-commented)

## What you need to submit
- A presentation about SIFT (what it is + how it works).
- A code package that implements the method **without advanced CV libraries**.

This project provides BOTH:
- `run_demo.py` creates multiple output examples from **one** input image.
- `sift_simple.py` contains a clean, heavily-commented SIFT-like implementation.

## Installation
```bash
pip install numpy pillow matplotlib
```

## Run
1) Put your own `input.png` next to `run_demo.py` (optional).
   - If you don't provide one, the script auto-creates a simple demo input.
2) Run:
```bash
python run_demo.py
```

## What it outputs
All results go into `outputs/`:

- `input_used.png` — the one input image used
- `variants/` — automatically generated versions of the same image:
  - rotated, scaled_down, darker, noisy, occluded
- `*_keypoints.png` — keypoints drawn on each image
- `*_matches.png` — matches between original and each variant
  - inliers are drawn green (RANSAC kept them)
  - outliers are red
- `summary.txt` — counts of matches/inliers per variant

## How to explain in your presentation (simple)
SIFT pipeline:
1) Build blurred images at multiple scales (Gaussian pyramid)
2) Subtract neighbor scales (DoG)
3) Find extrema in 3D (x, y, scale) => keypoints
4) Assign dominant orientation using gradient histogram
5) Build descriptor:
   - 4x4 cells
   - 8 orientation bins each
   - 4*4*8 = 128 numbers
6) Match descriptors with L2 distance + ratio test
7) Verify geometry with RANSAC (affine)

## Notes
This is a simplified, educational implementation. It follows the main ideas of Lowe’s paper but is optimized for readability and presentation, not maximum accuracy.
