# Stereo Vision and 3D Reconstruction

Two photos taken side by side are enough to measure depth, the same way our eyes do it. This project covers the whole path: calibrating the cameras, matching points between the photos, and building a colored 3D point cloud.

![A photo of a motorcycle and the depth map made from it. Brighter means closer.](docs/images/results/motorcycle.jpg)

*Left: one of the two input photos. Right: the depth found by this code. Brighter is closer. Photo from the [Middlebury Stereo Dataset](https://vision.middlebury.edu/stereo/).*

## Results

Average over the 15 Middlebury training scenes at quarter size, compared with their exact measured depth. Run on a Mac with 4 threads. The result for each scene is in [results/middlebury.json](results/middlebury.json).

| | First version | Now |
|---|---|---|
| Pixels with a depth value | 68.7% | **99.4%** |
| 3D points per scene | 221,000 | **316,000** |
| Typical (median) error | 0.36 px, on the 69% it could match | **0.43 px, on every pixel** |
| Speed | 33 frames per second | **63 frames per second** |

**Where it struggles:** 23% of pixels are still off by more than 2 pixels. Most are in areas only one camera can see, on plain walls, or where the light differs between the photos. Three of the 15 scenes have a typical error above half a pixel.

A small PyTorch network was also tested to correct these areas. It was trained on 3,600 generated scenes. Halfway through training, the share of bad pixels on real photos had only moved from 22.8% to 22.7%, so it was stopped and is not included.

## Run it

```bash
pip install -r requirements.txt
python -m src.assignment_4.reconstruction_3d left.png right.png calib.txt --out output
```

This saves `cloud.ply` (for MeshLab or Blender), `cloud.html` (a 3D view you can turn in the browser) and `disparity.png`. The two photos must already be rectified, and `calib.txt` uses the Middlebury format.

To repeat the measurements, follow the notes at the top of [benchmarks/middlebury.py](benchmarks/middlebury.py).

## What is inside

| Folder | Topic | What it does |
|---|---|---|
| `src/assignment_1` | Calibration | Finds the camera matrix with OpenCV, and again with a direct solution using SVD |
| `src/assignment_2` | Epipolar geometry | Matches SIFT points and shows where a clicked point must lie in the other photo |
| `src/assignment_3` | Dense matching | Matches every pixel with StereoBM |
| `src/assignment_4` | 3D reconstruction | StereoSGBM in both directions, gap filling, and the point cloud |
| `VP-*.py` | Original notebooks | The code as handed in, written for Google Colab |

How the final step works:

1. **Match in both directions.** Left to right, then right to left. A match is trusted only if both agree within one pixel.
2. **Fill the gaps.** A filter spreads trusted values into the gaps and stops at edges in the photo.
3. **Build the points.** Depth is `baseline × focal length ÷ disparity`. Each point keeps its color from the photo.

## Tests

```bash
python -m pytest
```

The tests build small scenes with a known depth, so they need no download.

## Background

This began as four assignments for a visual processing course (COMP-8510) at the University of Windsor. If you are taking this course, follow your school's academic integrity rules.
