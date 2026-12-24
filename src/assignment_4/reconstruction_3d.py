"""Assignment 4: turn a rectified stereo pair into a dense depth map and a 3D point cloud.

Steps:
1. Match the left and right images with StereoSGBM, in both directions.
2. Keep matches that agree in both directions.
3. Fill the gaps with a filter that follows the edges in the photo.
4. Turn disparity into colored 3D points.

Author: Shaurya Parshad
"""

import argparse
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

BLOCK_SIZE = 5


@dataclass
class Camera:
    """The numbers needed to turn disparity into depth."""

    focal: float
    cx: float
    cy: float
    baseline: float
    doffs: float = 0.0
    max_disparity: int = 128


def read_middlebury_calibration(path: Path) -> Camera:
    """Read the calib.txt that comes with Middlebury scenes."""
    lines = Path(path).read_text().splitlines()
    values = dict(line.strip().split("=", 1) for line in lines if "=" in line)
    matrix = [float(x) for x in re.findall(r"[-\d.eE]+", values["cam0"])]
    return Camera(
        focal=matrix[0],
        cx=matrix[2],
        cy=matrix[5],
        baseline=float(values["baseline"]),
        doffs=float(values["doffs"]),
        max_disparity=int(values["ndisp"]),
    )


def match(left: np.ndarray, right: np.ndarray, max_disparity: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return (dense disparity, mask of directly matched pixels).

    The mask is True where a match was found in both directions. Everywhere else the
    value was filled in from nearby matches.
    """
    disparities = int(np.ceil((max_disparity + 1) / 16) * 16)
    # Extra space on the left lets the matcher work right up to the image border.
    left_wide = cv2.copyMakeBorder(left, 0, 0, disparities, 0, cv2.BORDER_REPLICATE)
    right_wide = cv2.copyMakeBorder(right, 0, 0, disparities, 0, cv2.BORDER_REPLICATE)
    area = 3 * BLOCK_SIZE**2
    matcher = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=disparities,
        blockSize=BLOCK_SIZE,
        P1=8 * area,
        P2=32 * area,
        preFilterCap=63,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    reverse = cv2.ximgproc.createRightMatcher(matcher)
    left_gray = cv2.cvtColor(left_wide, cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right_wide, cv2.COLOR_BGR2GRAY)
    forward = matcher.compute(left_gray, right_gray)
    backward = reverse.compute(right_gray, left_gray)

    smooth = cv2.ximgproc.createDisparityWLSFilter(matcher)
    smooth.setLambda(8000)
    smooth.setSigmaColor(1.2)
    filled = smooth.filter(forward, left_wide, disparity_map_right=backward).astype(np.float32) / 16

    raw = forward.astype(np.float32) / 16
    other = -backward.astype(np.float32) / 16
    columns = np.arange(raw.shape[1])[None, :] - np.rint(raw).astype(int)
    seen = (columns >= 0) & (raw > 0)
    returned = np.take_along_axis(other, np.clip(columns, 0, raw.shape[1] - 1), axis=1)
    agrees = seen & (np.abs(returned - raw) <= 1)

    dense = np.where(agrees, raw, filled)[:, disparities:]
    return np.clip(dense, 0, max_disparity).astype(np.float32), agrees[:, disparities:]


def to_points(
    disparity: np.ndarray, image: np.ndarray, camera: Camera, keep: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (points, colors). Points are in the same unit as the camera baseline."""
    mask = disparity + camera.doffs > 0.5
    if keep is not None:
        mask &= keep
    rows, columns = np.nonzero(mask)
    depth = camera.baseline * camera.focal / (disparity[mask] + camera.doffs)
    x = (columns - camera.cx) * depth / camera.focal
    y = (rows - camera.cy) * depth / camera.focal
    return np.stack([x, y, depth], axis=1).astype(np.float32), image[mask][:, ::-1]


def save_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    """Save a point cloud that MeshLab, CloudCompare and Blender can open."""
    header = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    kinds = [("xyz", "<f4", 3), ("rgb", "u1", 3)]
    rows = np.empty(len(points), dtype=kinds)
    rows["xyz"], rows["rgb"] = points, colors
    with open(path, "wb") as file:
        file.write(header.encode())
        file.write(rows.tobytes())


def save_viewer(path: Path, points: np.ndarray, colors: np.ndarray, limit: int = 100_000) -> None:
    """Save an interactive Plotly page with at most `limit` points."""
    import plotly.graph_objects as go

    if len(points) > limit:
        chosen = np.random.default_rng(0).choice(len(points), limit, replace=False)
        points, colors = points[chosen], colors[chosen]
    marker = {"size": 1.4, "color": [f"rgb({r},{g},{b})" for r, g, b in colors]}
    figure = go.Figure(go.Scatter3d(x=points[:, 0], y=points[:, 2], z=-points[:, 1], mode="markers", marker=marker))
    figure.update_layout(scene_aspectmode="data", margin={"l": 0, "r": 0, "t": 0, "b": 0})
    figure.write_html(str(path), include_plotlyjs="cdn")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a 3D point cloud from a rectified stereo pair.")
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("calibration", type=Path, help="calib.txt in Middlebury format")
    parser.add_argument("--out", type=Path, default=Path("output"))
    args = parser.parse_args()

    left, right = cv2.imread(str(args.left)), cv2.imread(str(args.right))
    if left is None or right is None:
        raise SystemExit("Could not read one of the images.")
    camera = read_middlebury_calibration(args.calibration)
    start = time.perf_counter()
    disparity, matched = match(left, right, camera.max_disparity)
    seconds = time.perf_counter() - start
    points, colors = to_points(disparity, left, camera)

    args.out.mkdir(parents=True, exist_ok=True)
    save_ply(args.out / "cloud.ply", points, colors)
    save_viewer(args.out / "cloud.html", points, colors)
    preview = cv2.applyColorMap(np.uint8(255 * disparity / camera.max_disparity), cv2.COLORMAP_INFERNO)
    cv2.imwrite(str(args.out / "disparity.png"), preview)
    print(f"{len(points):,} points in {seconds:.2f} s, {matched.mean():.0%} matched directly. Saved to {args.out}/")


if __name__ == "__main__":
    main()
