"""Measure the 3D reconstruction on the 15 Middlebury training scenes.

Download MiddEval3-data-Q.zip and MiddEval3-GT0-Q.zip (45 MB) from
https://vision.middlebury.edu/stereo/submit3/ and unzip both. Then run:

    python -m benchmarks.middlebury path/to/MiddEval3/trainingQ
"""

import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np

from src.assignment_4.reconstruction_3d import (
    match,
    read_middlebury_calibration,
    to_points,
)


def read_pfm(path: Path) -> np.ndarray:
    with open(path, "rb") as file:
        if file.readline().strip() != b"Pf":
            raise ValueError(f"{path} is not a one-channel PFM file")
        width, height = map(int, file.readline().split())
        order = "<f4" if float(file.readline()) < 0 else ">f4"
        return np.flipud(np.frombuffer(file.read(), order).reshape(height, width)).astype(np.float32)


def original_method(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """The settings of the first version, for comparison."""
    area = 3 * 25
    matcher = cv2.StereoSGBM_create(0, 128, 5, 8 * area, 32 * area, 1, 0, 10, 100, 32)
    gray = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in (left, right)]
    return matcher.compute(*gray).astype(np.float32) / 16


def measure(folder: Path, repeats: int) -> dict:
    left, right = cv2.imread(str(folder / "im0.png")), cv2.imread(str(folder / "im1.png"))
    camera = read_middlebury_calibration(folder / "calib.txt")
    truth = read_pfm(folder / "disp0GT.pfm")
    known = np.isfinite(truth)
    match(left, right, camera.max_disparity)  # The first call is slower, so it is not timed.
    start = time.perf_counter()
    for _ in range(repeats):
        disparity, matched = match(left, right, camera.max_disparity)
    seconds = (time.perf_counter() - start) / repeats
    error = np.abs(disparity - truth)
    before = original_method(left, right)
    return {
        "scene": folder.name,
        "size": f"{left.shape[1]}x{left.shape[0]}",
        "points": len(to_points(disparity, left, camera)[0]),
        "coverage_percent": round(float((disparity > 0.5).mean()) * 100, 1),
        "matched_directly_percent": round(float(matched.mean()) * 100, 1),
        "typical_error_px": round(float(np.median(error[known])), 2),
        "typical_error_matched_px": round(float(np.median(error[known & matched])), 2),
        "off_by_more_than_2px_percent": round(float((error[known] > 2).mean()) * 100, 1),
        "frames_per_second": round(1 / seconds, 1),
        "first_version_coverage_percent": round(float((before > 0).mean()) * 100, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenes", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("results/middlebury.json"))
    args = parser.parse_args()
    cv2.setNumThreads(args.threads)
    scenes = [measure(path.parent, args.repeats) for path in sorted(args.scenes.glob("*/calib.txt"))]
    if not scenes:
        raise SystemExit("No scenes found.")
    numbers = [key for key, value in scenes[0].items() if not isinstance(value, str)]
    average = {key: round(float(np.mean([scene[key] for scene in scenes])), 2) for key in numbers}
    result = {"machine": f"{platform.system()} {platform.machine()}, {args.threads} threads", "average": average, "scenes": scenes}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"machine": result["machine"], "average": average}, indent=2))


if __name__ == "__main__":
    main()
