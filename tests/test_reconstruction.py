"""These tests build a scene with a known depth, so no download is needed."""

import cv2
import numpy as np
import pytest

from src.assignment_4 import reconstruction_3d as r3d

CAMERA = r3d.Camera(focal=500, cx=160, cy=120, baseline=100, max_disparity=48)


@pytest.fixture(scope="module")
def scene():
    """A textured wall at 10 pixels of disparity with a closer box at 30."""
    random = np.random.default_rng(0)
    texture = cv2.GaussianBlur(random.integers(0, 255, (240, 420, 3), np.uint8), (0, 0), 1.2)
    truth = np.full((240, 320), 10, np.float32)
    truth[70:170, 120:220] = 30
    left = texture[:, :320].copy()
    right = np.roll(texture, -10, axis=1)[:, :320].copy()
    box = cv2.GaussianBlur(random.integers(0, 255, (100, 100, 3), np.uint8), (0, 0), 1.2)
    left[70:170, 120:220] = box
    right[70:170, 90:190] = box
    return left, right, truth


def test_finds_the_right_depth(scene):
    left, right, truth = scene
    disparity, matched = r3d.match(left, right, 48)
    error = np.abs(disparity - truth)
    assert np.median(error) < 0.5
    assert (error[matched] < 1).mean() > 0.97
    assert (disparity > 0.5).mean() > 0.95


def test_points_have_the_right_distance_and_color():
    disparity = np.zeros((240, 320), np.float32)
    disparity[120, 160] = 25
    image = np.zeros((240, 320, 3), np.uint8)
    image[120, 160] = (1, 2, 3)  # OpenCV stores blue first
    points, colors = r3d.to_points(disparity, image, CAMERA)
    assert points.tolist() == [[0, 0, 2000]]
    assert colors.tolist() == [[3, 2, 1]]


def test_saves_a_point_cloud(tmp_path):
    points = np.array([[1, 2, 3], [4, 5, 6]], np.float32)
    colors = np.array([[255, 0, 0], [0, 255, 0]], np.uint8)
    path = tmp_path / "cloud.ply"
    r3d.save_ply(path, points, colors)
    data = path.read_bytes()
    assert b"element vertex 2" in data
    assert len(data.split(b"end_header\n")[1]) == 2 * 15


def test_reads_calibration(tmp_path):
    path = tmp_path / "calib.txt"
    path.write_text("cam0=[1038.018 0 322.037; 0 1038.018 243.393; 0 0 1]\ndoffs=53.271\nbaseline=176.252\nndisp=73\n")
    camera = r3d.read_middlebury_calibration(path)
    assert (camera.focal, camera.cx, camera.cy) == (1038.018, 322.037, 243.393)
    assert (camera.doffs, camera.baseline, camera.max_disparity) == (53.271, 176.252, 73)
