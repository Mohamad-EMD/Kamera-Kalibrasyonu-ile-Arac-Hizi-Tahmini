"""Kalibrasyon, hız ve değerlendirme modülleri için birim testleri (veri seti gerektirmez)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hiztahmini.calibration import (homography_from_points, rectangle_from_lane_lines,  # noqa: E402
                                    rectangle_world, to_image, to_world)
from hiztahmini.evaluate import error_stats, match_gt_to_tracks  # noqa: E402
from hiztahmini.speed import kalman_cv, vehicle_speed, window_speed  # noqa: E402
from hiztahmini.utfpr import GTVehicle  # noqa: E402

FPS = 30.0


def _camera_H():
    """Yapay bir perspektif: 4 görüntü noktası -> 3 m x 10 m dikdörtgen."""
    img = np.array([[800, 300], [1100, 300], [1400, 1000], [500, 1000]], float)
    return homography_from_points(img, rectangle_world(3.0, 10.0)), img


def test_homography_maps_corners_and_back():
    H, img = _camera_H()
    w = to_world(H, img)
    assert np.allclose(w, rectangle_world(3.0, 10.0), atol=1e-6)
    assert np.allclose(to_image(H, w), img, atol=1e-6)


def test_perspective_far_pixels_cover_more_meters():
    H, _ = _camera_H()
    near = np.linalg.norm(np.diff(to_world(H, [[950, 950], [950, 900]]), axis=0))
    far = np.linalg.norm(np.diff(to_world(H, [[950, 350], [950, 300]]), axis=0))
    assert far > near  # aynı 50 piksel uzakta daha fazla metre


def test_rectangle_from_lane_lines_lies_on_lines():
    left, right = (-0.07, 600.0), (0.38, 945.0)
    pts = rectangle_from_lane_lines(left, right, -0.018, 330, 1060)
    for (x, y), line in zip(pts, [left, right, right, left]):
        assert abs(x - (line[0] * y + line[1])) < 1e-6


def _constant_speed_track(kmh, noise_m, n=40, seed=0):
    rng = np.random.default_rng(seed)
    frames = np.arange(n)
    y = kmh / 3.6 * frames / FPS
    xy = np.c_[np.zeros(n), y] + rng.normal(0, noise_m, (n, 2))
    return frames, xy


def test_window_speed_exact_without_noise():
    f, xy = _constant_speed_track(72, 0.0)
    v = window_speed(f, xy, FPS, 5)
    assert np.isnan(v[:5]).all() and np.allclose(v[5:], 72.0)


def test_vehicle_speed_with_noise_within_1kmh():
    f, xy = _constant_speed_track(50, 0.05, seed=1)
    vs, _ = vehicle_speed(f, xy, np.ones(len(f), bool), FPS, "kalman_pencere", 5, 50.0, 0.05, 5)
    assert vs.valid and abs(vs.speed_kmh - 50) < 1.0


def test_filter_reduces_noise_compared_to_raw():
    f, xy = _constant_speed_track(45, 0.08, n=60, seed=2)
    raw = window_speed(f, xy, FPS, 1)
    sm, _ = kalman_cv(f, xy, FPS, 5.0, 0.08)
    filt = window_speed(f, sm, FPS, 1)
    assert np.nanstd(filt[10:]) < np.nanstd(raw[10:])


def test_frame_gap_handled():
    f, xy = _constant_speed_track(60, 0.0, n=40)
    keep = np.r_[0:15, 20:40]  # 5 kare kayıp
    v = window_speed(f[keep], xy[keep], FPS, 5)
    assert np.allclose(v[~np.isnan(v)], 60.0)


def test_match_and_errors():
    tracks = pd.DataFrame(dict(kare=[10, 10], id=[1, 2], x1=[0, 500], y1=[0, 0], x2=[400, 900], y2=[400, 400]))
    gt = [GTVehicle(10, 1, False, (100, 300, 40, 10), 50.0, 10, 50),
          GTVehicle(10, 2, False, (600, 300, 40, 10), 40.0, 10, 50)]
    assert match_gt_to_tracks(gt, tracks) == {0: 1, 1: 2}
    st = error_stats(np.array([1.0, -3.0]))
    assert st["MAE"] == 2.0 and abs(st["RMSE"] - np.sqrt(5)) < 1e-9
