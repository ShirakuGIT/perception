"""test_capture_io.py — tests for grasp/capture_io.py (backproject, scene cloud)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "grasp"))
from capture_io import backproject_mask, depth_to_scene_pc


class TestBackprojectMask:
    def test_flat_patch(self, synthetic_depth_rgb_k_t):
        depth, rgb, K, T = synthetic_depth_rgb_k_t
        mask = np.zeros_like(depth, dtype=np.uint8)
        mask[3:7, 4:8] = 255  # subset of the depth patch
        pts, (xs, ys) = backproject_mask(mask, depth, K, T)
        assert pts.shape[1] == 3
        assert len(pts) == 16  # 4x4 mask pixels
        # Z should all be 0.5 (the depth value)
        assert np.allclose(pts[:, 2], 0.5)
        # X, Y should be backprojected correctly: X = (u - cx) * z / fx
        # For u=4, cx=6, z=0.5, fx=400: X_cam = (4-6)*0.5/400 = -0.0025
        # Then transformed by T (identity rot + t=[0.1,0.2,0]): X_world = -0.0025 + 0.1
        expected_x = (4 - 6) * 0.5 / 400.0 + 0.1
        assert np.isclose(pts[0, 0], expected_x, atol=1e-6)

    def test_empty_mask(self, synthetic_depth_rgb_k_t):
        depth, _, K, T = synthetic_depth_rgb_k_t
        mask = np.zeros_like(depth, dtype=np.uint8)
        pts, (xs, ys) = backproject_mask(mask, depth, K, T)
        assert len(pts) == 0

    def test_mask_with_zero_depth(self, synthetic_depth_rgb_k_t):
        depth, _, K, T = synthetic_depth_rgb_k_t
        mask = np.ones_like(depth, dtype=np.uint8) * 255
        # Most of the depth is 0 (only 2:8,3:9 is 0.5)
        pts, _ = backproject_mask(mask, depth, K, T)
        # Only the non-zero depth pixels should produce points
        assert len(pts) == 36  # 6 rows * 6 cols


class TestDepthToScenePc:
    def test_basic_cloud(self, synthetic_depth_rgb_k_t):
        depth, rgb, K, T = synthetic_depth_rgb_k_t
        bounds = (-1.0, -1.0, -1.0, 1.0, 1.0, 1.0)  # wide bounds
        pts, cols = depth_to_scene_pc(depth, K, T, bounds, rgb=rgb)
        assert pts.shape[1] == 3
        assert cols is not None
        assert cols.shape[1] == 3
        # Only non-zero depth pixels (36 of them) should be in the cloud
        assert len(pts) == 36

    def test_bounds_filtering(self, synthetic_depth_rgb_k_t):
        depth, _, K, T = synthetic_depth_rgb_k_t
        # Tight bounds that exclude all points
        bounds = (10.0, 10.0, 10.0, 20.0, 20.0, 20.0)
        pts, cols = depth_to_scene_pc(depth, K, T, bounds)
        assert len(pts) == 0

    def test_no_rgb(self, synthetic_depth_rgb_k_t):
        depth, _, K, T = synthetic_depth_rgb_k_t
        bounds = (-1.0, -1.0, -1.0, 1.0, 1.0, 1.0)
        pts, cols = depth_to_scene_pc(depth, K, T, bounds, rgb=None)
        assert cols is None
        assert len(pts) == 36

    def test_max_pts_subsampling(self, synthetic_depth_rgb_k_t):
        depth, rgb, K, T = synthetic_depth_rgb_k_t
        bounds = (-10.0, -10.0, -10.0, 10.0, 10.0, 10.0)
        pts, _ = depth_to_scene_pc(depth, K, T, bounds, rgb=rgb, max_pts=10)
        assert len(pts) == 10
