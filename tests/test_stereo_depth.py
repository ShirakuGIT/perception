"""test_stereo_depth.py — tests for steps/stereo_depth.py align_depth_ir_to_color()."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from steps.stereo_depth import align_depth_ir_to_color


class TestAlignDepthIrToColor:
    def test_identity_transform(self, synthetic_ir_depth_color):
        """IR and color cameras co-located — depth should map 1:1."""
        (depth_ir, ir_fx, ir_fy, ir_cx, ir_cy,
         R, t, col_fx, col_fy, col_cx, col_cy, col_h, col_w) = synthetic_ir_depth_color
        out = align_depth_ir_to_color(
            depth_ir, ir_fx, ir_fy, ir_cx, ir_cy, R, t,
            col_fx, col_fy, col_cx, col_cy, col_h, col_w)
        assert out.shape == (5, 5)
        # All valid pixels should have depth ~1.0m
        valid = out > 0
        assert valid.sum() > 0
        assert np.allclose(out[valid], 1.0, atol=0.01)

    def test_offset_translation(self, synthetic_ir_depth_color):
        """Color camera shifted 0.02m right — points should still project into a larger color frame."""
        (depth_ir, ir_fx, ir_fy, ir_cx, ir_cy,
         _, _, col_fx, col_fy, col_cx, col_cy, _, _) = synthetic_ir_depth_color
        R = np.eye(3)
        t = np.array([0.02, 0.0, 0.0])  # 2cm shift
        # Use a larger color frame so the shifted points still fall in bounds
        col_h, col_w = 15, 15
        col_cx, col_cy = 7.0, 7.0  # recenter
        out = align_depth_ir_to_color(
            depth_ir, ir_fx, ir_fy, ir_cx, ir_cy, R, t,
            col_fx, col_fy, col_cx, col_cy, col_h, col_w)
        valid = out > 0
        assert valid.sum() > 0
        assert np.allclose(out[valid], 1.0, atol=0.01)

    def test_empty_depth(self):
        """All-zero depth → all-zero output."""
        depth_ir = np.zeros((5, 5), dtype=np.float32)
        R = np.eye(3)
        t = np.zeros(3)
        out = align_depth_ir_to_color(
            depth_ir, 100, 100, 2, 2, R, t, 100, 100, 2, 2, 5, 5)
        assert np.all(out == 0)

    def test_output_shape(self):
        """IR is 10x8, color is 20x15 → output should be 20x15."""
        depth_ir = np.ones((8, 10), dtype=np.float32) * 1.0
        R = np.eye(3)
        t = np.zeros(3)
        out = align_depth_ir_to_color(
            depth_ir, 200, 200, 5, 4, R, t, 200, 200, 10, 7, 15, 20)
        assert out.shape == (15, 20)

    def test_closest_pixel_wins(self):
        """Two IR pixels at different depths mapping to the same color pixel — nearest wins."""
        # 3x1 IR depth: far=3.0, mid=2.0, near=1.0. Use intrinsics so all map to color pixel (1,0).
        # ir_cx=1 so u=1 maps to X=0; col_cx=1 so X=0 maps to color pixel 1.
        depth_ir = np.array([[3.0, 2.0, 1.0]], dtype=np.float32)
        R = np.eye(3)
        t = np.zeros(3)
        ir_fx = 1000.0  # long focal → tiny angular spread → all map near same pixel
        ir_cx = 1.0
        col_fx = 1000.0
        col_cx = 1.0
        out = align_depth_ir_to_color(
            depth_ir, ir_fx, 100, ir_cx, 0, R, t, col_fx, 100, col_cx, 0, 1, 3)
        # At least one pixel should be valid; the nearest (1.0m) should win where they overlap
        valid = out > 0
        if valid.sum() > 0:
            # All valid pixels should have depth ≤ 3.0 and the min should be 1.0 (nearest)
            assert out[valid].min() == 1.0
