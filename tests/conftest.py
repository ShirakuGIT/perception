"""conftest.py — shared fixtures for the perception pipeline test suite."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture
def tmp_config_yaml(tmp_path):
    """A minimal config.yaml for testing load_config()."""
    cfg_text = """
workstation:
  host: testuser@10.0.0.99
  remote_tmp: /tmp/test_pipe
paths:
  perception_ws: /tmp/test_perception_ws
  conda: /tmp/test_conda/bin/conda
  handeye: /tmp/test_handeye.json
conda_envs:
  sam3: test_sam3
  graspgen: test_graspgen
gpu:
  device: "1"
  cuda_home: /tmp/test_cuda
  xformers_disabled: false
workspace: [0.1, -0.5, 0.02, 0.6, 0.3, 0.5]
"""
    p = tmp_path / "config.yaml"
    p.write_text(cfg_text)
    return p


@pytest.fixture
def tmp_scene_yaml(tmp_path):
    """A minimal scene.yaml for testing load_scene()."""
    scene_text = """
known_names:
  - red box
  - blue can
generic_prompts:
  - box
  - can
prompts:
  - name: red box
    fallbacks: [cardboard box]
  - name: blue can
"""
    p = tmp_path / "scene.yaml"
    p.write_text(scene_text)
    return p


@pytest.fixture
def synthetic_depth_rgb_k_t():
    """Synthetic depth (HxW), rgb (HxWx3), K (3x3), T_base_cam (4x4) for capture_io tests."""
    H, W = 10, 12
    K = np.array([[400.0, 0, 6.0], [0, 400.0, 5.0], [0, 0, 1.0]])
    depth = np.zeros((H, W), dtype=np.float32)
    depth[2:8, 3:9] = 0.5  # 0.5m flat patch
    rgb = np.full((H, W, 3), 128, dtype=np.uint8)
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = [0.1, 0.2, 0.0]  # camera offset
    return depth, rgb, K, T


@pytest.fixture
def synthetic_ir_depth_color():
    """Synthetic IR-frame depth + intrinsics for align_depth_ir_to_color tests."""
    # 5x5 IR depth, all 1.0m
    depth_ir = np.ones((5, 5), dtype=np.float32)
    ir_fx, ir_fy, ir_cx, ir_cy = 100.0, 100.0, 2.0, 2.0
    R = np.eye(3)  # identity transform
    t = np.zeros(3)
    col_fx, col_fy, col_cx, col_cy = 100.0, 100.0, 2.0, 2.0
    col_h, col_w = 5, 5
    return (depth_ir, ir_fx, ir_fy, ir_cx, ir_cy,
            R, t, col_fx, col_fy, col_cx, col_cy, col_h, col_w)
