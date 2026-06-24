"""test_pipeline_helpers.py — tests for pipeline.py and run_pipeline.py helper functions."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import _cam_k_json_to_txt, _slug


class TestSlug:
    def test_basic(self):
        assert _slug("Ritz crackers box") == "ritz_crackers_box"

    def test_spaces(self):
        assert _slug("black spray can") == "black_spray_can"

    def test_slashes(self):
        assert _slug("path/to/thing") == "path_to_thing"

    def test_hyphens(self):
        assert _slug("axe-body-spray") == "axe_body_spray"

    def test_mixed(self):
        assert _slug("Red / Blue Box-Can") == "red___blue_box_can"

    def test_empty(self):
        assert _slug("") == ""

    def test_strips_whitespace(self):
        assert _slug("  padded  ") == "padded"


class TestCamKJsonToTxt:
    def test_conversion(self, tmp_path):
        cam_k = {
            "fx": 616.0, "fy": 617.0, "cx": 326.0, "cy": 241.0,
        }
        in_bytes = json.dumps(cam_k).encode()
        out_path = tmp_path / "cam_K.txt"
        _cam_k_json_to_txt(in_bytes, out_path)
        text = out_path.read_text()
        lines = text.strip().split("\n")
        assert len(lines) == 3
        # Parse the 3x3 matrix
        K = np.array([[float(v) for v in line.split()] for line in lines])
        assert K.shape == (3, 3)
        assert K[0, 0] == 616.0  # fx
        assert K[1, 1] == 617.0  # fy
        assert K[0, 2] == 326.0  # cx
        assert K[1, 2] == 241.0  # cy
        assert K[2, 2] == 1.0
        # Off-diagonal zeros
        assert K[0, 1] == 0.0 and K[1, 0] == 0.0

    def test_extra_keys_ignored(self, tmp_path):
        """cam_K.json may have width/height/ir1_to_color — only fx/fy/cx/cy are used."""
        cam_k = {"fx": 100.0, "fy": 100.0, "cx": 50.0, "cy": 50.0,
                 "width": 640, "height": 480, "ir1_to_color": {}}
        out_path = tmp_path / "cam_K.txt"
        _cam_k_json_to_txt(json.dumps(cam_k).encode(), out_path)
        K = np.loadtxt(str(out_path)).reshape(3, 3)
        assert K[0, 0] == 100.0
