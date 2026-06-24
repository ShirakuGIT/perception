"""test_config.py — tests for perception/config.py (YAML loading, env overrides, path derivation)."""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from perception.config import Config, conda_run, gpu_env, load_config, load_scene


class TestLoadConfig:
    def test_yaml_load(self, tmp_config_yaml):
        cfg = load_config(str(tmp_config_yaml))
        assert cfg.workstation.host == "testuser@10.0.0.99"
        assert cfg.workstation.remote_tmp == "/tmp/test_pipe"
        assert cfg.paths.perception_ws == "/tmp/test_perception_ws"
        assert cfg.conda_envs.sam3 == "test_sam3"
        assert cfg.gpu.device == "1"
        assert cfg.gpu.xformers_disabled is False
        assert cfg.workspace == (0.1, -0.5, 0.02, 0.6, 0.3, 0.5)

    def test_defaults_when_no_yaml(self):
        cfg = load_config("/nonexistent/path.yaml")
        assert isinstance(cfg, Config)
        assert len(cfg.workstation.host) > 0
        assert len(cfg.paths.perception_ws) > 0
        assert cfg.gpu.device == "0"  # default

    def test_path_derivation(self, tmp_config_yaml):
        cfg = load_config(str(tmp_config_yaml))
        # Paths derived from perception_ws when left empty
        assert cfg.paths.foundation_stereo == "/tmp/test_perception_ws/FoundationStereo"
        assert cfg.paths.sam3d == "/tmp/test_perception_ws/sam-3d-objects"
        assert cfg.paths.run_fp == "/tmp/test_perception_ws/run_foundationpose.py"
        assert cfg.paths.fs_ckpt == "/tmp/test_perception_ws/FoundationStereo/pretrained_models/23-51-11/model_best_bp2.pth"

    def test_env_overrides_yaml(self, tmp_config_yaml, monkeypatch):
        monkeypatch.setenv("PERCEPTION_WS_HOST", "envuser@envhost")
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
        monkeypatch.setenv("PERCEPTION_WORKSPACE", "0.0,0.0,0.0,1.0,1.0,1.0")
        cfg = load_config(str(tmp_config_yaml))
        assert cfg.workstation.host == "envuser@envhost"
        assert cfg.gpu.device == "2"
        assert cfg.workspace == (0.0, 0.0, 0.0, 1.0, 1.0, 1.0)

    def test_env_overrides_defaults(self, monkeypatch):
        monkeypatch.setenv("PERCEPTION_WS_ROOT", "/custom/ws")
        cfg = load_config("/nonexistent.yaml")
        assert cfg.paths.perception_ws == "/custom/ws"
        # Derived paths follow
        assert cfg.paths.foundation_stereo == "/custom/ws/FoundationStereo"

    def test_handeye_env_override(self, monkeypatch):
        monkeypatch.setenv("PERCEPTION_HANDEYE", "/custom/handeye.json")
        cfg = load_config("/nonexistent.yaml")
        assert cfg.paths.handeye == "/custom/handeye.json"


class TestGpuEnv:
    def test_gpu_env_dict(self, tmp_config_yaml):
        cfg = load_config(str(tmp_config_yaml))
        env = gpu_env(cfg)
        assert env["CUDA_VISIBLE_DEVICES"] == "1"
        assert env["CUDA_HOME"] == "/tmp/test_cuda"
        assert "XFORMERS_DISABLED" not in env or env["XFORMERS_DISABLED"] != "1"
        assert env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"

    def test_gpu_env_xformers_disabled(self):
        cfg = Config()
        env = gpu_env(cfg)
        assert env["XFORMERS_DISABLED"] == "1"  # default is True


class TestCondaRun:
    def test_conda_run_command(self, tmp_config_yaml):
        cfg = load_config(str(tmp_config_yaml))
        cmd = conda_run(cfg, "sam3", "python", "script.py", "--arg", "val")
        assert cmd[0] == "/tmp/test_conda/bin/conda"
        assert cmd[1] == "run"
        assert cmd[3] == "test_sam3"
        assert "python" in cmd
        assert "script.py" in cmd
        assert "--arg" in cmd


class TestLoadScene:
    def test_yaml_load(self, tmp_scene_yaml):
        scene = load_scene(str(tmp_scene_yaml))
        assert scene.known_names == ["red box", "blue can"]
        assert scene.generic_prompts == ["box", "can"]
        assert len(scene.prompts) == 2
        assert scene.prompts[0]["name"] == "red box"
        assert scene.prompts[0]["fallbacks"] == ["cardboard box"]

    def test_defaults_when_no_yaml(self):
        scene = load_scene("/nonexistent/scene.yaml")
        assert scene.known_names == []
        assert scene.generic_prompts == ["box", "can", "bottle"]

    def test_scene_from_cap_dir(self, tmp_scene_yaml, tmp_path):
        # Place scene.yaml in a "capture" dir
        cap = tmp_path / "capture"
        cap.mkdir()
        (cap / "scene.yaml").write_text(tmp_scene_yaml.read_text())
        scene = load_scene(cap_dir=str(cap))
        assert scene.known_names == ["red box", "blue can"]
