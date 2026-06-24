"""Sphinx configuration for the perception pipeline docs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

project = "Perception Pipeline"
copyright = "2026, Algorithmic Robotics Group"
author = "Algorithmic Robotics Group"
release = "1.0.0"

extensions = [
    "myst_parser",
    "sphinx_design",
    "sphinxcontrib.mermaid",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "fieldlist",
    "tasklist",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "requirements-docs.txt"]

html_theme = "furo"
html_static_path = ["assets", "_static"]
html_css_files = ["custom.css"]
html_title = "Perception Pipeline"

autodoc_mock_imports = [
    "torch", "cv2", "trimesh", "numpy",
    "nvdiffrast", "omegaconf", "timm", "einops",
    "imageio", "matplotlib", "PIL",
    "grasp_sampler_refiner", "utils",
    "grasp_gen", "spconv", "gsplat",
    "open3d", "scipy", "sklearn",
    "huggingface_hub", "transformers",
    "accelerate", "safetensors",
    "warp", "moge", "utils3d",
    "core", "Utils",  # FoundationStereo
    "estimater",       # FoundationPose
    "pyrender", "PyOpenGL",
    "pybullet", "ruamel",
    "kornia", "roma",
    "flash_attn_3", "decord",
    "pycocotools", "ftfy",
    "pytorch3d", "kaolin",
    "openai", "ollama",
]

html_theme_options = {
    "light_css_variables": {
        "color-brand-primary": "#2563eb",
        "color-brand-content": "#2563eb",
    },
}

# MyST options
myst_heading_anchors = 3
