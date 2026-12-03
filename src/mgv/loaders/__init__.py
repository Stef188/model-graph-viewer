"""Model loaders. Importing this package registers the built-in loaders."""

from mgv.loaders.base import ModelLoader
from mgv.loaders.base import ModelLoadError
from mgv.loaders.base import available_formats
from mgv.loaders.base import get_loader
from mgv.loaders.base import load_model
from mgv.loaders.base import register_loader
from mgv.loaders.openvino_loader import OpenVINOLoader

__all__ = [
    "ModelLoadError",
    "ModelLoader",
    "OpenVINOLoader",
    "available_formats",
    "get_loader",
    "load_model",
    "register_loader",
]
