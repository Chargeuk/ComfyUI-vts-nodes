import importlib.util
import glob
import os
import sys
from .pysssss import init, get_comfy_dir, get_ext_dir

# Install before VTS imports so their shared Comfy loader uses local snapshots.
try:
    from .py.vtsUtils.vts_filecache import install as _install_filecache
    _install_filecache(get_comfy_dir())
except Exception:
    import logging
    logging.getLogger(__name__).exception("VTS file cache unavailable; using the native loader")


NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}


if init():
    py = get_ext_dir("py")
    # Allow bare sibling imports regardless of node discovery order.
    if py not in sys.path:
        sys.path.append(py)
    files = glob.glob(os.path.join(py, "*.py"), recursive=False)
    for file in files:
        name = os.path.splitext(file)[0]
        spec = importlib.util.spec_from_file_location(name, file)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        if hasattr(module, "NODE_CLASS_MAPPINGS") and getattr(module, "NODE_CLASS_MAPPINGS") is not None:
            NODE_CLASS_MAPPINGS.update(module.NODE_CLASS_MAPPINGS)
            if hasattr(module, "NODE_DISPLAY_NAME_MAPPINGS") and getattr(module, "NODE_DISPLAY_NAME_MAPPINGS") is not None:
                NODE_DISPLAY_NAME_MAPPINGS.update(module.NODE_DISPLAY_NAME_MAPPINGS)

WEB_DIRECTORY = "./web"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]

# Describe sockets and storage controls without changing node execution.
from vts_tooltips import document_node
for _node_cls in set(NODE_CLASS_MAPPINGS.values()):
    document_node(_node_cls, disk_latent=bool(getattr(_node_cls, "VTS_DISK_LATENT_SUPPORT", None)))

from vts_audio_nodes import disk_audio_node
for _node_name, _node_cls in NODE_CLASS_MAPPINGS.items():
    disk_audio_node(_node_cls, prefix=_node_name)
