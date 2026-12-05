"""Access the installed shared cache without depending on a module alias."""

import sys


def cached_path(path, *, allow_copy=True):
    # Startup installs the resolver on the shared loader. Do not import ComfyUI
    # here: standalone preparation tools can use these readers without it.
    utils = sys.modules.get("comfy.utils")
    loader = getattr(utils, "load_torch_file", None)
    resolve = getattr(loader, "_vts_filecache_resolve", None)
    return resolve(path, allow_copy=allow_copy) if resolve is not None else path
