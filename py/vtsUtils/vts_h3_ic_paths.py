"""Registered, portable model selections for the H3 IC node."""

import ntpath
import os

import folder_paths

SILENCE = "h3_ic_silence"
REFERENCE = "h3_ic_reference"
TIMESTEPS = "h3_ic_timesteps"
AUTO = "Auto"


def register_paths():
    for category, subdir, extensions in (
        (SILENCE, "silence", {".safetensors"}),
        (REFERENCE, "reference", {".safetensors", ".json"}),
        (TIMESTEPS, "timesteps", set()),
    ):
        folder_paths.add_model_folder_path(category, os.path.join(folder_paths.models_dir, "h3_ic", subdir))
        folder_paths.folder_names_and_paths[category][1].update(extensions)


def _contained(path, roots):
    path = os.path.realpath(path)
    for root in roots:
        root = os.path.realpath(root)
        try:
            if os.path.commonpath((root, path)) == root:
                return True
        except ValueError:
            continue
    return False


def _relative(name):
    # Comfy's resolver normalizes traversal; reject it before calling the resolver.
    if not isinstance(name, str) or not name or os.path.isabs(name) or ntpath.splitdrive(name)[0] or "\\" in name or any(p in ("", ".", "..") for p in name.split("/")):
        raise ValueError("Invalid model selection")
    return name


def resolve_file(category, name, *, legacy_absolute=False):
    roots = folder_paths.get_folder_paths(category)
    if legacy_absolute and os.path.isabs(name):
        path = name if _contained(name, roots) else None
    else:
        path = folder_paths.get_full_path(category, _relative(name))
    if not path or not _contained(path, roots) or not os.path.isfile(path):
        raise ValueError(f"Model file not found in registered {category} folders")
    return path


def resolve_directory(category, name, *, legacy_absolute=False):
    roots = folder_paths.get_folder_paths(category)
    if legacy_absolute and os.path.isabs(name):
        candidates = [name]
    else:
        name = _relative(name)
        candidates = [os.path.join(root, name) for root in roots]
    for path in candidates:
        if _contained(path, roots) and os.path.isdir(path):
            return path
    raise ValueError(f"Model directory not found in registered {category} folders")


def file_options(category):
    names = (name.replace(os.sep, "/") for name in folder_paths.get_filename_list(category))
    # AppleDouble files have model extensions but contain filesystem metadata.
    return [name for name in names if not os.path.basename(name).startswith("._") and _safe_file(category, name)]


def _safe_file(category, name):
    try:
        resolve_file(category, name)
        return True
    except (ValueError, OSError):
        return False


def directory_options(category):
    found = set()
    roots = folder_paths.get_folder_paths(category)
    for root in roots:
        if not os.path.isdir(root):
            continue
        for current, dirs, _ in os.walk(root, followlinks=False):
            dirs[:] = [d for d in dirs if _contained(os.path.join(current, d), roots)]
            for directory in dirs:
                found.add(os.path.relpath(os.path.join(current, directory), root).replace(os.sep, "/"))
    return sorted(found)


def preferred(options, basename, fallback):
    return next((name for name in options if os.path.basename(name).lower() == basename.lower()), fallback)


def basis_options():
    return [AUTO] + [f"{category}/{name}" for category in ("diffusion_models", "checkpoints")
                     for name in file_options(category) if name.lower().endswith(".safetensors")]


def resolve_basis(name):
    if not name or name == AUTO:
        return ""
    if os.path.isabs(name):
        for category in ("diffusion_models", "checkpoints"):
            if _contained(name, folder_paths.get_folder_paths(category)):
                return resolve_file(category, name, legacy_absolute=True)
        raise ValueError("Canonical basis is outside registered model folders")
    category, separator, relative = name.partition("/")
    if not separator or category not in ("diffusion_models", "checkpoints"):
        raise ValueError("Invalid canonical basis selection")
    return resolve_file(category, relative)
