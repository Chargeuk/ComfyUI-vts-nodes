
import importlib.util
from pathlib import Path
from unittest.mock import patch

import torch


def load(name):
    path = Path(__file__).parents[1] / "py" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name + "_adapter_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


frame = load("VTS_MerserkFrameInterpolate")
neural = load("VTS_MerserkEnhance")
tiled = load("VTS_VAEDecodeTiledColourMatch")


def test_frame_adapter_passes_interpolation_only_and_actual_multiplier():
    images = torch.rand(2, 64, 64, 3)
    with patch.object(frame.VTSMerserkTemporalEnhance, "enhance_with_multiplier",
                      return_value=(images, 3)) as call:
        assert frame.VTSMerserkFrameInterpolate().interpolate(
            images, multiplier=3, enable_scaling=True, sizing_mode="Multiplier",
            upscaling_factor=0.5, gpu_interpolation_motion=True) == (images, 3)
    options = call.call_args.kwargs
    assert options["enable_frame_interpolation"] and options["interpolation_multiplier"] == 3
    assert options["enable_scaling"] and options["upscaling_factor"] == 0.5
    assert options["_preserve_originals"] and options["gpu_interpolation_motion"]
    assert not options["enable_neural_rendering"] and not options["gpu_stabilization"]


def test_independent_adapter_projects_bundle_without_temporal_operations():
    images = torch.rand(2, 64, 64, 3)
    bundle = {"merserk_sizing_mode": "None", "merserk_nr_style": "Natural",
              "merserk_nr_passes": 2, "merserk_interpolation_multiplier": 4,
              "merserk_gpu_interpolation_motion": True, "tile_size_x": 1}
    with patch.object(neural.VTSMerserkTemporalEnhance, "enhance_with_multiplier",
                      return_value=(images, 1)) as call:
        assert neural.VTSMerserkEnhance().enhance(images, iterations=3, settings=bundle) == (images,)
    options = call.call_args.kwargs
    assert options["_independent_iterations"] == 3 and options["nr_passes"] == 2
    assert options["nr_style"] == "Natural" and not options["enable_scaling"]
    assert not options["enable_frame_interpolation"] and not options["gpu_interpolation_motion"]
    assert "tile_size_x" not in options


def test_bundle_translates_disabled_modes_and_only_merserk_values():
    options = tiled._project_merserk_bundle({}, {
        "merserk_nr_style": "None", "merserk_sizing_mode": "None",
        "merserk_interpolation_multiplier": 1, "tile_size_x": 1024})
    assert not options["enable_neural_rendering"] and options["nr_style"] == "Default"
    assert not options["enable_scaling"] and options["sizing_mode"] == "Scale to Min"
    assert not options["enable_frame_interpolation"]
    assert "tile_size_x" not in options


def test_appended_schema_keeps_original_output_positions_and_no_double_prefix():
    assert frame.VTSMerserkFrameInterpolate.RETURN_TYPES == ("IMAGE", "INT")
    assert neural.VTSMerserkEnhance.RETURN_TYPES == ("IMAGE",)
    frame_controls = frame.VTSMerserkFrameInterpolate.INPUT_TYPES()["optional"]
    neural_controls = neural.VTSMerserkEnhance.INPUT_TYPES()["optional"]
    assert "gpu_interpolation_motion" in frame_controls
    assert "gpu_stabilization" not in frame_controls
    assert "gpu_stabilization" not in neural_controls
    assert "gpu_interpolation_motion" not in neural_controls
    schema = tiled.VTS_VAEDecodeTiledColourMatch.INPUT_TYPES()["optional"]
    assert "settings" in schema and "merserk_direct_disk_write" in schema
    assert not any(key.startswith("merserk_merserk_") for key in schema)
    names = list(schema)
    assert names.index("latent_device") < names.index("merserk_direct_disk_write")


def test_vsr_only_remains_independent_with_iterations_ignored():
    images = torch.rand(2, 64, 64, 3)
    with patch.object(neural.VTSMerserkTemporalEnhance, "enhance_with_multiplier",
                      return_value=(images, 1)) as call:
        neural.VTSMerserkEnhance().enhance(
            images, enable_neural_rendering=False, enable_scaling=True,
            sizing_mode="Multiplier", upscaling_factor=2, iterations=5)
    options = call.call_args.kwargs
    assert options["_independent_iterations"] == 1
    assert not options["enable_neural_rendering"]
