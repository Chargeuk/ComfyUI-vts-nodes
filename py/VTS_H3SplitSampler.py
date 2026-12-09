import logging
import math
import os
import sys

import torch
import comfy.nested_tensor
import comfy.sample
import comfy.samplers
import comfy.utils
from comfy.k_diffusion import sampling as k_diffusion_sampling
from comfy_extras.nodes_custom_sampler import BasicScheduler
from comfy_extras.nodes_minimax_h3 import MiniMaxH3LatentUpscaleWithModel
import latent_preview
import nodes

_vts_utils = os.path.join(os.path.dirname(__file__), 'vtsUtils')
if _vts_utils not in sys.path:
    sys.path.append(_vts_utils)
from vts_latent_nodes import disk_latent_node
from vts_stage_lora import prepare_stage_loras


def _av_samples(latent):
    samples = latent.get('samples') if isinstance(latent, dict) else None
    if not isinstance(samples, comfy.nested_tensor.NestedTensor) or len(samples.tensors) != 2:
        raise ValueError('Split Sampler VTS requires a nested MiniMax H3 video and audio LATENT.')
    video, audio = samples.tensors
    if not isinstance(video, torch.Tensor) or not isinstance(audio, torch.Tensor) or video.ndim != 5 or audio.ndim != 4 or video.shape[0] != audio.shape[0]:
        raise ValueError('Split Sampler VTS requires matching-batch H3 video [B,C,T,H,W] and audio [B,C,H,T] tensors.')
    return samples


def _negative_guide_is_active(model, sampler, cfg):
    if not math.isclose(cfg, 1.0) or getattr(model, 'model_options', {}).get('disable_cfg1_optimization', False):
        return True
    fn = getattr(sampler, 'sampler_function', None)
    module, name = getattr(fn, '__module__', ''), getattr(fn, '__name__', '')
    if module == k_diffusion_sampling.__name__:
        if name.endswith('_cfg_pp'):
            return True
        if name in ('sample_res_multistep', 'sample_gradient_estimation'):
            return bool(getattr(sampler, 'extra_options', {}).get('cfg_pp', False))
    return module == 'comfy_extras.nodes_advanced_samplers' and name == 'sample_euler_pp'


def _check_refine_guides(conditioning, branch, source, target_hw, active=True):
    for entry_index, entry in enumerate(conditioning or ()):
        if not isinstance(entry, (list, tuple)) or len(entry) < 2 or not isinstance(entry[1], dict):
            continue
        for guide_index, guide in enumerate(entry[1].get('minimax_keyframes', ()) or ()):
            if not isinstance(guide, dict) or guide.get('latent') is None:
                continue
            visual = guide['latent']
            if not isinstance(visual, torch.Tensor) or visual.ndim != 5:
                continue  # Native conditioning validation handles malformed latents.
            actual = tuple(visual.shape[-2:])
            if actual == target_hw:
                continue
            frame = guide.get('resolved_frame_index')
            frame_info = f', resolved_frame_index={frame}' if type(frame) in (int, float) else ''
            kind = 'image' if visual.shape[2] == 1 else 'video'
            detail = (f'Split Sampler VTS refinement {branch} conditioning ({source}), entry {entry_index}, '
                      f'{kind} keyframe/guide {guide_index}{frame_info}: latent H×W {actual[0]}×{actual[1]} '
                      f'does not match the upscaled target grid {target_hw[0]}×{target_hw[1]}. '
                      f'Re-encode the visual guide for the actual upscale resolution and connect '
                      f'the corresponding refine_{branch} input.')
            if active:
                logging.error(detail)
                raise ValueError(detail)
            logging.warning('%s The negative branch appears inactive at CFG 1, but a sampler or patch may enable it.', detail)


def _sample(model, latent, sampler, sigmas, seed, cfg, positive, negative, set_stage=None, split_step=None, video_only=False):
    samples = _av_samples(latent)
    noise = comfy.sample.prepare_noise(samples, seed, latent.get('batch_index'))
    mask = latent.get('noise_mask')
    if video_only:
        video, audio = samples.tensors
        noise = comfy.nested_tensor.NestedTensor((noise.tensors[0], torch.zeros_like(noise.tensors[1])))
        mask = comfy.nested_tensor.NestedTensor((torch.ones_like(video[:, :1]), torch.zeros_like(audio[:, :1])))

    preview = latent_preview.prepare_callback(model, len(sigmas) - 1)

    def callback(i, x0, x, total_steps):
        if set_stage is not None and i == split_step - 1:
            set_stage(1)
        preview(i, x0, x, total_steps)

    result = comfy.sample.sample_custom(
        model, noise, cfg, sampler, sigmas, positive, negative, samples,
        noise_mask=mask, callback=callback, disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=seed,
    )
    _av_samples({'samples': result})
    out = latent.copy()
    if video_only:
        result = comfy.nested_tensor.NestedTensor((result.tensors[0], samples.tensors[1]))
    out['samples'] = result
    out.pop('downscale_ratio_spacial', None)
    out.pop('downscale_ratio_temporal', None)
    return out


@disk_latent_node(inputs=('latent_image',), outputs=(0,), prefix='Split_Sampler_VTS',
                  separate_output=(1, 0, 'Split_Sampler_VTS_Upscaled'))
class VTSMiniMaxH3SplitSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            'required': {
                'model': ('MODEL', {'tooltip': 'Shared H3 model and existing model patches used throughout sampling.'}),
                'positive': ('CONDITIONING', {'tooltip': 'Positive conditioning for both main stages.'}),
                'negative': ('CONDITIONING', {'tooltip': 'Negative conditioning for both main stages.'}),
                'latent_image': ('LATENT', {'tooltip': 'Native nested MiniMax H3 video and audio latent.'}),
                'sampler': ('SAMPLER', {'tooltip': 'Sampler for the uninterrupted main schedule. Stage switching supports native res_multistep and LCM; res_multistep is the tested choice.'}),
                'sigmas': ('SIGMAS', {'tooltip': 'Full sigma schedule for both main stages, including its final sigma.'}),
                'split_step': ('INT', {'default': 4, 'min': 1, 'max': 10000, 'tooltip': 'Number of denoising steps using stage 1 LoRAs; remaining steps use stage 2 LoRAs.'}),
                'seed': ('INT', {'default': 0, 'min': 0, 'max': 0xffffffffffffffff, 'control_after_generate': True, 'tooltip': 'Noise seed for the complete main run.'}),
                'cfg': ('FLOAT', {'default': 1.0, 'min': 0.0, 'max': 100.0, 'step': 0.1, 'tooltip': 'Classifier-free guidance scale for the main run.'}),
                'upscale_and_refine': ('BOOLEAN', {'default': False, 'tooltip': 'Upscale the stage 2 video latent and optionally refine it; audio is retained. When disabled, both outputs share the original latent and the upscaled output controls are ignored.'}),
            },
            'optional': {
                'stage_1_lora_stack': ('LORA_STACK', {'tooltip': 'LoRAs active during the first stage, on top of the shared model patches.'}),
                'stage_2_lora_stack': ('LORA_STACK', {'tooltip': 'LoRAs active during the second stage, on top of the shared model patches.'}),
                'refine_lora_stack': ('LORA_STACK', {'tooltip': 'LoRAs for refinement only; the main stage stacks do not carry over.'}),
                'upscale_model': ('LATENT_UPSCALE_MODEL', {'tooltip': 'Native H3 latent upscale model, required when upscale and refine is enabled.'}),
                'upscale_width': ('INT', {'default': 2560, 'min': 32, 'max': nodes.MAX_RESOLUTION, 'step': 32, 'tooltip': 'Target video width in pixels, a multiple of 32.'}),
                'upscale_height': ('INT', {'default': 1440, 'min': 32, 'max': nodes.MAX_RESOLUTION, 'step': 32, 'tooltip': 'Target video height in pixels, a multiple of 32.'}),
                'refine_steps': ('INT', {'default': 8, 'min': 1, 'max': 10000, 'tooltip': 'Refinement steps when no refinement sigma schedule is connected.'}),
                'refine_denoise': ('FLOAT', {'default': 0.35, 'min': 0.0, 'max': 1.0, 'step': 0.01, 'tooltip': 'Refinement denoise strength when no sigmas are connected; zero skips refinement after upscaling.'}),
                'refine_scheduler': (comfy.samplers.SCHEDULER_NAMES, {'default': 'simple', 'tooltip': 'Scheduler for generated refinement sigmas; ignored when refine_sigmas is connected.'}),
                'refine_sampler': ('SAMPLER', {'tooltip': 'Refinement sampler; defaults to the main sampler when unconnected.'}),
                'refine_sigmas': ('SIGMAS', {'tooltip': 'Optional complete refinement schedule; overrides refinement steps, denoise and scheduler.'}),
                'refine_seed': ('INT', {'default': -1, 'min': -1, 'max': 0xffffffffffffffff, 'tooltip': 'Refinement noise seed; -1 inherits the main seed.'}),
                'refine_cfg': ('FLOAT', {'default': -1.0, 'min': -1.0, 'max': 100.0, 'step': 0.1, 'tooltip': 'Refinement guidance; -1 inherits main CFG.'}),
                'refine_positive': ('CONDITIONING', {'tooltip': 'Optional positive conditioning for the upscaled shape; defaults to main positive.'}),
                'refine_negative': ('CONDITIONING', {'tooltip': 'Optional negative conditioning for the upscaled shape; defaults to main negative.'}),
            },
        }

    RETURN_TYPES = ('LATENT', 'LATENT')
    RETURN_NAMES = ('original_latent', 'upscaled_latent')
    OUTPUT_TOOLTIPS = ('Completed stage 2 video and audio latent before upscaling or refinement.',
                       'Upscaled video latent with optional refinement and retained audio; when disabled, the same output as original_latent.')
    FUNCTION = 'sample'
    CATEGORY = 'VTS/sampling'
    DESCRIPTION = 'Run two LoRA stages in one uninterrupted MiniMax H3 sampling pass, optionally followed by video-only upscale and refinement.'

    def sample(self, model, positive, negative, latent_image, sampler, sigmas, split_step, seed, cfg, upscale_and_refine,
               stage_1_lora_stack=None, stage_2_lora_stack=None, refine_lora_stack=None, upscale_model=None,
               upscale_width=2560, upscale_height=1440, refine_steps=8, refine_denoise=0.35, refine_scheduler='simple',
               refine_sampler=None, refine_sigmas=None, refine_seed=-1, refine_cfg=-1.0, refine_positive=None, refine_negative=None):
        _av_samples(latent_image)
        if sigmas.ndim != 1 or len(sigmas) < 3 or not 1 <= split_step < len(sigmas) - 1:
            raise ValueError('Split Sampler VTS needs at least two schedule steps and a split_step strictly between 0 and the total steps.')
        if upscale_and_refine and upscale_model is None:
            raise ValueError('Split Sampler VTS needs an upscale model when upscale and refine is enabled.')
        if upscale_and_refine and (upscale_width % 32 or upscale_height % 32):
            raise ValueError('Split Sampler VTS upscale width and height must be multiples of 32 pixels.')

        merge_cache = {}
        stage_model, set_stage = prepare_stage_loras(model, stage_1_lora_stack, stage_2_lora_stack, switch_stages=True, merge_cache=merge_cache)
        if set_stage is not None:
            supported = (k_diffusion_sampling.sample_res_multistep, k_diffusion_sampling.sample_lcm)
            if not isinstance(sampler, comfy.samplers.KSAMPLER) or sampler.sampler_function not in supported:
                raise ValueError('Different stage LoRAs require the native res_multistep or LCM sampler; res_multistep is the tested choice.')
            set_stage(0)
        out = _sample(stage_model, latent_image, sampler, sigmas, seed, cfg, positive, negative, set_stage, split_step)
        original = out
        if not upscale_and_refine:
            return (original, None)

        out = MiniMaxH3LatentUpscaleWithModel.execute(upscale_model, out, upscale_width, upscale_height)[0]
        _av_samples(out)
        if refine_sigmas is None:
            if refine_denoise == 0:
                return (original, out)
            refine_sigmas = BasicScheduler.execute(model, refine_scheduler, refine_steps, refine_denoise)[0]
        if refine_sigmas.ndim != 1 or len(refine_sigmas) < 2:
            raise ValueError('Split Sampler VTS refinement sigmas must contain at least one step.')
        selected_positive = positive if refine_positive is None else refine_positive
        selected_negative = negative if refine_negative is None else refine_negative
        selected_sampler = sampler if refine_sampler is None else refine_sampler
        selected_cfg = cfg if refine_cfg == -1 else refine_cfg
        video = _av_samples(out).tensors[0]
        # Native H3 PackedLayout uses the target padded to a 2×2 latent grid;
        # keyframe latents are patchified directly without that padding.
        target_hw = tuple((size + 1) // 2 * 2 for size in video.shape[-2:])
        _check_refine_guides(selected_positive, 'positive',
                             'inherited draft positive' if refine_positive is None else 'refine_positive', target_hw)
        _check_refine_guides(selected_negative, 'negative',
                             'inherited draft negative' if refine_negative is None else 'refine_negative', target_hw,
                             _negative_guide_is_active(model, selected_sampler, selected_cfg))
        refine_model, _ = prepare_stage_loras(model, refine_lora_stack, merge_cache=merge_cache, stage_label="Refine")
        out = _sample(refine_model, out, selected_sampler, refine_sigmas,
                      seed if refine_seed == -1 else refine_seed, selected_cfg,
                      selected_positive, selected_negative, video_only=True)
        return (original, out)


NODE_CLASS_MAPPINGS = {'VTSMiniMaxH3SplitSampler': VTSMiniMaxH3SplitSampler}
NODE_DISPLAY_NAME_MAPPINGS = {'VTSMiniMaxH3SplitSampler': 'Split Sampler VTS (MiniMax H3)'}
