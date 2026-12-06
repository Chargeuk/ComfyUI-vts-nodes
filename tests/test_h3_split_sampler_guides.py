"""Small CPU tests for standard H3 refinement guide resolution checks."""

import logging
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'py'))
from comfy.cli_args import args
args.cpu = True
from comfy.nested_tensor import NestedTensor
import VTS_H3SplitSampler as node


def latent(h, w):
    return {'samples': NestedTensor((torch.zeros(1, 24, 2, h, w), torch.zeros(1, 32, 2, 9)))}


def condition(*guides, refs=None):
    metadata = {'minimax_keyframes': list(guides)}
    if refs is not None:
        metadata['minimax_refs'] = refs
    return [[torch.zeros(1), metadata]]


def guide(h, w, frame=0, frames=1):
    return {'latent': torch.zeros(1, 24, frames, h, w), 'resolved_frame_index': frame}


@pytest.fixture
def setup(monkeypatch):
    draft, upscaled = latent(4, 4), latent(5, 7)
    calls = []
    monkeypatch.setattr(node, 'prepare_stage_loras', lambda model, *a, **k: (calls.append(('loras', k)) or model, None))
    def sample(model, input_latent, sampler, sigmas, seed, cfg, positive, negative, *a, **kwargs):
        calls.append(('sample', kwargs.get('video_only', False), positive, negative))
        return upscaled if kwargs.get('video_only') else draft
    monkeypatch.setattr(node, '_sample', sample)
    monkeypatch.setattr(node.MiniMaxH3LatentUpscaleWithModel, 'execute', lambda *a: (upscaled,))
    params = dict(model=SimpleNamespace(model_options={}), positive=condition(), negative=condition(),
                  latent_image=draft, sampler=object(), sigmas=torch.tensor([1., .5, 0.]),
                  split_step=1, seed=1, cfg=2., upscale_and_refine=True, upscale_model=object(),
                  upscale_width=128, upscale_height=96, refine_sigmas=torch.tensor([.5, 0.]))
    def run(**changes):
        call = dict(params, **changes)
        return node.VTSMiniMaxH3SplitSampler.sample._vts_latent_original(node.VTSMiniMaxH3SplitSampler(), **call)
    return run, calls, draft, upscaled


def test_inherited_mismatched_guide_reports_entry_and_frame_before_refine(setup, caplog):
    run, calls, _, _ = setup
    positive = [[torch.zeros(1), {}], [torch.zeros(1), {'minimax_keyframes': [guide(4, 4, 17)]}]]
    with caplog.at_level(logging.ERROR), pytest.raises(ValueError) as exc:
        run(positive=positive)
    message = str(exc.value)
    for text in ('positive', 'inherited draft positive', 'entry 1', 'image keyframe/guide 0',
                 'resolved_frame_index=17', '4×4', '6×8', 'refine_positive', 'Re-encode'):
        assert text in message
    assert message in caplog.text
    assert [call[0] for call in calls] == ['loras', 'sample']


def test_explicit_matching_guides_override_inherited_and_allow_other_references(setup):
    run, calls, draft, upscaled = setup
    explicit = condition(guide(6, 8, frames=2), {'audio_latent': torch.zeros(1, 32, 2, 9), 'resolved_frame_index': 8},
                         refs=[{'kind': 'image', 'latent': torch.zeros(1, 24, 1, 4, 4)}])
    original, refined = run(positive=condition(guide(4, 4)), refine_positive=explicit)
    assert original is draft and refined is upscaled
    assert calls[-1][1] is True and calls[-1][2] is explicit


def test_wrong_explicit_guide_and_same_area_wrong_shape_are_rejected(setup):
    run, _, _, _ = setup
    with pytest.raises(ValueError, match='refine_positive') as exc:
        run(refine_positive=condition(guide(8, 6, frames=3)))
    assert 'video keyframe/guide' in str(exc.value) and '8×6' in str(exc.value) and '6×8' in str(exc.value)


def test_negative_active_rejected_and_cfg_one_warns(setup, caplog):
    run, calls, _, upscaled = setup
    negative = condition(guide(4, 4, frame=2))
    with pytest.raises(ValueError, match='refine_negative'):
        run(refine_negative=negative)
    calls.clear()
    with caplog.at_level(logging.WARNING):
        _, result = run(refine_negative=negative, refine_cfg=1.0)
    assert result is upscaled
    assert 'negative' in caplog.text and 'appears inactive at CFG 1' in caplog.text
    assert calls[-1][1] is True


@pytest.mark.parametrize('reason', ['flag', 'cfgpp'])
def test_cfg_one_known_active_negative_is_rejected(setup, reason):
    run, _, _, _ = setup
    changes = {'refine_cfg': 1.0, 'refine_negative': condition(guide(4, 4))}
    if reason == 'flag':
        changes['model'] = SimpleNamespace(model_options={'disable_cfg1_optimization': True})
    else:
        changes['refine_sampler'] = SimpleNamespace(sampler_function=node.k_diffusion_sampling.sample_res_multistep_cfg_pp,
                                                    extra_options={})
    with pytest.raises(ValueError, match='negative'):
        run(**changes)


@pytest.mark.parametrize('mode', ['disabled', 'zero_denoise'])
def test_invalid_guides_are_ignored_when_refinement_is_skipped(setup, mode):
    run, calls, draft, upscaled = setup
    changes = {'positive': condition(guide(4, 4))}
    if mode == 'disabled':
        changes['upscale_and_refine'] = False
    else:
        changes.update(refine_sigmas=None, refine_denoise=0)
    original, result = run(**changes)
    assert original is draft
    assert result is (None if mode == 'disabled' else upscaled)
    assert [call[0] for call in calls] == ['loras', 'sample']
