# MiniMax H3 Split Sampler IC

Split Sampler IC VTS (MiniMax H3) runs the existing two-stage H3 draft sampler and can then upscale and refine the video latent with the Open-H3 IC adapters. It takes one incoming MODEL; the IC pass reuses that model and its loaded weights. It does not load a second transformer. The original audio latent is carried through unchanged.

The node has two LATENT outputs:

- original_latent: the completed two-stage draft.
- upscaled_latent: the upscaled and IC-refined result when enabled; otherwise None.

## Wiring

Connect the same inputs used by Split Sampler VTS (MiniMax H3): H3 MODEL, positive and negative CONDITIONING, native nested H3 LATENT, SAMPLER, complete SIGMAS, split step, seed and CFG. The latent must contain the H3 video and audio tensors together. Connect the stage-one and stage-two LoRA stacks if the draft uses them.

Set upscale_and_refine to true and also connect:

- clip: the H3 Qwen text/vision encoder used for the reference prompt.
- video_vae: the H3 video VAE used to decode the draft into IC reference frames.
- upscale_model: the learned H3 latent upscaler.
- audio_mode: choose Silence (the default) or Original draft audio.
- silence_path: select the silent-audio latent file used only in Silence mode.
- ic_lora and lms_lora: select the IC and LMS adapters from their dropdowns.
- hyperflow_lora, timestep_cache, and usually timestep_source when Published recipe — HyperFlow is selected.

In Silence mode, silence_path supplies silent audio as refinement context. The official asset is BF16 audio_latents with shape [2, 32, 207]; the node converts that layout for native H3 and truncates it to the draft duration. If longer silence is needed, the connected audio_vae encodes it. Original draft audio mode uses a protected copy of the draft audio as context and does not use a silence file or audio VAE. Both modes preserve the original soundtrack unchanged.

For a first wiring check, connect original_latent to the normal H3 decode/save path and keep upscaled_latent separate. The repository's VAE Decode VTS (Fast H3) wraps the optional Open-H3-Regenerate fast decoder and supports the VTS tensor or disk-image output modes. The separate decoder package must be installed and enabled for that node.

## Refinement settings

refinement_sigma_schedule selects one of three modes:

- Built-in IC — 3 steps (up3): the published three-step upscale schedule.
- Built-in IC — 4 steps (up4): the published four-step schedule.
- Custom — SIGMAS input: uses the connected refine_sigmas; step count is its length minus one. Custom values must be finite, positive evaluated sigmas. Other computable schedules are experimental and may reduce quality.

Refinement uses Euler sampling at CFG 1. The native H3 video and audio time shifts are both set to 12. In either audio_mode, the original draft soundtrack remains unchanged during sampling and in both outputs; the selected mode controls refinement context. Lip-sync quality has not been validated. refine_seed defaults to -1, which reuses the draft seed. refine_prompt adds optional scene detail to the automatic IC instruction. upscale_width and upscale_height are output dimensions in pixels and must be positive multiples of 32.

additional_ic_acceleration controls the HyperFlow choice. Published recipe — HyperFlow applies the HyperFlow LoRA and its prepared timestep projections. No additional HyperFlow — experimental skips both. A Turbo checkpoint may still contain baked acceleration; selecting the experimental mode does not remove baked Turbo. Compare both options on the model in use. The published option can also be useful with Turbo models.

strength_ic=0 disables the IC adapter only. It does not disable HyperFlow or LMS. strength_lms=0 disables LMS. The LMS AdaLN curve weights use their own canonical reference coordinates; the node looks for a compatible stock Ref2VA basis automatically. canonical_basis_path can point to a different finite [grid, 8] adaln_t_table when using a compatible LMS fine-tune. There is no approved-model hash list; choose a table that matches the adapter's coordinates.

## Registered model selections

The file dropdowns list files and folders relative to registered ComfyUI model folders. LoRAs can be stored in any configured loras folder, including external model roots. The auxiliary IC assets use these locations under models:

- models/h3_ic/silence/  — silent-audio latent; select silence_audio_124f.safetensors.
- models/h3_ic/reference/  — prepared reference pack or index for generating timestep data; select its filename in timestep_source.
- models/h3_ic/timesteps/  — prepared cache directories; select the directory name in timestep_cache.

audio_mode defaults to Silence. The silence_path dropdown defaults to silence_audio_124f.safetensors; that file is used only in Silence mode. Other dropdown defaults are default for timestep_cache when that cache folder exists, Auto for timestep_source, and Auto for canonical_basis_path. The IC, HyperFlow and LMS adapter dropdowns default to their official files when available; otherwise their value is None. Auto for timestep_source uses a matching prepared cache and needs no reference pack when that cache is complete. Select a reference pack to prepare or refresh cache data. Keep the source pack while preparing; it can be removed after the cache is complete. Built-in schedules can be prepared together with --schedule both. Custom sigma schedules need a cache prepared for the exact sigma values.

Use individual files from the official model repositories; do not download a whole repository just to install these assets.

| File | Destination / dropdown value | Download |
|---|---|---|
| open_h3_regenerate_2k_ic_lora.safetensors | download to a configured loras folder; choose the file by name as ic_lora | [Official IC LoRA](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K-IC/resolve/54a7104b204fb46486cf85c2f600942118186d57/lora/open_h3_regenerate_2k_ic_lora.safetensors) |
| minimax_h3_hyperflow_8step_v1.0.safetensors | download to a configured loras folder; choose the file by name as hyperflow_lora | [Official HyperFlow LoRA](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K-IC/resolve/54a7104b204fb46486cf85c2f600942118186d57/lora/minimax_h3_hyperflow_8step_v1.0.safetensors) |
| minimax_h3_lms_v1.0_r64.safetensors | download to a configured loras folder; choose the file by name as lms_lora | [Official LMS LoRA](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K-IC/resolve/54a7104b204fb46486cf85c2f600942118186d57/lora/minimax_h3_lms_v1.0_r64.safetensors) |
| silence_audio_124f.safetensors | models/h3_ic/silence/; select silence_audio_124f.safetensors | [Official silence latent](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K-IC/resolve/54a7104b204fb46486cf85c2f600942118186d57/assets/silence_audio_124f.safetensors) |

The incoming model, Qwen text encoder, H3 video VAE, learned latent upscaler and (for longer silence) H3 audio VAE are existing workflow assets. They are not loaded a second time by this node. Example upstream sources are the [Comfy-Org MiniMax-H3 files](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main) and the [H3 latent upscaler repository](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler).

## Preparing HyperFlow timestep data

The published HyperFlow recipe needs projected timestep data from the original reference transformer. The native pruned INT8 model is not that source. Use the preparation CLI once per HyperFlow/sigma schedule, from the ComfyUI root and with ComfyUI's Python environment:

    python custom_nodes/ComfyUI-vts-nodes/scripts/prepare_h3_ic_time.py --hyperflow models/loras/minimax-h3/minimax_h3_hyperflow_8step_v1.0.safetensors --source models/h3_ic/reference/h3-ic-reference.safetensors --cache-dir models/h3_ic/timesteps/default --schedule both --fetch-reference

--fetch-reference explicitly fetches selected reference tensors by validated HTTP byte ranges (about 26 GB of transfer). It writes a compact prepared reference pack at the --source path, not a full model. Keep the prepared pack during preparation and retain the timestep cache for inference. Once a complete cache exists, the original reference pack can be moved or deleted; inference can use the matching cache without the source. For cache-only CLI preparation, pass an empty source value (--source "").

--schedule both prepares the built-in up3 and up4 caches. Use --schedule custom --custom-sigmas '[1.0, 0.8, 0.4, 0.0]' (or a JSON/safetensors file) to prepare a custom schedule. Custom cache identity includes the exact evaluated sigma values and adapter/reference content; prepare a new cache when either changes. The custom sigma input used by the node must match the cache schedule. No timestep source or cache is needed in the no-additional-HyperFlow mode.

A source pack is approximately 26 GB, and the generated projection cache also needs disk space. Keep cache output under a directory in models/h3_ic/timesteps/ and keep the cache directory intact. The program reports the actual tensor-processing progress and cache hit status. It does not download automatically from the node or silently approximate missing data.

## Adapter memory behavior

FFN adapter updates are processed in 4,096-row chunks to bound temporary activation memory. Converted adapter factors are created lazily and scoped to each transformer block, then released when block processing returns, raises an error, or is cancelled. Compatible quantized fused FFN execution is preserved, and existing patches from other extensions remain installed.

## Limits and troubleshooting

- IC refinement requires batch size one and an H3 model with native reference conditioning. The vision/text embedding is run through the native H3 token refiner before sampling.
- The public IC recipe was designed around a 124-frame reference. Longer clips are attempted in full and produce a warning; the node does not truncate the context. Longer-context quality and memory use are not established.
- In Silence mode, the supplied silence latent covers up to 207 audio latent steps; longer clips need a connected audio VAE to encode more silence. Original draft audio mode uses neither. Lip-sync quality is untested.
- IC, HyperFlow and LMS are separate adapters. Setting one strength to zero affects only that adapter, subject to the HyperFlow mode choice above.
- Without the required IC assets or a matching HyperFlow cache, enabled refinement fails with a clear error. There is no fake fallback. Disable upscale_and_refine to run only the unchanged two-stage draft path.
- The node executes the draft and refinement together. Changing its IC inputs or settings reruns the draft on the next execution.
- Focused CPU integration and the full-size real-assets neutral refinement were validated separately. See [H3 IC memory validation](H3_IC_MEMORY_VALIDATION.md) for dynamic patcher verification, measured sampling memory, step timings, and the synthetic adapter microbenchmarks. The full proof used a zero-latent draft and headless NoPreviews; it validates execution and resource use, not visual quality with production prompts or clips.

## Example

See [examples/h3_split_sampler_ic.json](../examples/h3_split_sampler_ic.json) for the API-format node configuration and wiring contract. It is a focused node fragment to merge into an existing H3 API prompt, not a complete runnable prompt or a drag-and-drop frontend workflow.
