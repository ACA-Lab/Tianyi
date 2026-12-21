"""Match the LTX-2.3 Soft Enhance LoRA merges and video projections on C500."""

from functools import partial

import torch
from comfy import lora, ops
from comfy.ldm.lightricks.av_model import LTXAVModel
from comfy.model_patcher import ModelPatcher

from tianyi.platforms.MUXI_C500._matmul import matmul
from tianyi.platforms.MUXI_C500.ltx23_soft_enhance import projections

NODE_CLASS_MAPPINGS = {}
LTXAV_LIMIT = int(32644.01 * 1024**2)
QKV = {f"diffusion_model.transformer_blocks.0.attn1.to_{key}.weight" for key in "qkv"}
load = ModelPatcher.load
merge = lora.calculate_weight
init = LTXAVModel.__init__


def load_ltxav(
    self,
    device_to=None,
    lowvram_model_memory=0,
    force_patch_weights=False,
    full_load=False,
):
    # The resident set determines which LoRAs ComfyUI merges before sampling.
    if type(self.model).__name__ == "LTXAV" and torch.device(device_to).type == "cuda":
        if lowvram_model_memory < LTXAV_LIMIT:
            raise RuntimeError(
                "Insufficient C500 memory for the Soft Enhance LoRA partition"
            )
        lowvram_model_memory = LTXAV_LIMIT
        full_load = False
    return load(self, device_to, lowvram_model_memory, force_patch_weights, full_load)


def merge_qkv(patches, weight):
    # Accumulate both LoRAs in FP16 and cast back to BF16 after the second.
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        result = weight.cpu().clone()
        for strength, adapter, *_ in patches:
            up, down = adapter.weights[:2]
            delta = torch.mm(up.cpu().flatten(1).float(), down.cpu().flatten(1).float())
            result.add_((delta * strength).half())
        return result.bfloat16().to(weight.device)
    finally:
        torch.set_num_threads(threads)


def merge_lora(
    patches, weight, key, intermediate_dtype=torch.float32, original_weights=None
):
    if key in QKV and weight.dtype == torch.float16:
        return merge_qkv(patches, weight)
    if intermediate_dtype == torch.bfloat16:
        if key == "diffusion_model.patchify_proj.weight":
            strength, adapter = patches[0][:2]
            up, down = adapter.weights[:2]
            delta = torch.mm(up.cpu().flatten(1), down.cpu().flatten(1))
            return weight.add_(strength * delta.to(weight.device))
        if key == "diffusion_model.adaln_single.emb.timestep_embedder.linear_1.weight":
            strength, adapter = patches[0][:2]
            up, down = adapter.weights[:2]
            delta = matmul(up, down).bfloat16()
            return weight.add_((strength * delta).to(weight.device))
    return merge(patches, weight, key, intermediate_dtype, original_weights)


def linear(layer, project, x):
    ops.run_every_op()
    if layer.comfy_cast_weights or layer.weight_function or layer.bias_function:
        with ops.CastBiasWeightContext(layer, x, offloadable=True) as (weight, bias):
            return project(x, weight, bias)
    return project(x, layer.weight, layer.bias)


def second_projection(x, weight, bias):
    merged, _ = projections.modulation_weights(
        "adaln_single.emb.timestep_embedder.linear_2"
    )
    return projections.project(x, merged, bias)


def init_ltxav(self, *args, **kwargs):
    init(self, *args, **kwargs)
    for layer in (self.patchify_proj, self.audio_patchify_proj):
        layer.forward = partial(linear, layer, projections.patchify)
    for block in self.transformer_blocks:
        gate = block.attn1.to_gate_logits
        gate.forward = partial(linear, gate, projections.gate)

    video = self.adaln_single
    video.emb.time_proj.forward = projections.time_basis
    embed = video.emb.timestep_embedder
    embed.linear_1.forward = partial(linear, embed.linear_1, projections.project)
    embed.linear_2.forward = partial(linear, embed.linear_2, second_projection)
    video.linear.register_forward_hook(projections.video_modulation)
    self.prompt_adaln_single.register_forward_hook(projections.prompt_modulation)


ModelPatcher.load = load_ltxav
lora.calculate_weight = merge_lora
LTXAVModel.__init__ = init_ltxav
