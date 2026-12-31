"""Keep the original rotary arithmetic and FP8 values on Ascend 910B."""

from contextlib import contextmanager

import torch
from torch.nn import functional

_native_pad = functional.pad


def pad(input, pad, mode="constant", value=None):
    if mode != "reflect" or input.device.type != "npu":
        return _native_pad(input, pad, mode, value)
    output = input
    for offset, (before, after) in enumerate(zip(pad[::2], pad[1::2])):
        if not before and not after:
            continue
        dim = output.ndim - 1 - offset
        length = output.shape[dim]
        if before >= length or after >= length:
            raise ValueError(
                f"Invalid reflection padding {pad} for {tuple(input.shape)}"
            )
        left = torch.arange(before, 0, -1, device=output.device)
        middle = torch.arange(length, device=output.device)
        right = torch.arange(length - 2, length - 2 - after, -1, device=output.device)
        output = output.index_select(dim, torch.cat((left, middle, right)))
    return output


@contextmanager
def keep_fp8_on_host(hooks):
    # The refiner calls .to(device) on entire blocks, including their FP8 leaves.
    saved = {module: module._parameters for module, _ in hooks}
    try:
        for module in saved:
            module._parameters = {}
        yield
    finally:
        for module, parameters in saved.items():
            module._parameters = parameters


def stage_layer(module, hook, device):
    """Cast the FP8 weights on CPU and keep only the active layer on the NPU."""
    weights = module._parameters

    def load(layer, *args, **kwargs):
        layer._parameters = {
            name: torch.nn.Parameter(
                weight.detach().to(hook.compute_dtype).to(device),
                requires_grad=weight.requires_grad,
            )
            if weight is not None
            else None
            for name, weight in weights.items()
        }
        return args, kwargs

    def release(layer, output):
        layer._parameters = weights
        return output

    hook.fn_ref.pre_forward = load
    hook.fn_ref.post_forward = release


def install():
    # aclnnRmsNorm requires a scale even for unweighted layers.
    from diffusers.models import normalization

    normalization.is_torch_npu_available = lambda: False
    from diffusers.hooks.layerwise_casting import LayerwiseCastingHook
    from diffusion.model.nets import sana_camctrl_blocks, sana_gdn_blocks
    from diffusion.refiner.diffusers_ltx2_refiner import DiffusersLTX2Refiner

    camera_rope = sana_camctrl_blocks._apply_complex_rope
    gdn_rope = sana_gdn_blocks._apply_rotary_emb
    move_video_modules = DiffusersLTX2Refiner.move_video_modules

    def apply_camera_rope(hidden_states, freqs, inverse=False):
        device = hidden_states.device
        if device.type == "npu":
            return camera_rope(hidden_states.cpu(), freqs.cpu(), inverse=inverse).to(
                device
            )
        return camera_rope(hidden_states, freqs, inverse=inverse)

    def apply_gdn_rope(hidden_states, freqs):
        device = hidden_states.device
        if device.type == "npu":
            contiguous = hidden_states.cpu().swapaxes(2, 3).contiguous().swapaxes(2, 3)
            return gdn_rope(contiguous, freqs.cpu()).to(device)
        return gdn_rope(hidden_states, freqs)

    def video_casting_hooks(transformer):
        module_groups = [
            (
                transformer,
                (
                    "proj_in",
                    "caption_projection",
                    "time_embed",
                    "rope",
                    "norm_out",
                    "proj_out",
                ),
            )
        ]
        module_groups.extend(
            (block, ("norm1", "attn1", "norm2", "attn2", "norm3", "ff"))
            for block in transformer.transformer_blocks
        )
        modules = set()
        for parent, names in module_groups:
            for name in names:
                child = getattr(parent, name, None)
                if isinstance(child, torch.nn.Module):
                    modules.update(child.modules())
        for module in transformer.modules():
            if module in modules:
                for hook in getattr(
                    getattr(module, "_diffusers_hook", None), "hooks", {}
                ).values():
                    if isinstance(hook, LayerwiseCastingHook):
                        yield module, hook

    def move(self, device):
        hooks = list(video_casting_hooks(self.transformer))
        if torch.device(device).type == "npu":
            with keep_fp8_on_host(hooks):
                move_video_modules(self, device)
            for module, hook in hooks:
                stage_layer(module, hook, device)
        else:
            for _, hook in hooks:
                hook.fn_ref.pre_forward = hook.pre_forward
                hook.fn_ref.post_forward = hook.post_forward
            move_video_modules(self, device)

    functional.pad = pad
    sana_camctrl_blocks._apply_complex_rope = apply_camera_rope
    sana_gdn_blocks._apply_rotary_emb = apply_gdn_rope
    DiffusersLTX2Refiner.move_video_modules = move
