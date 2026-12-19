"""Generate a 225-frame clip with LightX2V Wan2.1 CausVid on MLU590."""

import math

import torch

from tianyi.models.lightx2v_wan21_causvid.infer import generate, main
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.wan_rotary import phases


def prepare_latents(self, target_shape, dtype=torch.float32):
    # Initialization and all 19 block resets share one generator per clip.
    noise, self.offset = normal_noise(
        self.generator.initial_seed(), math.prod(target_shape), self.offset
    )
    noise += 0.0  # Match the sign of zero in torch.randn on A100.
    self.latents = torch.from_numpy(noise).view(target_shape).to(self.device, dtype)


def generate_mlu(checkpoint, negative_prompt, request):
    set_precision()
    torch.set_grad_enabled(False)
    from lightx2v.models.networks.wan.infer.causal import transformer_infer
    from lightx2v.models.networks.wan.infer.utils import apply_rotary_emb
    from lightx2v.models.schedulers.wan.causal.scheduler import WanCausalScheduler

    def rotate(x, freqs):
        return apply_rotary_emb(x.cpu(), freqs).to(x.device)

    def frequencies(c, grid_sizes, freqs, start_frame=0):
        return phases(freqs, *grid_sizes[0].tolist(), start_frame)

    transformer_infer.apply_rotary_emb = rotate
    transformer_infer.compute_freqs_causal = frequencies
    WanCausalScheduler.offset = 0
    WanCausalScheduler.prepare_latents = prepare_latents
    generate(checkpoint, negative_prompt, request)


if __name__ == "__main__":
    main(generate_mlu)
