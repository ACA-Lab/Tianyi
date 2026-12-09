"""Generate class-conditioned images with JiT-B FD-SIM on MetaX C500."""

import torch
from utils.sampling_util import generate_images

from tianyi.models.jit_b_fd_sim import infer
from tianyi.platforms.MUXI_C500._philox import float32_normal


def sample(args, model, labels, cfg):
    shape = (len(labels), 3, model.img_size, model.img_size)
    # The shared runner reseeds before each image. Match the A100 first draw.
    noise = float32_normal(torch.cuda.initial_seed(), 0, shape, fused_rounding=True)
    latents = model.noise_scale * torch.from_numpy(noise).to(labels.device)
    return generate_images(args, model, labels=labels, cfg=cfg, z_t=latents)


if __name__ == "__main__":
    infer.generate_images = sample
    infer.main()
