"""Generate ImageNet samples with the two-step FACM sampler on Ascend 910B."""

import numpy as np
import torch
import torch_npu  # noqa: F401
from PIL import Image
from sampler import consistency_model_sampler

from tianyi.models.facm_stage2.infer import decode, load_components
from tianyi.models.imagenet_sampling import main
from tianyi.platforms.Ascend_910B.noise import normal_block, normal_double


def load_model():
    model, vae, mean, std = load_components()
    return model.to("npu:0"), vae, mean.double(), std.double()


@torch.inference_mode()
def generate(model, vae, mean, std, *, label, seed):
    torch.manual_seed(seed)
    torch.npu.manual_seed_all(seed)
    np.random.seed(seed)
    shape = (1, 32, 16, 16)
    # Keep the FP64 updates on CPU and run the denoiser and VA-VAE on the NPU.
    noise = torch.from_numpy(normal_block(seed, shape, 0))
    increments = [torch.from_numpy(normal_double(seed, shape, i)) for i in (1, 2)]
    latent = consistency_model_sampler(
        model,
        noise,
        torch.tensor([label], device="npu:0"),
        num_steps=2,
        cfg_scale=1.0,
        guidance_low=0.125,
        noises=increments,
    )
    return decode(vae, latent, mean, std)


if __name__ == "__main__":
    torch.npu.set_device(0)
    torch.npu.conv.allow_hf32 = torch.npu.matmul.allow_hf32 = True
    main(load_model, generate, __doc__, save=Image.Image.save)
