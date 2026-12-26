"""Run SiT on the NPU and integrate its FP64 trajectory on the CPU."""

from functools import partial
from itertools import count

import numpy as np
import torch
import torch_npu  # noqa: F401
from internal_guidance.samplers import euler_maruyama_ig_sampler

from tianyi.models.imagenet_sampling import main
from tianyi.models.sit_xl_internal_guidance.infer import load_model, save
from tianyi.platforms.Ascend_910B.noise import normal_block, philox_words


def step_noise(seed, counter, shape):
    a, b, c, d = philox_words(seed, np.arange(np.prod(shape)), counter)
    left = a ^ (b << 21)
    right = c ^ (d << 21)
    radius = np.sqrt(-2 * np.log((left.astype(np.float64) + 0.5) * 2**-53))
    angle = (right.astype(np.float64) + 0.5) * (2**-52 * np.pi)
    return torch.from_numpy((radius * np.sin(angle)).reshape(shape))


@torch.inference_mode()
def generate(model, vae, sampling, *, label, seed):
    torch.manual_seed(seed)
    latent = torch.from_numpy(normal_block(seed, (1, 4, 32, 32), 0))
    steps = count(1)

    def draw(*shape):
        return step_noise(seed, next(steps), shape)

    def predict(x, t, y):
        velocity, guidance, _ = model(
            x.to(vae.device), t.to(vae.device), y.to(vae.device)
        )
        return velocity.cpu(), guidance.cpu()

    sample = euler_maruyama_ig_sampler(
        draw, predict, latent, torch.tensor([label]), **sampling
    )
    image = vae.decode(sample.float().to(vae.device) / 0.18215).sample.cpu()
    return (
        (255 * (image + 1) / 2)
        .clamp(0, 255)
        .permute(0, 2, 3, 1)
        .to(torch.uint8)
        .numpy()[0]
    )


if __name__ == "__main__":
    torch.npu.set_device(0)
    torch.npu.conv.allow_hf32 = torch.npu.matmul.allow_hf32 = True
    main(partial(load_model, device="npu:0"), generate, __doc__, save=save)
