"""SkyReels-A1 sampling on MLU590."""

import torch
import torch_mlu  # noqa: F401

from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise


def configure(seed):
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    torch.backends.cnnl.benchmark = False
    torch.backends.cnnl.deterministic = False
    torch.set_float32_matmul_precision("highest")
    return torch.Generator(device="mlu:0").manual_seed(seed)


def install_noise(generator):
    # Only the VAE posterior and the initial video latents use this generator.
    native = torch.randn
    counter = 0

    def draw(*args, **kwargs):
        nonlocal counter
        result = native(*args, **kwargs)
        if kwargs.get("generator") is not generator:
            return result
        count = result.numel()
        noise = normal_noise(generator.initial_seed(), counter, count)
        threads = min((count + 255) // 256, 108 * 8) * 256
        counter += (count + 4 * threads - 1) // (4 * threads)
        return (
            torch.from_numpy(noise).view_as(result).to(result.dtype).to(result.device)
        )

    torch.randn = draw
