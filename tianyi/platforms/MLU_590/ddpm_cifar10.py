"""Use the qualified CIFAR-10 DDPM noise stream on MLU590."""

import numpy as np
import torch
from diffusers import DDPMPipeline, DDPMScheduler, UNet2DModel
from diffusers.pipelines.ddpm import pipeline_ddpm
from diffusers.schedulers import scheduling_ddpm

from tianyi.models.text_to_image import download_component
from tianyi.platforms.MLU_590.precision import set_precision

IMAGE_SHAPE = (1, 3, 32, 32)


def normal_noise(seed, counter):
    # The CUDA launch uses one Philox thread per FP32 image element.
    size = 3 * 32 * 32
    x = np.full(size, counter, dtype=np.uint64)
    y = np.zeros(size, dtype=np.uint64)
    z = np.arange(size, dtype=np.uint64)
    w = np.zeros(size, dtype=np.uint64)
    mask = (1 << 32) - 1
    key0, key1 = seed & mask, seed >> 32
    for _ in range(10):
        left, right = x * 0xD2511F53, z * 0xCD9E8D57
        x, y = (right >> 32) ^ y ^ key0, right & mask
        z, w = (left >> 32) ^ w ^ key1, left & mask
        key0 = (key0 + 0x9E3779B9) & mask
        key1 = (key1 + 0xBB67AE85) & mask

    # Only the first normal4 lane is used. NumPy approximates cuRAND's transform.
    scale = np.float32(2**-32)
    turn = np.float32(2 * np.pi * 2**-32)
    uniform = (x.astype(np.float64) * scale + scale / 2).astype(np.float32)
    angle = (y.astype(np.float64) * turn + turn / 2).astype(np.float32)
    radius = np.sqrt(np.float32(-2) * np.log(uniform))
    return (radius * np.sin(angle)).reshape(IMAGE_SHAPE)


class CIFAR10Pipeline(DDPMPipeline):
    def __call__(self, *, generator, num_inference_steps, **kwargs):
        pipeline_randn = pipeline_ddpm.randn_tensor
        scheduler_randn = scheduling_ddpm.randn_tensor
        seed = generator.initial_seed()
        counter = 0

        def draw(randn, shape, **options):
            nonlocal counter
            native = randn(shape, **options)
            if native.shape != IMAGE_SHAPE or native.dtype != torch.float32:
                raise ValueError(
                    "CIFAR-10 DDPM expects one FP32 32×32 RGB noise tensor"
                )
            noise = torch.from_numpy(normal_noise(seed, counter)).to(native.device)
            counter += 1
            return noise

        try:
            pipeline_ddpm.randn_tensor = lambda shape, **kw: draw(
                pipeline_randn, shape, **kw
            )
            scheduling_ddpm.randn_tensor = lambda shape, **kw: draw(
                scheduler_randn, shape, **kw
            )
            result = super().__call__(
                generator=generator, num_inference_steps=num_inference_steps, **kwargs
            )
        finally:
            pipeline_ddpm.randn_tensor = pipeline_randn
            scheduling_ddpm.randn_tensor = scheduler_randn
        if counter != num_inference_steps:
            raise RuntimeError(
                f"Expected {num_inference_steps} DDPM noise draws, got {counter}"
            )
        return result


def load_demo_pipeline(repo, revision, *, dtype, device):
    source = {"repo_id": repo, "revision": revision}
    unet = download_component(
        source, "unet", ["config.json", "diffusion_pytorch_model.bin"]
    )
    scheduler = download_component(source, "scheduler", ["scheduler_config.json"])
    return CIFAR10Pipeline(
        unet=UNet2DModel.from_pretrained(
            unet, torch_dtype=dtype, use_safetensors=False
        ),
        scheduler=DDPMScheduler.from_pretrained(scheduler),
    ).to(device)


def run(config_path, *, load_pipeline=None):
    from tianyi.models.unconditional_ddpm import run_cli

    set_precision()
    with torch.inference_mode():
        run_cli(
            config_path,
            device="mlu:0",
            pipeline_class=CIFAR10Pipeline,
            load_pipeline=load_pipeline,
            generator_device="mlu:0",
        )
