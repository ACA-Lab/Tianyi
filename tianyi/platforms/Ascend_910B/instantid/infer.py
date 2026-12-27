import torch

from tianyi.models.instantid import infer
from tianyi.platforms.Ascend_910B.ddpm_noise import Philox
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.sdxl import use_exact_geglu

DEVICE = "npu:0"


def load_pipeline(config, *, face_root):
    pipe, detector = infer.load_pipeline(config, face_root=face_root, device=DEVICE)
    use_exact_geglu(pipe.unet)
    use_exact_geglu(pipe.controlnet)
    return pipe, detector


def generate(runtime, request, sampling):
    pipe, _ = runtime
    scale = pipe.vae_scale_factor
    shape = (
        1,
        pipe.unet.config.in_channels,
        sampling["height"] // scale,
        sampling["width"] // scale,
    )
    latents = Philox(request["seed"], 1).draw(shape, device=DEVICE, dtype=torch.float16)
    infer.generate(runtime, request, sampling, latents=latents)


if __name__ == "__main__":
    use_fp32()
    torch.set_num_threads(4)
    infer.main(loader=load_pipeline, generate_image=generate)
