"""Upscale an RGB-D pair to 512 × 512 with Intel LDM3D-SR."""

from tianyi.models.ldm3d_sr import infer
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_model():
    use_fp32()
    return infer.load_model(device="npu:0")


def run(main):
    # The VAE posterior and initial latent draw from the same CPU generator.
    with cpu_generator():
        main(load=load_model)


if __name__ == "__main__":
    run(infer.main)
