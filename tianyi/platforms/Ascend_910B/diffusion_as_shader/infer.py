"""Render each clip in a separate NPU process."""

from tianyi.models.diffusion_as_shader import infer


def generate(request, checkpoint, geometry, sampling):
    import torch

    from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
    from tianyi.platforms.Ascend_910B.device import use_fp32

    use_fp32()
    torch.set_num_threads(4)
    with cpu_generator():
        infer.generate(request, checkpoint, geometry, sampling)


if __name__ == "__main__":
    infer.main(generate)
