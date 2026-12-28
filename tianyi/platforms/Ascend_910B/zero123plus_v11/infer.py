"""Generate six views of an object with Zero123++ v1.1 on Ascend 910B."""

from diffusers.models import vae

from tianyi.models.zero123plus_v11 import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.zero123plus_noise import device_stream, view_noise


def generate_views(pipeline, image_path, seed, steps, device):
    with view_noise(vae, seed, device_stream(seed)):
        return infer.generate(pipeline, image_path, seed, steps, device)


if __name__ == "__main__":
    use_fp32()
    infer.main(device="npu:0", view_generator=generate_views)
