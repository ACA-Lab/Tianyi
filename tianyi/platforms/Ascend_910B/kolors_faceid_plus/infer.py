"""Generate a portrait with Kolors FaceID Plus on Ascend 910B."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.image_to_image import run_cli
from tianyi.models.kolors_faceid_plus import infer
from tianyi.platforms.Ascend_910B.ddpm_noise import Philox
from tianyi.platforms.Ascend_910B.device import use_fp32

DEVICE = "npu:0"


def load_pipeline(config, *, face_root):
    pipe, detector = infer.load_pipeline(
        config, face_root=face_root, device=DEVICE, cpu_offload=False
    )
    pipe.face_clip_encoder.to(DEVICE)
    pipe.unet.to(DEVICE)
    return pipe, detector


def generate(runtime, request, sampling):
    pipe, _ = runtime
    shape = (
        1,
        pipe.unet.config.in_channels,
        sampling["height"] // pipe.vae_scale_factor,
        sampling["width"] // pipe.vae_scale_factor,
    )
    latents = Philox(request["seed"], 1).draw(
        shape, device=DEVICE, dtype=pipe.text_encoder.dtype
    )
    infer.generate(runtime, request, sampling, device=DEVICE, latents=latents)


if __name__ == "__main__":
    use_fp32()
    with TemporaryDirectory() as directory:
        run_cli(
            partial(load_pipeline, face_root=Path(directory)),
            generate,
            Path(infer.__file__).with_name("config.json"),
            __doc__,
        )
