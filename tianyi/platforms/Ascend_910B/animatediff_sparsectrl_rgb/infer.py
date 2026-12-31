import json
from pathlib import Path
from unittest.mock import patch

from diffusers.models.autoencoders import vae

from tianyi.models.animatediff_sparsectrl_rgb import infer
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import PhiloxNoise, sfu_pair


def main():
    use_fp32()
    config = Path(infer.__file__).with_name("config.json")
    # The reference images share one stream. Diffusion restarts at each request's seed.
    posterior = PhiloxNoise(
        json.loads(config.read_text())["posterior_seed"], pair=sfu_pair
    )

    def sample(shape, *, generator, device, dtype):
        return posterior(shape, device=device, dtype=dtype)

    with cpu_generator(), patch.object(vae, "randn_tensor", sample):
        run_cli(
            infer.load_pipeline,
            config,
            image_conditioned=True,
            prepare_condition=infer.conditioning_frames,
            device="npu:0",
            placement_override="resident",
        )


if __name__ == "__main__":
    main()
