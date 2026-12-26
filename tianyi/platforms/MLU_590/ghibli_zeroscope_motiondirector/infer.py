"""Generate Ghibli Zeroscope clips with MotionDirector on MLU590."""

import json
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from tianyi.models.video_diffusion import read_requests, write_rounded_video
from tianyi.platforms.MLU_590.cuda_initial_noise import initial_noise
from tianyi.platforms.MLU_590.precision import set_precision


@contextmanager
def replace_prior_noise(seed):
    native = torch.randn_like

    def sample(tensor, *, dtype):
        if tensor.shape != (1, 4, 16, 64, 64) or dtype != torch.float16:
            raise ValueError("Unexpected MotionDirector noise shape or dtype")
        # Advance the native generator before substituting the A100 layout.
        torch.randn_like = native
        native(tensor, dtype=dtype)
        with torch.autocast("mlu", enabled=False):
            return initial_noise(
                seed, tensor.shape, tensor.device, dtype=dtype
            ).as_strided(tensor.shape, (262144, 4096, 16384, 64, 1))

    torch.randn_like = sample
    try:
        yield
    finally:
        torch.randn_like = native


def main():
    requests = read_requests(__doc__)
    sys.modules.update(deepspeed=None, transformer_engine=None)

    from diffusers.utils import import_utils

    import_utils._flash_attn_available = False
    import_utils._flash_attn_3_available = False
    import_utils._xformers_available = False
    set_precision()
    from utils.infer_utils.latent_utils import prepare_input_latents

    from tianyi.models.ghibli_zeroscope_motiondirector.infer import load_pipeline

    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    models = Path(__file__).resolve().parents[3] / "models"
    config = json.loads(
        (models / "ghibli_zeroscope_motiondirector/config.json").read_text()
    )
    pipe, cached_latents = load_pipeline(config, device="mlu:0")
    sampling = config["sampling"]
    for request in requests:
        seed = request["seed"]
        torch.manual_seed(seed)
        with torch.inference_mode(), torch.autocast("mlu", dtype=torch.float16):
            with replace_prior_noise(seed):
                latents = prepare_input_latents(
                    pipe,
                    1,
                    sampling["num_frames"],
                    sampling["height"],
                    sampling["width"],
                    str(cached_latents),
                    config["noise_prior"],
                    "mlu:0",
                )
            frames = pipe(
                prompt=[request["prompt"]],
                negative_prompt=[config["negative_prompt"]],
                latents=latents,
                generator=torch.Generator("cpu").manual_seed(seed),
                **sampling,
            ).frames[0]
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        write_rounded_video(np.asarray(frames, dtype=np.float32), output, config["fps"])


if __name__ == "__main__":
    main()
