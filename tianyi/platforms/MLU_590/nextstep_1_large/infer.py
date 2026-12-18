"""Generate images with NextStep-1-Large on MLU590."""

from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.nextstep_1_large.noise import flow_noise
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    import diffusers
    import transformers

    from tianyi.models.nextstep import load_pipeline as load_nextstep

    diffusers.utils.import_utils._xformers_available = False
    diffusers.utils.import_utils._peft_available = False
    diffusers.utils.USE_PEFT_BACKEND = False
    diffusers.utils.constants.USE_PEFT_BACKEND = False
    transformers.utils.import_utils._peft_available = False
    set_precision()
    torch.backends.cnnl.deterministic = True
    torch.set_num_threads(8)
    return load_nextstep(
        config,
        device="mlu:0",
        source="/opt/tianyi/nextstep-large",
        trust_remote_code=True,
    )


@torch.inference_mode()
def generate_image(pipe, prompt, *, seed, hw, **sampling):
    from tianyi.models.nextstep_1_large.infer import generate_image as generate

    height, width = hw
    tokens = (height // pipe.down_factor) * (width // pipe.down_factor)
    # Each token starts with one draw and consumes one more per flow step.
    draws = tokens * (1 + sampling["num_sampling_steps"])
    head = pipe.model.image_head
    head.noise = iter(torch.from_numpy(flow_noise(seed, draws)).to(head.device))
    return generate(pipe, prompt, seed=seed, hw=hw, **sampling)


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        load_pipeline,
        models / "nextstep_1_large/config.json",
        __doc__,
        generate=generate_image,
    )
