from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from core.models import emmdit_pipeline

from tianyi.models.nitro_e import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.Ascend_910B.ddpm_noise import Philox
from tianyi.platforms.Ascend_910B.device import use_fp32


@torch.inference_mode()
def generate(pipe, prompt, *, seed, **sampling):
    with patch.object(emmdit_pipeline, "randn_tensor", Philox(seed, 1).draw):
        return pipe(prompt=prompt, **sampling).images[0]


if __name__ == "__main__":
    use_fp32()
    run_cli(
        partial(infer.load_pipeline, device="npu:0"),
        Path(infer.__file__).with_name("config.json"),
        infer.__doc__,
        generate=generate,
    )
