"""Transfer a fixed reference pose with FLUX.1 Kontext on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

import peft.tuners.lora.model as lora
from diffusers.pipelines.flux import pipeline_flux_kontext

from tianyi.models.image_to_image import run_cli
from tianyi.models.refcontrol_pose_kontext_lora import infer
from tianyi.platforms.MUXI_C500.openfree_flux_pepe.infer import initial_noise

if __name__ == "__main__":
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    with patch.object(pipeline_flux_kontext, "randn_tensor", initial_noise):
        run_cli(
            infer.prepare_pose,
            infer.edit_pose,
            Path(infer.__file__).with_name("config.json"),
            __doc__,
        )
