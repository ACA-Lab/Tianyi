"""Transfer the pose in a second photograph to a portrait on two MetaX C500s."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

from diffusers.pipelines.qwenimage import pipeline_qwenimage_edit_plus

from tianyi.models.anypose import infer
from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import edit_rgb_pair
from tianyi.platforms.MUXI_C500.openfree_flux_pepe.infer import initial_noise

if __name__ == "__main__":
    with patch.object(pipeline_qwenimage_edit_plus, "randn_tensor", initial_noise):
        run_cli(
            infer.load_pipeline,
            partial(edit_rgb_pair, generator_device="cuda:0"),
            Path(infer.__file__).with_name("config.json"),
            __doc__,
            image_count=2,
        )
