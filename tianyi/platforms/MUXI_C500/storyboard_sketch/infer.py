"""Generate Storyboard Sketch images with SDXL on MetaX C500."""

from unittest.mock import patch

from diffusers.pipelines.stable_diffusion_xl import pipeline_stable_diffusion_xl
from peft.tuners.lora import model as lora

from tianyi.models.storyboard_sketch.infer import main
from tianyi.platforms.MUXI_C500.proteus_v0_1.infer import draw_noise

if __name__ == "__main__":
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    with patch.object(pipeline_stable_diffusion_xl, "randn_tensor", draw_noise):
        main()
