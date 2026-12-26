"""Generate images with TrinArt Derrida Characters v2 on MLU590."""

from pathlib import Path
from types import MethodType

from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/trinart_derrida/config.json"


def conv_with_bias(self, x):
    # Round the convolution to FP16 before adding the bias, as on A100.
    output = self._conv_forward(x, self.weight, None)
    return output + self.bias.view(1, -1, 1, 1)


def load_pipeline(config):
    pipe = load_sd15_single_file(config, upcast_vae=False, device="mlu:0")
    for layer in (pipe.unet.conv_in, pipe.vae.post_quant_conv):
        layer.forward = MethodType(conv_with_bias, layer)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
