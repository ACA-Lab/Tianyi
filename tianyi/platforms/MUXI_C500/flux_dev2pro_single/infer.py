"""Generate images with the FLUX Dev2Pro Single transformer on MetaX C500."""

from pathlib import Path
from types import MethodType

from transformers.models.clip.modeling_clip import CLIPAttention, CLIPSdpaAttention

from tianyi.models.flux_dev2pro_single import infer
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    for layer in pipe.text_encoder.modules():
        if isinstance(layer, CLIPSdpaAttention):
            layer.forward = MethodType(CLIPAttention.forward, layer)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
