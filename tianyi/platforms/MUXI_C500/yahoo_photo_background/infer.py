"""Generate photo backgrounds with Yahoo ControlNet on MetaX C500."""

from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import CLIPTextConfig, CLIPTextModel
from yahoo_pipeline import StableDiffusionControlNetInpaintPipeline

from tianyi.models.image_to_image import run_cli
from tianyi.models.yahoo_photo_background import infer


def load_pipeline(config):
    torch.set_num_threads(4)
    root = Path(
        snapshot_download(
            config["repo_id"], revision=config["revision"], ignore_patterns=["*.bin"]
        )
    )
    # Load CLIP directly from Yahoo's FP32 tensors with the MACA Transformers build.
    encoder = root / "text_encoder"
    text_encoder = CLIPTextModel(CLIPTextConfig.from_pretrained(encoder))
    text_encoder.load_state_dict(load_file(encoder / "model.safetensors"))
    pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
        root,
        text_encoder=text_encoder.eval(),
        torch_dtype=torch.float32,
        use_safetensors=True,
        safety_checker=None,
        requires_safety_checker=False,
    )
    return pipe.to("cuda")


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
