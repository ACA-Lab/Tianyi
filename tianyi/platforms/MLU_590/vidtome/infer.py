"""Edit a short video with VidToMe on MLU590."""

from functools import partial

import torch
import torch_mlu  # noqa: F401
from diffusers.models.attention_processor import Attention, XFormersAttnProcessor

from tianyi.models.vidtome.infer import clip_checkpoint as clip_checkpoint
from tianyi.models.vidtome.infer import edit as edit_video
from tianyi.models.vidtome.infer import load_model as load_video_model
from tianyi.models.vidtome.infer import main
from tianyi.platforms.MLU_590.precision import set_precision


def load_model():
    torch.set_num_threads(4)
    set_precision()
    pipe, scheduler, weights = load_video_model(device="mlu")
    # Install xFormers on the MLU modules directly.
    for module in (pipe.unet, pipe.vae):
        for layer in module.modules():
            if isinstance(layer, Attention):
                layer.set_processor(XFormersAttnProcessor())
    return pipe, scheduler, weights


edit = partial(edit_video, device="mlu")


if __name__ == "__main__":
    main(load_model, edit)
