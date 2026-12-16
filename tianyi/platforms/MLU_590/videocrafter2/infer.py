"""Generate VideoCrafter2 clips with the FP32 DDIM sampler on MLU590."""

import random

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf

from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.mlu.manual_seed_all(seed)


def load_model(checkpoint):
    from utils.utils import instantiate_from_config

    from tianyi.models.videocrafter2.infer import AUTHOR_CONFIG

    model = instantiate_from_config(OmegaConf.load(AUTHOR_CONFIG).model)
    weights = torch.load(
        hf_hub_download(**checkpoint), map_location="cpu", weights_only=True, mmap=True
    )
    model.load_state_dict(weights["state_dict"], strict=True, assign=True)
    return model.to("mlu:0").eval()


if __name__ == "__main__":
    prepare_runtime()
    torch.set_num_threads(6)
    from tianyi.models.videocrafter2.infer import main

    with torch.inference_mode():
        main(load=load_model, seed_fn=seed_everything)
