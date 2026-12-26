import torch
from diffusers import Flux2KleinKVPipeline

from tianyi.platforms.Ascend_910B.klein import main


def load_pipeline(config, device):
    return Flux2KleinKVPipeline.from_pretrained(
        config["repo_id"], revision=config["revision"], torch_dtype=torch.bfloat16
    ).to(device)


if __name__ == "__main__":
    main("flux2_klein_kv_9b_edit", load_pipeline, image_list=False)
