"""Run BitDance's native binary diffusion sampler and offload before AE decoding."""

import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from modeling.t2i_pipeline import BitDanceT2IPipeline

from tianyi.models.video_diffusion import read_requests


class RemoteVisionHead(torch.nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head

    def sample(self, z, cfg, num_sampling_steps):
        result = self.head.sample(
            z.to("cuda:0", non_blocking=True),
            cfg=cfg,
            num_sampling_steps=num_sampling_steps,
        )
        return result.to(z.device, non_blocking=True)


class BitDanceA100(BitDanceT2IPipeline):
    def __init__(self, weights, llm_device):
        super().__init__(model_path=weights, device="cuda:0")
        self.device = torch.device(llm_device)
        if self.device.index == 1:
            self.vision_head = RemoteVisionHead(self.vision_head)
        self.pos_embed_1d = self.pos_embed_1d.to(self.device)

    def generate(self, **kwargs):
        self.llm_model.to(self.device)
        self.embed_vision_mlp.to(self.device)
        self.vision_head.to("cuda:0")
        return super().generate(**kwargs)

    def decode_image(self, image_latents, image_size=None, ps=1):
        image_latents = image_latents.to("cuda:0", non_blocking=True)
        self.llm_model.to("cpu")
        self.vision_head.to("cpu")
        self.embed_vision_mlp.to("cpu")
        torch.cuda.empty_cache()
        return super().decode_image(image_latents, image_size, ps)


def run(config_path, description, load_pipeline=None):
    requests = read_requests(description)
    config = json.loads(config_path.read_text())
    weights = snapshot_download(**config["checkpoint"])
    pipe = (
        load_pipeline(weights)
        if load_pipeline is not None
        else BitDanceA100(weights, config["llm_device"])
    )
    for request in requests:
        image = pipe.generate(
            prompt=request["prompt"], seed=request["seed"], **config["sampling"]
        )[0]
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        image.save(output)
