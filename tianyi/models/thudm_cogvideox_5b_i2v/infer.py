"""Generate video with the THUDM CogVideoX-5B image-conditioned checkpoint."""

from pathlib import Path

import torch
from diffusers import CogVideoXImageToVideoPipeline

from tianyi.models.cogvideo_checkpoint import load_pipeline as load_checkpoint
from tianyi.models.video_diffusion import run_cli


def load_pipeline(config):
    pipe = load_checkpoint(config, pipeline_class=CogVideoXImageToVideoPipeline)
    # The A100 run detached the file-backed CPU tensors before installing offload hooks.
    seen = set()
    with torch.no_grad():
        for component in pipe.components.values():
            if not isinstance(component, torch.nn.Module):
                continue
            for tensor in (*component.parameters(), *component.buffers()):
                if id(tensor) in seen:
                    continue
                seen.add(id(tensor))
                tensor.data = tensor.detach().clone(memory_format=torch.preserve_format)
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline, Path(__file__).with_name("config.json"), image_conditioned=True
    )
