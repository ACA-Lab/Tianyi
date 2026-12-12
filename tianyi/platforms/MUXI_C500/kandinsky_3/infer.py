"""Generate images with Kandinsky 3 on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.kandinsky_3 import infer
from tianyi.models.text_to_image import run_cli


class CPUGroupNorm(torch.nn.Module):
    """Run the full-resolution MoVQ normalization in FP16 on CPU."""

    def __init__(self, norm):
        super().__init__()
        self.norm = norm.cpu()

    def forward(self, states):
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(4)
            output = self.norm(states.cpu())
        finally:
            torch.set_num_threads(threads)
        return output.to(states.device)


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    decoder = pipe.movq.decoder
    for block in decoder.up_blocks[-1].resnets:
        for norm in (block.norm1, block.norm2):
            norm.norm_layer = CPUGroupNorm(norm.norm_layer)
    norm = decoder.conv_norm_out
    norm.norm_layer = CPUGroupNorm(norm.norm_layer)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
