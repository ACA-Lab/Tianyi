"""Generate images from scribbles with Xinsir Anime Painter on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.xinsir_anime_painter import infer
from tianyi.platforms.MUXI_C500.xinsir_anime_painter.projection import conditioning_conv


def conditioning_projection(layer):
    weight = layer.weight.detach().cpu().numpy()
    bias = layer.bias.detach().cpu().numpy()
    previous = output = None

    def forward(x):
        nonlocal previous, output
        # The conditioning map stays fixed throughout the denoising steps.
        if previous is None or not torch.equal(previous, x):
            values = conditioning_conv(x.cpu().numpy(), weight, bias)
            output = torch.from_numpy(values).to(x.device)
            previous = x.clone()
        return output.clone()

    return forward


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    pipe = infer.load_anime_painter(config)
    layer = pipe.controlnet.controlnet_cond_embedding.conv_out
    layer.forward = conditioning_projection(layer)
    return pipe


if __name__ == "__main__":
    infer.run_cli(
        load_pipeline,
        infer.generate,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
