"""Generate 1024px images with the SANA-1600M flow sampler on MetaX C500."""

import os
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal

from .blocks import install
from .text import CaptionEncoder


def sample(source, config, model, requests, pag_scale):
    from tianyi.models.native_gemma_diffusion import write_requests

    install(model)
    encoder = CaptionEncoder(source.text_encoder)
    source.text_encoder = encoder
    tokens = source.tokenizer(
        "",
        max_length=config.text_encoder.model_max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    source.null_caption_embs = encoder(tokens.input_ids, tokens.attention_mask)[0].to(
        source.device
    )
    randn = torch.randn

    def draw(*shape, **kwargs):
        noise = randn(*shape, **kwargs)
        generator = kwargs.get("generator")
        if generator is not None and noise.is_cuda:
            values = normal(generator.initial_seed(), noise.numel())
            noise.copy_(torch.from_numpy(values).view_as(noise))
        return noise

    with patch.object(torch, "randn", draw):
        write_requests(source, config, model, requests, pag_scale)


def main():
    os.environ.setdefault("TRITON_LIBCUDA_PATH", "/opt/maca/tools/cu-bridge/lib")
    os.environ.setdefault("MACA_CLANG_PATH", "/opt/maca/mxgpu_llvm/bin")
    os.environ.setdefault("TRITON_CACHE_DIR", "/hf/triton")

    from tianyi.models import sana_native
    from tianyi.models.sana_1600m_1024 import infer

    with patch.object(sana_native, "write_requests", sample):
        sana_native.run(Path(infer.__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
