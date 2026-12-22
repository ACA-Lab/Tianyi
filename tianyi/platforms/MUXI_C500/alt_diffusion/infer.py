"""Generate images from English or Chinese prompts with AltDiffusion on MetaX C500."""

from pathlib import Path

from torch.nn.attention import SDPBackend, sdpa_kernel

from tianyi.models.alt_diffusion import infer


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    # The fused C500 attention kernel ignores XLM-R's padding mask.
    encoder = pipe.text_encoder
    encoder.forward = sdpa_kernel(SDPBackend.MATH)(encoder.forward)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
