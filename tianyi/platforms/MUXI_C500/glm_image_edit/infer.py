"""Edit an RGB image with GLM-Image on MetaX C500."""

import json
from pathlib import Path

from diffusers.utils import import_utils

from tianyi.models.image_to_image import read_requests


def align_source_grid(pipe):
    generate = pipe.generate_prior_tokens
    preprocess = pipe.image_processor.preprocess
    stride = pipe.vae_scale_factor * pipe.transformer.config.patch_size

    def generate_prior_tokens(**kwargs):
        tokens, images, grids = generate(**kwargs)
        # The VAE and the vision encoder must use the same source grid.
        [[_, rows, columns]] = grids[0].tolist()

        def preprocess_source(image, **_):
            return preprocess(image, height=rows * stride, width=columns * stride)

        pipe.image_processor.preprocess = preprocess_source
        return tokens, images, grids

    pipe.generate_prior_tokens = generate_prior_tokens


def main():
    requests = read_requests(__doc__)
    import_utils._flash_attn_available = False
    from tianyi.models.glm_image_edit import infer

    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    pipe = infer.load_pipeline(config)
    align_source_grid(pipe)
    vlm = pipe.vision_language_encoder
    default = vlm.config.text_config._attn_implementation
    for request in requests:
        attention = request.get("vlm_attention", default)
        if attention != vlm.config.text_config._attn_implementation:
            vlm.set_attn_implementation(attention)
        infer.edit(pipe, request, config["sampling"])


if __name__ == "__main__":
    main()
