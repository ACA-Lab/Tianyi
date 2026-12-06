"""Generate images with the original 2-bit Bonsai Image MLX checkpoint."""

import json
from pathlib import Path

import backend.pipeline  # noqa: F401  # Installs the author's packed component loaders.
import mlx.core as mx
from huggingface_hub import snapshot_download
from mflux.models.common.vae.tiling_config import TilingConfig
from mflux.models.flux2.flux2_initializer import Flux2Initializer
from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein

from tianyi.models.bonsai_image_ternary_4b_mlx._norm_rope import install
from tianyi.models.video_diffusion import read_requests


def load_pipeline(source):
    checkpoint = snapshot_download(**source)
    mx.set_default_device(mx.gpu)
    install()
    model = Flux2Klein(
        model_path=checkpoint,
        use_klein_fast_transformer=True,
        klein_fast_precision="2bit",
        vae_variant="full",
        tiling_config=TilingConfig(vae_decode_tile_size=128, vae_decode_overlap=8),
        evict_text_encoder=True,
        lazy_components=False,
        bucketed_seq_len=False,
    )
    Flux2Initializer.load_transformer_and_vae(model)
    return model


def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    model = load_pipeline(config["checkpoint"])
    for request in requests:
        generated = model.generate_image(
            prompt=request["prompt"], seed=request["seed"], **config["sampling"]
        )
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        generated.image.save(output)


if __name__ == "__main__":
    main()
