"""Generate images with the original Flax Community DALL·E Mini."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from dalle_mini.model import CustomFlaxBartForConditionalGeneration
from flax.core import freeze
from flax.serialization import msgpack_restore
from flax.traverse_util import flatten_dict, unflatten_dict
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import BartConfig, BartTokenizer
from vqgan_jax.configuration_vqgan import VQGANConfig
from vqgan_jax.modeling_flax_vqgan import VQModule

from tianyi.models.text_to_image import run_cli


def load_decoder(directory):
    config = VQGANConfig.from_pretrained(str(directory))
    params = flatten_dict(
        msgpack_restore((directory / "flax_model.msgpack").read_bytes())
    )
    # The original VQGAN stores affine GroupNorm weights with broadcast axes.
    for key, value in params.items():
        if (
            key[-1] in ("bias", "scale")
            and value.shape[:3] == (1, 1, 1)
            and len(value.shape) == 4
            and "norm" in "/".join(key).lower()
        ):
            params[key] = value.reshape(-1)
    params = jax.tree_util.tree_map(jnp.asarray, unflatten_dict(params))
    return VQModule(config=config), freeze(params), config.resolution


def load_pipeline(config):
    root = Path(snapshot_download(**config["checkpoint"]))
    model = CustomFlaxBartForConditionalGeneration(
        BartConfig.from_pretrained(str(root)), dtype=jnp.float16, _do_init=False
    )
    params = freeze(msgpack_restore((root / "flax_model.msgpack").read_bytes()))
    tokenizer = BartTokenizer.from_pretrained(str(root))
    decoder, decoder_params, resolution = load_decoder(
        Path(snapshot_download(**config["decoder"]))
    )

    def generate(prompt, seed, **sampling):
        tokens = tokenizer(
            prompt,
            return_tensors="jax",
            padding="max_length",
            max_length=128,
            truncation=True,
        )
        indices = model.generate(
            **tokens, prng_key=jax.random.PRNGKey(seed), params=params, **sampling
        ).sequences[:, 1:]
        pixels = (
            decoder.apply(
                {"params": decoder_params},
                jnp.asarray(indices, dtype="i4"),
                method=decoder.decode_code,
            )
            .clip(0, 1)
            .reshape(-1, resolution, resolution, 3)
        )
        return Image.fromarray(np.asarray(pixels[0] * 255, dtype=np.uint8))

    return generate


def generate_image(pipeline, prompt, *, seed, **sampling):
    return pipeline(prompt, seed, **sampling)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate_image,
    )
