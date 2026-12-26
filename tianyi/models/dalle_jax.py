"""Run the DALL-E Mini and Mega Flax samplers with the original VQGAN decoder."""

import os
from copy import copy
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from dalle_mini import DalleBart, DalleBartProcessor
from flax.jax_utils import replicate
from flax.training.common_utils import shard_prng_key
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import GenerationConfig
from transformers.generation.flax_logits_process import FlaxLogitsProcessorList
from transformers.generation.flax_utils import FlaxGenerationMixin

from tianyi.models.text_to_image import run_cli as run_image_cli

DECODER = {
    "repo_id": "dalle-mini/vqgan_imagenet_f16_16384",
    "revision": "9f990ec03ea054204706013e2176bbb498ebc387",
    "allow_patterns": ["config.json", "flax_model.msgpack"],
}


def install_generation_api(use_checkpoint_defaults):
    def generation_config(model, **options):
        if use_checkpoint_defaults:
            config = copy(model.generation_config)
            for key, value in options.items():
                if value is not None:
                    setattr(config, key, value)
            return config
        return GenerationConfig(**options)

    def logits_warper(model, top_k=None, top_p=None, temperature=None):
        config = generation_config(
            model, top_k=top_k, top_p=top_p, temperature=temperature
        )
        return FlaxGenerationMixin._get_logits_warper(model, config)

    def logits_processor(
        model,
        no_repeat_ngram_size,
        min_length,
        max_length,
        eos_token_id,
        forced_bos_token_id,
        forced_eos_token_id,
    ):
        config = generation_config(
            model,
            no_repeat_ngram_size=no_repeat_ngram_size,
            min_length=min_length,
            max_length=max_length,
            eos_token_id=eos_token_id,
            forced_bos_token_id=forced_bos_token_id,
            forced_eos_token_id=forced_eos_token_id,
        )
        return FlaxGenerationMixin._get_logits_processor(
            model, config, 1, FlaxLogitsProcessorList()
        )

    DalleBart._get_logits_warper = logits_warper
    DalleBart._get_logits_processor = logits_processor


def load_pipeline(config, *, use_checkpoint_defaults):
    from modeling_flax_vqgan import VQModel

    install_generation_api(use_checkpoint_defaults)
    checkpoint = Path(snapshot_download(**config["checkpoint"]))
    decoder_path = snapshot_download(**DECODER)
    os.environ["DALLE_MINI_WORD_FREQ"] = str(checkpoint / "enwiki-words-frequency.txt")
    model, params = DalleBart.from_pretrained(
        str(checkpoint), dtype=jnp.float16, _do_init=False, local_files_only=True
    )
    processor = DalleBartProcessor.from_pretrained(
        str(checkpoint), local_files_only=True
    )
    if use_checkpoint_defaults:
        decoder, decoder_params = VQModel.from_pretrained(
            decoder_path, _do_init=False, local_files_only=True
        )
    else:
        decoder = VQModel.from_pretrained(decoder_path, local_files_only=True)
        decoder_params = decoder.params
    params = replicate(params)
    decoder_params = replicate(decoder_params)
    condition_scale = config["condition_scale"]

    @partial(jax.pmap, axis_name="batch")
    def sample(tokens, key, weights):
        return model.generate(
            **tokens,
            prng_key=key,
            params=weights,
            top_k=None,
            top_p=None,
            temperature=None,
            condition_scale=condition_scale,
        ).sequences[..., 1:]

    @partial(jax.pmap, axis_name="batch")
    def decode(indices, weights):
        return decoder.decode_code(indices, params=weights)

    def generate(prompt, seed):
        tokens = replicate(processor([prompt]))
        key = shard_prng_key(jax.random.PRNGKey(seed))
        frames = decode(sample(tokens, key, params), decoder_params)
        pixels = frames.clip(0, 1).reshape(-1, 256, 256, 3)[0]
        if use_checkpoint_defaults:
            pixels = np.asarray(pixels)
        return Image.fromarray(np.asarray(pixels * 255, dtype=np.uint8))

    return generate


def generate_image(pipeline, prompt, *, seed):
    return pipeline(prompt, seed)


def run_cli(config_path, description, *, use_checkpoint_defaults=False):
    loader = partial(load_pipeline, use_checkpoint_defaults=use_checkpoint_defaults)
    run_image_cli(loader, config_path, description, generate=generate_image)
