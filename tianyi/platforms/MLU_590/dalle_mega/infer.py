"""Generate 256 × 256 images with DALL·E Mega on MLU590."""

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import BartConfig

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.dalle_mega.model import Bart
from tianyi.platforms.MLU_590.dalle_mega.sampling import (
    initial_key,
    load_tokenizer,
    make_sampler,
)
from tianyi.platforms.MLU_590.flax_dalle_mini.model import VQGAN
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config, *, use_checkpoint_defaults=True):
    set_precision(convolution_tf32=False)
    root = Path(snapshot_download(**config["checkpoint"]))
    platform = json.loads(Path(__file__).with_name("config.json").read_text())
    decoder = Path(snapshot_download(**platform["decoder"]))
    model = BartConfig.from_pretrained(root)
    tokenize = load_tokenizer(root)
    sample = make_sampler(
        model,
        config["condition_scale"],
        use_checkpoint_defaults=use_checkpoint_defaults,
    )
    bart = Bart(root)
    vqgan = VQGAN(decoder)

    @torch.inference_mode()
    def generate(prompt, seed):
        inputs = tokenize(prompt)
        ids = inputs.input_ids.to("mlu:0")
        masks = inputs.attention_mask.to("mlu:0")[:, None, None, :].bool()
        branches = []
        for tokens, mask in zip(ids.split(1), masks.split(1)):
            context = bart.encode(tokens, mask)
            shape = (1, model.decoder_attention_heads, model.max_length - 1, 64)
            cache = [
                (context.new_zeros(shape), context.new_zeros(shape))
                for _ in bart.decoder
            ]
            branches.append((context, mask, cache))

        key = initial_key(seed)
        token = model.decoder_start_token_id
        codes = []
        for position in range(model.max_length - 1):
            previous = ids.new_tensor([[token]])
            logits = [
                bart.decode(previous, position, *branch).cpu().numpy()
                for branch in branches
            ]
            key, index = sample(key, *logits)
            token = int(index[0])
            codes.append(token)

        pixels = vqgan.decode(ids.new_tensor([codes])).cpu().numpy()
        image = np.asarray(jnp.asarray(pixels).clip(0, 1) * 255, dtype=np.uint8)
        return Image.fromarray(image)

    return generate


def generate_image(pipeline, prompt, *, seed):
    return pipeline(prompt, seed)


if __name__ == "__main__":
    config = Path(__file__).resolve().parents[3] / "models/dalle_mega/config.json"
    run_cli(load_pipeline, config, __doc__, generate=generate_image)
