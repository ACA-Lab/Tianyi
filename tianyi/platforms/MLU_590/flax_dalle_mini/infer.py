"""Generate a 256 × 256 image with Flax DALL·E Mini on MLU590."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import BartConfig, BartTokenizer
from transformers.generation.flax_logits_process import FlaxTopKLogitsWarper

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flax_dalle_mini.model import VQGAN, Bart
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    set_precision(convolution_tf32=False)
    root = Path(snapshot_download(**config["checkpoint"]))
    decoder = Path(snapshot_download(**config["decoder"]))
    tokenizer = BartTokenizer.from_pretrained(root)
    model = BartConfig.from_pretrained(root)
    bart = Bart(root)
    vqgan = VQGAN(decoder)
    top_k = FlaxTopKLogitsWarper(model.top_k)

    @jax.jit
    def sample(key, logits):
        sample_key, next_key = jax.random.split(key)
        # EOS is outside the output vocabulary. Only top-k affects the logits.
        scores = top_k(None, logits, None)
        return next_key, jax.random.categorical(sample_key, scores, axis=-1)

    def generate(prompt, seed, *, do_sample, num_beams, max_length):
        if not do_sample or num_beams != 1 or max_length != model.max_length:
            raise ValueError("DALL·E Mini samples one sequence of 256 image tokens")
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            padding="max_length",
            max_length=128,
            truncation=True,
        )
        ids = inputs.input_ids.to("mlu:0")
        mask = inputs.attention_mask.to("mlu:0")[:, None, None, :].bool()
        context = bart.encode(ids, mask)
        shape = (
            1,
            model.decoder_attention_heads,
            max_length,
            model.d_model // model.decoder_attention_heads,
        )
        cache = [
            (context.new_zeros(shape), context.new_zeros(shape))
            for _ in range(model.decoder_layers)
        ]
        key = jax.random.PRNGKey(seed)
        token = model.decoder_start_token_id
        codes = []
        for position in range(max_length - 1):
            logits = bart.decode(
                ids.new_tensor([[token]]), context, mask, cache, position
            )
            key, index = sample(key, jnp.asarray(logits.cpu().numpy()))
            token = int(index[0])
            codes.append(token)
        pixels = vqgan.decode(ids.new_tensor([codes])).cpu().numpy()
        return Image.fromarray((pixels.clip(0, 1) * 255).astype(np.uint8))

    return generate


@torch.inference_mode()
def generate_image(pipeline, prompt, *, seed, **sampling):
    return pipeline(prompt, seed, **sampling)


if __name__ == "__main__":
    config = Path(__file__).resolve().parents[3] / "models/flax_dalle_mini/config.json"
    run_cli(load_pipeline, config, __doc__, generate=generate_image)
