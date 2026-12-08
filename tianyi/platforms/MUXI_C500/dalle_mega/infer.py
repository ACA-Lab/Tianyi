"""Generate images with DALL-E Mega on MetaX C500."""

import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import torch
from dalle_mini import DalleBart, DalleBartProcessor
from dalle_mini.model.configuration import DalleBartConfig
from flax.serialization import msgpack_restore
from flax.training.common_utils import shard_prng_key
from flax.traverse_util import flatten_dict
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import GenerationConfig

from tianyi.models.dalle_jax import DECODER, generate_image, install_generation_api
from tianyi.models.dalle_mega import infer as reference
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.dalle_mega.port import VQGANC500, DalleBartC500


def load_weights(checkpoint, *, vqgan=False):
    tensors = msgpack_restore((checkpoint / "flax_model.msgpack").read_bytes())
    for name, value in flatten_dict(tensors, sep=".").items():
        if name.endswith(".kernel"):
            if vqgan and value.ndim == 4:
                value = value.transpose(3, 2, 0, 1)
            else:
                value = value.swapaxes(-1, -2)
        yield name, torch.from_numpy(np.array(value, copy=True, order="C"))


class Sampler(DalleBart):
    def __init__(self, config, condition_scale):
        self._config = config
        self.generation_config = GenerationConfig.from_model_config(config)
        processors = self._get_logits_processor(
            None, None, config.max_length, config.eos_token_id, None, None
        )
        warpers = self._get_logits_warper()

        @jax.jit
        def advance(key, sequence, length, finished, conditional, unconditional):
            sample_key, next_key = jax.random.split(key)
            logits = unconditional + condition_scale * (conditional - unconditional)
            logits = processors(sequence, logits, length)
            logits = warpers(logits, logits, length)
            token = jax.random.categorical(sample_key, logits, axis=-1)
            finished = finished | (token == config.eos_token_id)
            token = token * ~finished + config.pad_token_id * finished
            sequence = jax.lax.dynamic_update_slice(
                sequence, token[:, None], (0, length)
            )
            return next_key, sequence, length + 1, finished, token

        self.advance = advance

    def initial(self, seed):
        sequence = (
            jnp.full(
                (1, self.config.max_length), self.config.pad_token_id, dtype=jnp.int32
            )
            .at[:, 0]
            .set(self.config.decoder_start_token_id)
        )
        return (
            shard_prng_key(jax.random.PRNGKey(seed))[0],
            sequence,
            jnp.int32(1),
            jnp.zeros((1,), dtype=jnp.bool_),
        )


def load_pipeline(config):
    install_generation_api(use_checkpoint_defaults=True)
    checkpoint = Path(snapshot_download(**config["checkpoint"]))
    decoder = Path(snapshot_download(**DECODER))
    os.environ["DALLE_MINI_WORD_FREQ"] = str(checkpoint / "enwiki-words-frequency.txt")

    bart_config = DalleBartConfig.from_pretrained(
        str(checkpoint), local_files_only=True
    )
    processor = DalleBartProcessor.from_pretrained(
        str(checkpoint), local_files_only=True
    )
    sampler = Sampler(bart_config, config["condition_scale"])

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda:0")
    bart = DalleBartC500(load_weights(checkpoint), device)
    vqgan = VQGANC500(load_weights(decoder, vqgan=True), device)

    @torch.inference_mode()
    def generate(prompt, seed):
        inputs = processor([prompt])
        branches = []
        for suffix in ("", "_uncond"):
            ids = torch.as_tensor(np.array(inputs["input_ids" + suffix]), device=device)
            mask = torch.as_tensor(
                np.array(inputs["attention_mask" + suffix]), device=device
            )
            branches.append((bart.encode(ids.long(), mask), mask, bart.init_cache()))

        state = sampler.initial(seed)
        token = bart_config.decoder_start_token_id
        for position in range(bart_config.max_length - 1):
            token_ids = torch.tensor([[token]], device=device)
            conditional, unconditional = (
                jnp.asarray(bart.decode(token_ids, *branch, position).cpu().numpy())
                for branch in branches
            )
            *state, sample = sampler.advance(*state, conditional, unconditional)
            token = int(sample[0])

        codes = torch.as_tensor(np.array(state[1][:, 1:]), device=device).long()
        pixels = jnp.asarray(vqgan.decode_code(codes).cpu().numpy())
        image = pixels.clip(0, 1).reshape(-1, 256, 256, 3)[0]
        return Image.fromarray(np.asarray(image * 255, dtype=np.uint8))

    return generate


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(reference.__file__).with_name("config.json"),
        __doc__,
        generate=generate_image,
    )
