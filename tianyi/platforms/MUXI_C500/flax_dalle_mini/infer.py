"""Generate images with Flax Community DALL·E Mini on MetaX C500."""

from collections import defaultdict
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import torch
from flax.serialization import msgpack_restore
from flax.traverse_util import flatten_dict
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import BartConfig, BartForConditionalGeneration, BartTokenizer
from transformers.models.bart.modeling_bart import BartDecoder

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.dalle_jax_port import VQGANC500


def weights(directory):
    params = msgpack_restore((directory / "flax_model.msgpack").read_bytes())
    for name, array in flatten_dict(params, sep=".").items():
        if name.endswith(".kernel"):
            array = array.T if array.ndim == 2 else array.transpose(3, 2, 0, 1)
        elif array.ndim == 4:
            array = array.reshape(-1)
        yield name, torch.from_numpy(np.array(array, order="C", copy=True))


def load_bart(directory):
    config = BartConfig.from_pretrained(directory, attn_implementation="eager")
    model = BartForConditionalGeneration(config)
    # The decoder uses image codes and its own positional embeddings.
    decoder = BartConfig.from_dict(config.to_dict(), attn_implementation="eager")
    decoder.vocab_size = config.vocab_size_output
    decoder.max_position_embeddings = config.max_position_embeddings_decoder
    model.model.decoder = BartDecoder(decoder)
    model.lm_head = torch.nn.Linear(config.d_model, decoder.vocab_size, bias=False)
    model.final_logits_bias = torch.zeros(1, decoder.vocab_size)

    state = {}
    for name, tensor in weights(directory):
        name = name.replace("decoder_embed.", "decoder.embed_tokens.")
        prefix, _, field = name.rpartition(".")
        if field in ("kernel", "embedding", "scale"):
            name = prefix + ".weight"
        state[name] = tensor
    state["model.encoder.embed_tokens.weight"] = state["model.shared.weight"]
    model.load_state_dict(state)
    return model.eval().to(device="cuda:0", dtype=torch.float16)


def noise_for_seed(seed, length, vocab_size):
    def draw(key, _):
        sample, key = jax.random.split(key)
        return key, jax.random.gumbel(sample, (1, vocab_size), dtype=jnp.float32)

    _, noise = jax.lax.scan(draw, jax.random.PRNGKey(seed), None, length=length)
    return torch.from_numpy(np.array(noise)).to("cuda:0")


def load_pipeline(config):
    checkpoint = Path(snapshot_download(**config["checkpoint"]))
    decoder = Path(snapshot_download(**config["decoder"]))
    bart = load_bart(checkpoint)
    vqgan = VQGANC500(
        (
            (name, value)
            for name, value in weights(decoder)
            if not name.startswith(("encoder.", "quant_conv."))
        ),
        "cuda:0",
    )
    return BartTokenizer.from_pretrained(checkpoint), bart, vqgan


@torch.inference_mode()
def generate_image(pipeline, prompt, *, seed, max_length, do_sample, num_beams):
    if not do_sample or num_beams != 1:
        raise ValueError("Flax DALL·E Mini uses single-beam sampling")
    tokenizer, bart, vqgan = pipeline
    config = bart.config
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        padding="max_length",
        max_length=128,
        truncation=True,
    ).to("cuda:0")
    encoded = bart.model.encoder(**inputs)
    noise = noise_for_seed(seed, max_length - 1, config.vocab_size_output)
    sequence = [config.decoder_start_token_id]
    token = torch.tensor([sequence], device="cuda:0")
    history = defaultdict(set)
    cache = None
    for step in range(max_length - 1):
        output = bart.model.decoder(
            input_ids=token,
            encoder_hidden_states=encoded.last_hidden_state,
            encoder_attention_mask=inputs["attention_mask"],
            past_key_values=cache,
            use_cache=True,
        )
        cache = output.past_key_values
        scores = (
            bart.lm_head(output.last_hidden_state[:, -1]) + bart.final_logits_bias
        ).float()
        prefix = tuple(sequence[1 - config.no_repeat_ngram_size :])
        for banned in history[prefix]:
            scores[0, banned] = -torch.inf
        # Flax keeps the lower token ID when scores tie at the top-k cutoff.
        ids = scores.argsort(dim=-1, descending=True, stable=True)[:, : config.top_k]
        masked = torch.full_like(scores, -torch.inf).scatter_(
            1, ids, scores.gather(1, ids)
        )
        token = (masked + noise[step]).argmax(dim=-1, keepdim=True)
        value = token.item()
        history[prefix].add(value)
        sequence.append(value)

    codes = torch.tensor([sequence[1:]], device="cuda:0")
    pixels = vqgan.decode_code(codes).clamp(0, 1)
    return Image.fromarray((pixels[0] * 255).cpu().numpy().astype(np.uint8))


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).parents[3] / "models/flax_dalle_mini/config.json",
        __doc__,
        generate=generate_image,
    )
