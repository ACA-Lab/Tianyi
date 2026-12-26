"""Prompt normalization and Flax sampling for DALL·E Mini and Mega."""

import os

import jax
from dalle_text import TextNormalizer
from transformers import BartTokenizerFast
from transformers.generation.flax_logits_process import FlaxTopKLogitsWarper


def load_tokenizer(directory):
    os.environ["DALLE_MINI_WORD_FREQ"] = str(directory / "enwiki-words-frequency.txt")
    normalize = TextNormalizer()
    tokenizer = BartTokenizerFast.from_pretrained(directory)

    def tokenize(prompt):
        return tokenizer(
            [normalize(prompt), ""],
            padding="max_length",
            truncation=True,
            max_length=64,
            return_tensors="pt",
        )

    return tokenize


def initial_key(seed):
    # Flax shards the seed once, even on a single device.
    return jax.random.split(jax.random.PRNGKey(seed), 1)[0]


def make_sampler(config, scale, *, use_checkpoint_defaults=True):
    top_k = FlaxTopKLogitsWarper(config.top_k) if use_checkpoint_defaults else None

    @jax.jit
    def sample(key, conditional, unconditional):
        draw, next_key = jax.random.split(key)
        logits = unconditional + scale * (conditional - unconditional)
        # Mini samples all logits and its EOS id is outside the vocabulary.
        if top_k is not None:
            logits = logits.at[:, config.eos_token_id].set(-float("inf"))
            logits = top_k(None, logits, None)
        return next_key, jax.random.categorical(draw, logits, axis=-1)

    return sample
