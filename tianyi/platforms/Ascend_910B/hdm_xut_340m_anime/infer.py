"""Generate 512 × 512 anime images with HDM XUT on Ascend 910B."""

from functools import partial
from pathlib import Path

import numpy as np
import torch

from tianyi.models.hdm_xut_340m_anime import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import philox_words

TOKENS = 1024
TREAD_SEED = 42


def permutation(counter):
    # CUDA randperm sorts 23-bit keys for the 1024 XUT tokens.
    columns = np.arange(TOKENS, dtype=np.uint64)
    keys = philox_words(TREAD_SEED, columns, counter)[0] & 0x7FFFFF
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    ties = np.flatnonzero(sorted_keys[:-1] == sorted_keys[1:])
    if ties.size:
        # The thread at the start of each tied run shuffles just that run.
        draws = philox_words(TREAD_SEED, columns, counter + 1)
        end = 0
        for start in ties:
            if start < end:
                continue
            end = np.searchsorted(sorted_keys, sorted_keys[start], side="right")
            for step, index in enumerate(range(end - 1, start, -1)):
                other = start + int(draws[step][start]) % (index - start + 1)
                order[index], order[other] = order[other], order[index]
    return order


def tread_orders(seed, steps):
    # Two forwards per step. Each permutation reserves 1028 Philox words.
    count = 2 * steps
    start = (seed - TREAD_SEED) % (1 << 32) * count
    return np.stack([permutation(i * 257) for i in range(start, start + count)])


@torch.inference_mode()
def generate(pipe, prompt, *, seed, **sampling):
    orders = tread_orders(seed, sampling["num_inference_steps"])
    rows = iter(torch.from_numpy(orders).to(pipe.device).unbind())

    def randperm(length, *, device):
        if length != TOKENS:
            raise ValueError(f"Expected {TOKENS} TREAD tokens, got {length}")
        return next(rows)

    pipe.transformer.model.randperm = randperm
    return infer.generate(pipe, prompt, seed=seed, **sampling)


if __name__ == "__main__":
    use_fp32()
    with cpu_generator():
        run_cli(
            partial(infer.load_pipeline, device="npu:0"),
            Path(infer.__file__).with_name("config.json"),
            __doc__,
            generate=generate,
        )
