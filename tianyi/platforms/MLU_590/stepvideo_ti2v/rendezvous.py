"""Synchronize the four workers while rank 3 handles the local HTTP requests."""

from datetime import timedelta

import torch.distributed as dist

_store = None


def begin(batch_index):
    global _store
    # A device barrier would hold CNCL work on the card running the VAE.
    store = dist.distributed_c10d._get_default_store()
    _store = dist.PrefixStore(f"ti2v/{batch_index}/", store)


def wait(stage):
    keys = [f"{stage}/{rank}" for rank in range(dist.get_world_size())]
    _store.set(keys[dist.get_rank()], b"1")
    timeout = timedelta(minutes=30 if stage == "decode_returned" else 10)
    _store.wait(keys, timeout)
