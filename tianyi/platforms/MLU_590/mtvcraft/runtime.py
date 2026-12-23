"""Single-rank CNCL initialization and SAT sampling on MLU590."""

import random

import numpy as np
import torch
import torch_mlu  # noqa: F401

from tianyi.platforms.MLU_590.precision import set_precision


class TrackerDevice:
    """DeepSpeed's checkpoint tracker needs the generator for the current rank."""

    def device_name(self):
        return "mlu"

    def current_device(self):
        return torch.mlu.current_device()

    def get_rng_state(self):
        return torch.mlu.get_rng_state(self.current_device())

    def manual_seed(self, seed):
        torch.mlu.manual_seed(seed)

    def default_generator(self, index):
        return torch.mlu.default_generators[index]

    def lazy_call(self, callback):
        callback()


def initialize_distributed(args):
    from deepspeed.runtime.activation_checkpointing import checkpointing
    from sat import mpu
    from sgm.util import set_context_parallel_group

    if args.world_size != 1 or args.model_parallel_size != 1:
        raise ValueError("MTVCraft expects one MLU per video")
    torch.mlu.set_device(0)
    torch.distributed.init_process_group(backend="cncl")
    mpu.initialize_model_parallel(1)
    set_context_parallel_group(1, mpu.get_model_parallel_group())

    device = TrackerDevice()
    checkpointing.get_accelerator = lambda: device
    tracker = checkpointing.get_cuda_rng_tracker()
    tracker.add(checkpointing._MODEL_PARALLEL_RNG_TRACKER_NAME, 1)


def set_random_seed(seed):
    from sat import arguments

    arguments._GLOBAL_RANDOM_SEED = seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.mlu.manual_seed(seed)
    torch.mlu.manual_seed_all(seed)
    set_precision()
    torch.backends.cnnl.deterministic = True
