"""Load a BF16 FLUX adapter before attaching the model offload hooks."""

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from tianyi.models.diffusion_lora import _load_base


def load_pipeline(config):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    pipe, _ = _load_base(config)
    adapter = Path(hf_hub_download(**config["lora"]))
    pipe.load_lora_weights(str(adapter.parent), weight_name=adapter.name)
    pipe.enable_model_cpu_offload(gpu_id=0, device="cuda")
    return pipe
