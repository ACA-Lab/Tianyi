"""Generate a Remade Pixar clip with Wan2.1 on a single MetaX C500."""

from pathlib import Path

import torch

MODEL_DIR = Path(__file__).resolve().parents[3] / "models/remade_pixar"


def place_transformer(model, device_id):
    # Match Wan FSDP after the CPU LoRA merge. Buffers keep their original dtype.
    for parameter in model.parameters():
        if parameter.is_floating_point():
            parameter.data = parameter.data.bfloat16()
    return model.to(torch.device("cuda", device_id))


if __name__ == "__main__":
    import transformers

    transformers.utils.import_utils.is_flash_attn_2_available = lambda: False
    transformers.utils.is_flash_attn_2_available = lambda: False

    from tianyi.models.remade_wan_t2v import run_adapter

    run_adapter(MODEL_DIR, __doc__, shard=place_transformer)
