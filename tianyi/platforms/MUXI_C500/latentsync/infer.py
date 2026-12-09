"""Synchronize video and audio with LatentSync on MetaX C500."""

from tianyi.models.latentsync.infer import MODEL
from tianyi.models.latentsync.infer import main as infer


def main(model=MODEL):
    import huggingface_hub
    import torch
    from transformers import utils
    from transformers.utils import import_utils

    # Diffusers 0.11 imports this legacy Hub name. The shared loader supplies
    # the checkpoint paths explicitly.
    huggingface_hub.cached_download = huggingface_hub.hf_hub_download
    # The author's video UNet does not use the Transformers language-model rotary kernel.
    utils.is_flash_attn_2_available = import_utils.is_flash_attn_2_available = (
        lambda: False
    )
    capacity = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(30000 * 2**20 / capacity)
    infer(model)


if __name__ == "__main__":
    main()
