"""Generate images with the RSQ adapter on MetaX C500."""

from pathlib import Path

import torch
from diffusers import QwenImagePipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.rsq_qwen_image import infer
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    torch.set_num_threads(4)
    base = snapshot_download(**config["base"])
    pipe = QwenImagePipeline.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    )
    adapter = Path(hf_hub_download(**config["adapters"]["rsq"]))
    pipe.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name="rsq"
    )
    pipe.set_adapters(["rsq"], adapter_weights=config["weights"])
    pipe.enable_group_offload(
        onload_device=torch.device("cuda"),
        offload_device=torch.device("cpu"),
        offload_type="leaf_level",
        non_blocking=True,
        use_stream=True,
        record_stream=False,
    )
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
