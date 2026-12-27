"""Generate images with the AsymFLUX.2 Klein 9B pixel pipeline."""

from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from lakonlab.models.architectures import OklabColorEncoder
from lakonlab.models.diffusions.schedulers import FlowAdapterScheduler
from lakonlab.pipelines.pipeline_pixelflux2_klein import PixelFlux2KleinPipeline

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda"):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    base = download_files(**config["base"])
    adapter = snapshot_download(**config["adapter"])
    pipe = PixelFlux2KleinPipeline.from_pretrained(
        str(base),
        vae=OklabColorEncoder(use_affine_norm=True, mean=(0.56, 0.0, 0.01), std=0.16),
        scheduler=FlowAdapterScheduler(**config["scheduler"]),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    pipe.load_lakonlab_adapter(adapter, target_module_name="transformer")
    return pipe.to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
