"""Generate video with the two Alice 14B experts and the Wan2.2 scheduler."""

from pathlib import Path

import torch
from diffusers import WanPipeline, WanTransformer3DModel
from diffusers.utils import export_to_video
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from tianyi.models.video_diffusion import run_cli


def load_expert(shard_dir, config_dir):
    weights = {}
    for path in sorted(
        shard_dir.glob("diffusion_pytorch_model-*-of-00006.safetensors")
    ):
        weights.update(load_file(path, device="cpu"))
    model = WanTransformer3DModel.from_single_file(
        weights,
        config=str(config_dir),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    model.enable_layerwise_casting(
        storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16
    )
    return model


def load_pipeline(config):
    torch.set_num_threads(4)
    experts = Path(snapshot_download(**config["experts"]))
    base = Path(snapshot_download(**config["base"]))
    return WanPipeline.from_pretrained(
        base,
        transformer=load_expert(experts / "high_noise_model", base / "transformer"),
        transformer_2=load_expert(experts / "low_noise_model", base / "transformer_2"),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )


def main():
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        save_video=export_to_video,
    )


if __name__ == "__main__":
    main()
