"""Run SSD-1B on a CUDA GPU."""

from pathlib import Path

from huggingface_hub import hf_hub_download
from safetensors import safe_open

from tianyi.models.stable_diffusion_xl import load_pipeline as load_xl_pipeline
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0"):
    pipe = load_xl_pipeline(config, device)
    # Transformers initializes this nonpersistent buffer with sequential positions.
    # SSD-1B's checkpoint supplies different positions for the first encoder.
    for name in ("text_encoder", "text_encoder_2"):
        path = hf_hub_download(
            **config["checkpoint"],
            subfolder=name,
            filename="model.fp16.safetensors",
            local_files_only=True,
        )
        with safe_open(path, framework="pt") as weights:
            positions = weights.get_tensor("text_model.embeddings.position_ids")
        getattr(pipe, name).text_model.embeddings.position_ids.copy_(positions)
    pipe.enable_vae_slicing()
    pipe.enable_vae_tiling()
    return pipe


def main():
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
