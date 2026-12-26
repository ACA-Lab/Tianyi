"""Generate images with Realistic Vision V3.0 VAE on MetaX C500."""

from pathlib import Path

from huggingface_hub import hf_hub_download
from safetensors import safe_open

from tianyi.models.realistic_vision_v3_0_vae import infer


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    checkpoint = hf_hub_download(
        **config["checkpoint"], subfolder="text_encoder", filename="model.safetensors"
    )
    # The C500 loader needs the checkpoint's nonpersistent CLIP position buffer.
    with safe_open(checkpoint, framework="pt") as weights:
        positions = weights.get_tensor("text_model.embeddings.position_ids")
    pipe.text_encoder.text_model.embeddings.position_ids.copy_(positions)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
