"""Generate Drawatoon images using its native empty layout conditions."""

from pathlib import Path

import torch
from diffusers import PixArtSigmaPipeline
from drawatoon_transformer import PixArtTransformer2DModel
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli


class TextToImageTransformer(PixArtTransformer2DModel):
    def forward(self, hidden_states, **kwargs):
        # Each image in the text-only batch has no text boxes, character boxes or reference embeddings.
        batch_size = hidden_states.shape[0]
        return super().forward(
            hidden_states,
            text_bboxes=[[] for _ in range(batch_size)],
            character_bboxes=[[] for _ in range(batch_size)],
            reference_embeddings=[[] for _ in range(batch_size)],
            **kwargs,
        )


def load_pipeline(config, *, device="cuda"):
    snapshot = Path(
        snapshot_download(
            **config["checkpoint"], allow_patterns=config["component_files"]
        )
    )
    transformer = TextToImageTransformer.from_pretrained(
        snapshot / "transformer", torch_dtype=torch.bfloat16, local_files_only=True
    )
    return PixArtSigmaPipeline.from_pretrained(
        snapshot,
        transformer=transformer,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    ).to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
