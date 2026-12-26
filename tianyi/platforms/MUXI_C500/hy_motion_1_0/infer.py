"""Generate a four-second HY-Motion animation on MetaX C500."""

import os

from safetensors import safe_open

from tianyi.models.hy_motion_1_0.infer import load_model as load_native
from tianyi.models.hy_motion_1_0.infer import main


def restore_positions(clip, checkpoint):
    embeddings = (clip.text_model if hasattr(clip, "text_model") else clip).embeddings
    with safe_open(checkpoint / "model.safetensors", framework="pt") as source:
        embeddings.position_ids.copy_(
            source.get_tensor("text_model.embeddings.position_ids")
        )


def load_model():
    os.chdir("/opt/tianyi/hy-motion")
    return load_native(configure_clip=restore_positions)


if __name__ == "__main__":
    main(load_pipeline=load_model)
