"""Run the original Z-Image Fun Distill adapter on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

import huggingface_hub
import torch
import torch.nn.functional as F
from huggingface_hub import errors

from tianyi.models.text_to_image import run_cli


class CachedRepoTreeNotFoundError(Exception):
    pass


def get_cached_repo_tree(*args, **kwargs):
    # The shared loader downloads a pinned snapshot before opening its local path.
    raise CachedRepoTreeNotFoundError


def fp32_attention(query, key, value, attn_mask=None, **kwargs):
    query, key, value = (
        tensor.transpose(1, 2).float() for tensor in (query, key, value)
    )
    result = F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask)
    return result.transpose(1, 2).to(torch.bfloat16)


def main():
    # Diffusers imports these newer Hub APIs even for local model directories.
    with (
        patch.object(
            errors,
            "CachedRepoTreeNotFoundError",
            CachedRepoTreeNotFoundError,
            create=True,
        ),
        patch.object(
            huggingface_hub, "get_cached_repo_tree", get_cached_repo_tree, create=True
        ),
    ):
        from diffusers.models.transformers import transformer_z_image

        from tianyi.models.z_image_fun_distill_4step import infer

        with patch.object(transformer_z_image, "dispatch_attention_fn", fp32_attention):
            run_cli(
                infer.load_pipeline,
                Path(infer.__file__).with_name("config.json"),
                __doc__,
            )


if __name__ == "__main__":
    main()
