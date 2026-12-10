"""Extract CLIP ViT-H/14 image embeddings on MetaX C500."""

from tianyi.models.clip_vision_h.infer import encode, run_cli

__all__ = ["encode"]

if __name__ == "__main__":
    run_cli(encode, __doc__)
