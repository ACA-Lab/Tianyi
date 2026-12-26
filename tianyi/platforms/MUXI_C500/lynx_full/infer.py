"""Generate identity-conditioned videos with Lynx Full on MetaX C500."""

import os


def main():
    os.environ["OPENNSFW2_HOME"] = os.environ["HF_HOME"]
    os.environ["USE_TF"] = "0"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    from tianyi.models.lynx_full.infer import main as infer

    infer()


if __name__ == "__main__":
    main()
