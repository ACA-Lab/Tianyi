"""Run RenderFormer with PyTorch's math SDPA backend on MetaX C500."""

import os

from torch.nn.attention import SDPBackend, sdpa_kernel


def main():
    os.environ["ATTN_IMPL"] = "sdpa"
    from tianyi.models.renderformer.infer import main as infer

    with sdpa_kernel(SDPBackend.MATH):
        infer()


if __name__ == "__main__":
    main()
