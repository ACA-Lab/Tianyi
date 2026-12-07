"""Generate video with Wan2.1 and LightX2V on MetaX C500."""

import os

import torch


def main():
    os.environ.update(PLATFORM="metax_cuda", DTYPE="BF16", SENSITIVE_LAYER_DTYPE="None")
    from tianyi.models.wan21_lightx2v_i2v_14b.infer import main as infer
    from tianyi.platforms.MUXI_C500.wan21_lightx2v_i2v_14b.attention import install

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    install()
    with torch.inference_mode():
        infer()


if __name__ == "__main__":
    main()
