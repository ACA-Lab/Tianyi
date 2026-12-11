"""Run LongLive 2.0 5B with the author PyTorch kernels on MetaX C500."""

import os


def main():
    os.environ["LLV2_TRITON_ADALN"] = "0"
    os.environ["LLV2_TRITON_ROPE"] = "0"

    from tianyi.models.longlive2_5b.infer import main as generate

    generate()


if __name__ == "__main__":
    main()
