"""Restore a video or a folder of frames with SwiftVR on MetaX C500."""

import sys


def main():
    # Keep the explicit SDPA path from probing optional CUDA packages.
    sys.modules.update(flash_attn=None, deepspeed=None)
    from tianyi.models.swiftvr.infer import main as restore

    restore()


if __name__ == "__main__":
    main()
