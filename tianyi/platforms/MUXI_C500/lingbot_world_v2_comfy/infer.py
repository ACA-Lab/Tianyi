"""Animate a still with LingBot World V2 14B Q6_K on MetaX C500."""

from tianyi.models.lingbot_world_v2_comfy.infer import main

if __name__ == "__main__":
    main(extra_server_args=("--disable-dynamic-vram",))
