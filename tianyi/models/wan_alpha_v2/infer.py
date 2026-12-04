"""Generate transparent video with the native Wan-Alpha v2 Gaussian mask."""

from pathlib import Path

from tianyi.models.wan_alpha_native.infer import main

if __name__ == "__main__":
    main(Path(__file__).with_name("config.json"))
