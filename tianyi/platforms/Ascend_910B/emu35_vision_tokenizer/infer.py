"""Reconstruct an RGB image and save its Emu3.5 token IDs on Ascend 910B."""

from tianyi.models.emu35_vision_tokenizer.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    main("npu:0")
