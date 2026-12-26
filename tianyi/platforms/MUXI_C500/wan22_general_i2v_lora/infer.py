"""Generate videos with the Wan 2.2 General I2V LoRA on MetaX C500."""

from pathlib import Path

from tianyi.models.wan_distilled_lightx2v import generate

if __name__ == "__main__":
    config = Path(__file__).parents[3] / "models/wan22_general_i2v_lora/config.json"
    generate(config, sampling_overrides={"modulate_type": "torch"})
