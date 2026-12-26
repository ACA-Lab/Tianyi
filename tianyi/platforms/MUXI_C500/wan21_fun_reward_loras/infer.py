"""Generate Wan2.1 Fun videos with the HPS2.1 reward LoRA on MetaX C500."""

from pathlib import Path

from tianyi.models.wan21_fun_reward_loras import infer

if __name__ == "__main__":
    infer.generate(Path(infer.__file__).with_name("config.json"))
