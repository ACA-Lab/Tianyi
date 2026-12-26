"""Run Wan2.1 Cyberpunk Realistic LoRA on Ascend 910B."""

from tianyi.platforms.Ascend_910B.comfy_wan import animate_with_lora

if __name__ == "__main__":
    animate_with_lora("wan21_cyberpunk_realistic")
