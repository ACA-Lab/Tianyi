from tianyi.models.qwen_edit_lora import edit_rgb
from tianyi.platforms.Ascend_910B.qwen_edit import run_checkpoint

if __name__ == "__main__":
    run_checkpoint("qwen_image_edit_pruning", edit_rgb, original=True)
