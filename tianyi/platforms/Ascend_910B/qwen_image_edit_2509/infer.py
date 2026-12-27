from tianyi.models.qwen_image_edit_2511.infer import edit
from tianyi.platforms.Ascend_910B.qwen_edit import run_checkpoint

if __name__ == "__main__":
    run_checkpoint("qwen_image_edit_2509", edit)
