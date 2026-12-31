from tianyi.models.qwen_edit_lora import edit_contained, load_lightning
from tianyi.platforms.Ascend_910B.qwen_edit import run_sequential

if __name__ == "__main__":
    run_sequential("qwen_edit_multiple_angles", edit_contained, load=load_lightning)
