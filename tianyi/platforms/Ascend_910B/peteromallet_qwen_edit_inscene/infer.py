from tianyi.models.peteromallet_qwen_edit_inscene.infer import edit
from tianyi.models.qwen_edit_lora import EDIT
from tianyi.platforms.Ascend_910B.qwen_edit import main

if __name__ == "__main__":
    main("peteromallet_qwen_edit_inscene", edit, staged=True, eager_rms=True, base=EDIT)
