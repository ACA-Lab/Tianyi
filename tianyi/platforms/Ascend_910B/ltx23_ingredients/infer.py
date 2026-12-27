from tianyi.models.ltx23_ingredients.infer import pad_reference
from tianyi.platforms.Ascend_910B.comfy_ltx import main

if __name__ == "__main__":
    main("ltx23_ingredients", image_node="24", prepare_image=pad_reference)
