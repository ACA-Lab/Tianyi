from tianyi.models.obscura_remova.infer import parse_request, save_guide
from tianyi.platforms.Ascend_910B.comfy_ltx import main

if __name__ == "__main__":
    main("obscura_remova", requests=[parse_request()], prepare_input=save_guide)
