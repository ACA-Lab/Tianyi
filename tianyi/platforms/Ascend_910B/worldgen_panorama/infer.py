from tianyi.models.worldgen_panorama.infer import format_prompt
from tianyi.platforms.Ascend_910B.flux import main

if __name__ == "__main__":
    main("worldgen_panorama", format_prompt=format_prompt)
