from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main("xynon_experimental12b", load_sd15_single_file)
