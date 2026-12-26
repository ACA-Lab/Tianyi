from tianyi.models.diffusion_lora import load_named_adapter
from tianyi.platforms.Ascend_910B.sdxl import main

if __name__ == "__main__":
    main("archfey_anime", load_named_adapter)
