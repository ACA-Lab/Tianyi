from tianyi.models.sd15_img2img import edit, load_pipeline
from tianyi.platforms.Ascend_910B.attention import fp32_attention
from tianyi.platforms.Ascend_910B.sd15_edit import main

if __name__ == "__main__":
    with fp32_attention():
        main("eimis_anime_diffusion_img2img", load_pipeline, edit)
