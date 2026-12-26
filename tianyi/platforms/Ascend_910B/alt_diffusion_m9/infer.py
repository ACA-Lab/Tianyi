from tianyi.models.alt_diffusion_m9.infer import load_pipeline
from tianyi.platforms.Ascend_910B.alt import main
from tianyi.platforms.Ascend_910B.attention import fp32_attention

if __name__ == "__main__":
    with fp32_attention():
        main("alt_diffusion_m9", load_pipeline)
