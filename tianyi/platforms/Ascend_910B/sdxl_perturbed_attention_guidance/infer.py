from tianyi.models.sdxl_perturbed_attention_guidance.infer import load_pipeline
from tianyi.platforms.Ascend_910B.sdxl import main

if __name__ == "__main__":
    main("sdxl_perturbed_attention_guidance", load_pipeline)
