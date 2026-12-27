from tianyi.models.versatile_diffusion_dual_guided.infer import edit, load_pipeline
from tianyi.platforms.Ascend_910B.sd15_edit import main

if __name__ == "__main__":
    main("versatile_diffusion_dual_guided", load_pipeline, edit)
