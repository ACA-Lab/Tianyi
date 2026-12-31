from tianyi.models.xinsir_union_sdxl import infer
from tianyi.platforms.Ascend_910B.sdxl_controlnet import run_with_cpu_noise

if __name__ == "__main__":
    run_with_cpu_noise(infer, infer.load_dpm_pipeline, infer.generate_from_map)
