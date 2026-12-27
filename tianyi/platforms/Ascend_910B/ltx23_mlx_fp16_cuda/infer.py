from tianyi.models.ltx23_mlx_fp16_cuda.pack import resolve_component
from tianyi.platforms.Ascend_910B.comfy_ltx import main

if __name__ == "__main__":
    main(
        "ltx23_mlx_fp16_cuda",
        prompt_node="4",
        seed_nodes=("12", "35"),
        resolve=resolve_component,
    )
