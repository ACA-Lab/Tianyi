from tianyi.models.sulphur_2_distill_mlx_q4.convert import prepare_checkpoint
from tianyi.platforms.Ascend_910B.comfy_ltx import main

if __name__ == "__main__":
    main(
        "sulphur_2_distill_mlx_q4",
        prompt_node="4",
        seed_nodes=("12", "35"),
        prepare_adapter=prepare_checkpoint,
    )
