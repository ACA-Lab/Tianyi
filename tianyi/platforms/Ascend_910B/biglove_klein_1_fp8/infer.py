"""Generate images with BigLoveKlein1 FP8 on Ascend 910B."""

from tianyi.models.biglove_klein_1_fp8.infer import prepare_qwen
from tianyi.platforms.Ascend_910B.comfy_klein import main


def merge_encoder(work, config, graph):
    prepare_qwen(work, config)


if __name__ == "__main__":
    main(
        "biglove_klein_1_fp8",
        prompt_node="6",
        seed_node="25",
        setup=merge_encoder,
        work_dir="/outputs",
    )
