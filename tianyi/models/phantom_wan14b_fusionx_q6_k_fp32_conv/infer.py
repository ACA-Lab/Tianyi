"""Animate a reference image with Phantom Wan 14B and TF32 disabled."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video

MODEL = Path(__file__).resolve().parents[1] / "phantom_wan14b_fusionx_q6_k"


def main(server_module, prepare_adapter=None):
    run_image_to_video(
        MODEL,
        __doc__,
        image_node="4",
        prompt_node="5",
        seed_nodes=("9",),
        seed_field="seed",
        save_node="18",
        copy_input=True,
        prepare_adapter=prepare_adapter,
        server_module=server_module,
    )


if __name__ == "__main__":
    main("tianyi.models.wan_comfy_server")
