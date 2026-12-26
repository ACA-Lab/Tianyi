"""Generate images with the Z-Image Q4_K_S checkpoint on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_gguf_server


def prepare_server(work, config):
    args = config["server_args"]
    args[args.index("--async-offload") + 1] = "0"
    args.append("--highvram")
    prepare_gguf_server(work, config)


if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models/jayn7_z_image_q4_k_s"
    run_text_workflow(
        model,
        "8",
        __doc__,
        prepare_adapter=prepare_server,
        seed_nodes=("10",),
        seed_field="seed",
        save_node="18",
        output_prefix="image",
        server_module="tianyi.platforms.MLU_590.comfy_z_image_server",
    )
