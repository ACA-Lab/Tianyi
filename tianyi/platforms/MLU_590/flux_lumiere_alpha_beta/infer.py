"""Run the Lumière Alpha workflow on one MLU590."""

from tianyi.models.flux_lumiere_alpha_beta.infer import run
from tianyi.platforms.MLU_590.comfy_ltx import headless_server


def prepare_server(work, config):
    # Cast FP8 weights to BF16 on the host before moving the model to MLU.
    config["server_args"].remove("--highvram")
    config["server_args"].extend(("--base-directory", "/opt/tianyi/comfy-gguf"))
    headless_server(work, config)


if __name__ == "__main__":
    run(prepare_adapter=prepare_server)
