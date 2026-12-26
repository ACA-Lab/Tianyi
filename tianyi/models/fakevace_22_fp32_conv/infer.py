"""Generate a FakeVace2.2 clip with TF32 disabled in the ComfyUI server."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

MODEL = Path(__file__).resolve().parents[1] / "fakevace_22"


def main(server_module, prepare_server=None):
    def prepare(work, config):
        config["server_args"] = []
        if prepare_server:
            prepare_server(work, config)

    run_text_workflow(
        MODEL,
        "2",
        __doc__,
        seed_nodes=("11",),
        seed_field="noise_seed",
        save_node="16",
        server_module=server_module,
        prepare_adapter=prepare,
    )


if __name__ == "__main__":
    main("tianyi.models.wan_comfy_server")
