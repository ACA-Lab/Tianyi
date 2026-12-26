"""Generate images with MintLab FLUX-Krea-BLAZE."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow


def main(prepare_adapter=None, server_module=None):
    run_text_workflow(
        Path(__file__).resolve().parent,
        "6",
        __doc__,
        prepare_adapter=prepare_adapter,
        server_module=server_module,
        seed_nodes=("81",),
        seed_field="value",
        save_node="56",
        output_prefix="image",
    )


if __name__ == "__main__":
    main()
