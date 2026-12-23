"""Generate a 7th Heaven Izumi Abyssdiff image with two Karras passes."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow


def main(prepare_adapter=None):
    run_text_workflow(
        Path(__file__).resolve().parent,
        "2",
        __doc__,
        prepare_adapter=prepare_adapter,
        seed_nodes=("5", "7"),
        seed_field="seed",
        save_node="9",
        output_prefix="image",
    )


if __name__ == "__main__":
    main()
