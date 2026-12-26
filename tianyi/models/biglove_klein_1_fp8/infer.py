"""Generate an image with the BigLoveKlein1 FP8 checkpoint."""

from pathlib import Path

from safetensors.torch import load_file, save_file

from tianyi.models.comfy_video import run_text_workflow


def prepare_qwen(work, config):
    directory = work / "models" / "text_encoders"
    tensors = {}
    for model in config["models"]:
        if model["folder"] == "text_encoders":
            shard = directory / Path(model["filename"]).name
            tensors.update(load_file(str(shard)))
    save_file(tensors, str(directory / "qwen_3_8b_bf16.safetensors"))


def main():
    run_text_workflow(
        Path(__file__).resolve().parent,
        "6",
        __doc__,
        prepare_qwen,
        seed_nodes=("25",),
        save_node="9",
        output_prefix="image",
    )


if __name__ == "__main__":
    main()
