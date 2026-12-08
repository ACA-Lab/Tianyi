"""Replace the head in a base image using a second reference image."""

from pathlib import Path

from huggingface_hub import snapshot_download

from tianyi.models.comfy_video import run_image_workflow


def prepare_rmbg(work, config):
    model = snapshot_download(
        "1038lab/RMBG-2.0",
        revision="1cd4787601caeb4c8e826dba7ea8e2163b5208df",
        allow_patterns=[
            "config.json",
            "model.safetensors",
            "birefnet.py",
            "BiRefNet_config.py",
        ],
    )
    cache = work / "models" / "RMBG"
    cache.mkdir()
    (cache / "RMBG-2.0").symlink_to(model, target_is_directory=True)
    (work / "custom_nodes").mkdir(exist_ok=True)
    config["server_args"].extend(["--base-directory", str(work)])


def run_head_swap(
    model_dir, description, *, load_workflow=None, prepare_adapter=prepare_rmbg
):
    run_image_workflow(
        model_dir,
        description,
        load_workflow=load_workflow,
        image_node=("76", "81"),
        prompt_node="117",
        seed_nodes=("110",),
        save_node="163",
        copy_input=True,
        prepare_adapter=prepare_adapter,
    )


if __name__ == "__main__":
    run_head_swap(Path(__file__).resolve().parent, __doc__)
