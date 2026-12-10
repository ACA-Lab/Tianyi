"""Generate Fable 5 vintage illustrations with the LTX 2.3 video workflow."""

from pathlib import Path

from torch.hub import download_url_to_file, get_dir

from tianyi.models.comfy_video import run_text_to_video


def prepare_style(work, config):
    style = config["style_lora"]
    checkpoint = Path(get_dir()) / "civitai" / style["sha256"] / style["filename"]
    if not checkpoint.is_file():
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        download_url_to_file(style["url"], str(checkpoint), hash_prefix=style["sha256"])
    (work / "models" / "loras" / style["filename"]).symlink_to(checkpoint)


def main(*, server_args=None):
    run_text_to_video(
        Path(__file__).resolve().parent,
        "5",
        __doc__,
        prepare_style,
        server_args=server_args,
    )


if __name__ == "__main__":
    main()
