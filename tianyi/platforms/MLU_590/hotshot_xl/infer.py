"""Generate an eight-frame Hotshot-XL clip on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.hotshot_video import generate

    config = Path(__file__).resolve().parents[3] / "models/hotshot_xl/config.json"
    generate(config, device="mlu:0")
