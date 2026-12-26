import json
from pathlib import Path

from tianyi.models.unconditional_ddpm import load_flat_pipeline, parse_args
from tianyi.platforms.Ascend_910B.ddpm import generate
from tianyi.platforms.Ascend_910B.device import use_fp32


def save_digit(image, args, position):
    image.convert("RGB").save(args.output_dir / f"seed-{args.seed + position}.png")


def main():
    args = parse_args()
    use_fp32()
    config = Path(__file__).resolve().parents[3] / "models/ddpm_mnist/config.json"
    settings = json.loads(config.read_text())
    pipe = load_flat_pipeline(settings["repo_id"], settings["revision"], device="npu:0")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    generate(pipe, settings, args, batch_size=20, philox=True, save=save_digit)


if __name__ == "__main__":
    main()
