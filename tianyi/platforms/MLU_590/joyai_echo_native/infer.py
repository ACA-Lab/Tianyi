"""Generate text-conditioned video and audio with the native JoyAI-Echo engine."""

import json
import sys
from pathlib import Path
from shutil import move
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download

from tianyi.models.modelscope_files import download_files
from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MLU_590.precision import set_precision

HERE = Path(__file__).resolve().parent


def main():
    requests = read_requests(__doc__)
    set_precision()
    sys.modules.update(
        xformers=None, flash_attn_interface=None, transformer_engine=None
    )
    from joyai_echo_author import InferenceConfig, InferenceEngine

    config = json.loads((HERE / "config.json").read_text())
    gemma = json.loads((HERE.parents[2] / "models/joyai_echo_gemma.json").read_text())
    settings = InferenceConfig(
        HERE / "inference.yaml",
        checkpoint=hf_hub_download(**config["checkpoint"]),
        gemma_path=str(download_files(**gemma)),
    )
    engine = InferenceEngine(settings)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        prompts = []
        for index, row in enumerate(requests):
            prompt_file = root / f"{index:05d}.json"
            prompt_file.write_text(
                json.dumps(
                    {"prompts": [row["prompt"]], "seed": row["seed"]},
                    ensure_ascii=False,
                )
            )
            prompts.append(prompt_file)

        encoded = engine.encode_all_prompts(prompts)
        engine.load_generator()
        for prompt_file, row in zip(prompts, requests, strict=True):
            settings.seed = row["seed"]
            generated = root / prompt_file.stem
            engine.run_prompt_file(prompt_file, generated, encoded[prompt_file])
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            move(generated / "combined_shots.mp4", output)


if __name__ == "__main__":
    main()
