"""Sample FastWan QAD SA2 in the recorded dense BF16 A100 mode."""

import json
import tempfile
from pathlib import Path

from fastvideo import VideoGenerator
from fastvideo.api.sampling_param import SamplingParam
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.video_diffusion import read_requests


def main(description=__doc__):
    requests = read_requests(description)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    base = Path(snapshot_download(**config["base"]))
    weights = Path(hf_hub_download(**config["checkpoint"]))
    with tempfile.TemporaryDirectory() as tmp:
        # The loader inspects the transformer's keys in the base directory before applying the override.
        root = Path(tmp) / "run_base"
        (root / "transformer").mkdir(parents=True)
        for name in (
            "model_index.json",
            "scheduler",
            "text_encoder",
            "tokenizer",
            "vae",
        ):
            (root / name).symlink_to(base / name)
        (root / "transformer/config.json").symlink_to(base / "transformer/config.json")
        (root / "transformer/diffusion_pytorch_model.safetensors").symlink_to(weights)
        generator = VideoGenerator.from_pretrained(
            str(root),
            num_gpus=1,
            use_fsdp_inference=False,
            text_encoder_cpu_offload=True,
            pin_cpu_memory=False,
            dit_cpu_offload=False,
            vae_cpu_offload=False,
            init_weights_from_safetensors=str(weights),
            enable_torch_compile=False,
        )
        try:
            for row in requests:
                output = Path(row["output"])
                output.parent.mkdir(parents=True, exist_ok=True)
                sampling = SamplingParam(seed=row["seed"], **config["sampling"])
                result = generator.generate_video(
                    row["prompt"],
                    sampling_param=sampling,
                    output_path=str(output),
                    save_video=True,
                )
                Path(result["video_path"]).replace(output)
        finally:
            generator.shutdown()


if __name__ == "__main__":
    main()
