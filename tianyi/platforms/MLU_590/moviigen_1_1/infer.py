"""Generate a video with MoviiGen 1.1 on one MLU590."""

import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.wan_fp32_autocast import install

CONFIG = Path(__file__).resolve().parents[3] / "models/moviigen_1_1/config.json"


def encode_prompts(prompts, config, checkpoint, device):
    from wan.modules.t5 import T5EncoderModel

    encoder = T5EncoderModel(
        text_len=config.text_len,
        dtype=config.t5_dtype,
        device=device,
        checkpoint_path=str(checkpoint / config.t5_checkpoint),
        tokenizer_path=str(checkpoint / config.t5_tokenizer),
    )
    with torch.inference_mode():
        return {
            prompt: encoder([prompt], device)[0].cpu().contiguous()
            for prompt in prompts
        }


def main():
    requests = read_requests(__doc__)
    config = json.loads(CONFIG.read_text())
    checkpoint = Path(snapshot_download(**config["checkpoint"]))
    torch.mlu.set_device(0)
    set_precision()
    install()

    from wan import WanT2V
    from wan.configs import WAN_CONFIGS
    from wan.utils.utils import cache_video

    # Finish T5 encoding before the 14B transformer occupies the card.
    model = WAN_CONFIGS["t2v-14B"]
    prompts = dict.fromkeys(
        [model.sample_neg_prompt, *(row["prompt"] for row in requests)]
    )
    contexts = encode_prompts(prompts, model, checkpoint, torch.device("mlu:0"))
    torch.mlu.empty_cache()

    def cached_contexts(texts, device):
        return [contexts[text].to(device, copy=True) for text in texts]

    pipe = WanT2V(config=model, checkpoint_dir=str(checkpoint), t5_cpu=True)
    pipe.text_encoder = cached_contexts
    for row in requests:
        video = pipe.generate(row["prompt"], seed=row["seed"], **config["sampling"])
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        saved = cache_video(
            video[None].detach().cpu(),
            save_file=str(output),
            fps=model.sample_fps,
            nrow=1,
            normalize=True,
            value_range=(-1, 1),
        )
        if saved is None:
            raise RuntimeError(f"Could not encode {output}")


if __name__ == "__main__":
    main()
