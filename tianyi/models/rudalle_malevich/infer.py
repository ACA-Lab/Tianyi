"""Generate 512-pixel images with the native ruDALL-E Malevich sampler."""

from pathlib import Path
from tempfile import TemporaryDirectory

import huggingface_hub
import torch
import transformers
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.text_to_image import run_cli


def cached_file(_url, cache_dir, force_filename, **_options):
    return str(Path(cache_dir) / force_filename)


def filter_logits(logits, top_k, top_p, *, stable=False):
    cutoff = torch.topk(logits, top_k)[0][..., -1, None]
    logits = logits.masked_fill(logits < cutoff, -torch.inf)
    ranked, indices = torch.sort(logits, descending=True, stable=stable)
    remove = ranked.softmax(dim=-1).cumsum(dim=-1) > top_p
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    return logits.masked_fill(remove.scatter(1, indices, remove), -torch.inf)


def load_pipeline(config, *, device="cuda:0"):
    # The published sampler uses the pre-v1 Hub cache layout and legacy logit filter.
    huggingface_hub.cached_download = cached_file
    transformers.top_k_top_p_filtering = filter_logits
    from rudalle import get_rudalle_model, get_tokenizer, get_vae

    checkpoint = hf_hub_download(**config["checkpoint"])
    auxiliary = Path(snapshot_download(**config["auxiliary"]))
    vae_name = "vqgan.gumbelf8-sber-dwt.model.ckpt"
    with TemporaryDirectory(prefix="rudalle-") as directory:
        cache = Path(directory)
        (cache / "Malevich").mkdir()
        (cache / "vae").mkdir()
        (cache / "Malevich" / config["checkpoint"]["filename"]).symlink_to(checkpoint)
        (cache / "vae" / vae_name).symlink_to(auxiliary / vae_name)
        model = get_rudalle_model(
            "Malevich", pretrained=True, fp16=True, device=device, cache_dir=directory
        )
        tokenizer = get_tokenizer(path=str(auxiliary / "bpe.model"))
        vae = get_vae(dwt=True, cache_dir=directory).to(device)
    return tokenizer, model, vae


def generate_image(pipeline, prompt, *, seed, **sampling):
    from rudalle.pipelines import generate_images

    tokenizer, model, vae = pipeline
    images, _ = generate_images(
        prompt, tokenizer, model, vae, images_num=1, bs=1, seed=seed, **sampling
    )
    return images[0]


def main():
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate_image,
    )


if __name__ == "__main__":
    main()
