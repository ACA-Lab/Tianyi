"""Generate images with Midu Chinese Style Stable Diffusion 2 v0.1."""

from pathlib import Path

from diffusers import EulerDiscreteScheduler
from transformers import BertTokenizer

from tianyi.models.stable_diffusion import load_pipeline as load_stable_diffusion
from tianyi.models.text_to_image import download_component, run_cli


class CLIPTokenizerRoberta(BertTokenizer):
    """Wrap the released BERT WordPiece vocabulary with Midu's CLIP boundary IDs."""

    def build_inputs_with_special_tokens(self, token_ids_0, token_ids_1=None):
        sequence = [49406, *token_ids_0, 49407]
        if token_ids_1 is not None:
            sequence.extend([*token_ids_1, 49407])
        return sequence


def load_pipeline(config, *, device="cuda:0"):
    directory = download_component(
        config["checkpoint"],
        "tokenizer",
        ["vocab.txt", "tokenizer_config.json", "special_tokens_map.json"],
    )
    tokenizer = CLIPTokenizerRoberta.from_pretrained(directory, local_files_only=True)
    scheduler = EulerDiscreteScheduler.from_config(config["scheduler"])
    return load_stable_diffusion(
        config, device=device, tokenizer=tokenizer, scheduler=scheduler, upcast_vae=True
    )


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
