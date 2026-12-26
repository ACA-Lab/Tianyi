from tianyi.models.live_arca_mix.infer import load_checkpoint
from tianyi.models.text_to_image import download_component
from tianyi.platforms.Ascend_910B.attention import fp32_attention
from tianyi.platforms.Ascend_910B.stable_diffusion import main


def load_pipeline(config, device):
    clip = {
        "repo_id": "ostris/Flex.1-alpha",
        "revision": "5dd0b1bc2a9421b891abcf7c9218993f696dd550",
    }
    encoder = download_component(clip, "text_encoder", ["config.json"])
    tokens = download_component(
        clip,
        "tokenizer",
        [
            "merges.txt",
            "vocab.json",
            "special_tokens_map.json",
            "tokenizer_config.json",
        ],
    )
    return load_checkpoint(config, str(encoder), tokens, device, cache_yaml=True)


if __name__ == "__main__":
    with fp32_attention():
        main("live_arca_mix", load_pipeline)
