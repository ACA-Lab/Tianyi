from tianyi.models.aom3_hll4_final.infer import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main


def load_aom3(config, *, device):
    # The original A100 and 910B runs used the CLIP-L files from FLUX.1 Schnell.
    clip = {
        "repo_id": "unsloth/FLUX.1-schnell",
        "revision": "9df3faa7ae3b6ddf0b2b69bb78616372897cc65c",
    }
    return load_pipeline(dict(config, clip=clip, clip_in_root=False), device=device)


if __name__ == "__main__":
    main("aom3_hll4_final", load_aom3)
