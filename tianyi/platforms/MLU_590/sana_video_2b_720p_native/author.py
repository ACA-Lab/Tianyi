"""Match the A100 latent draw and run the LTX-2 decoder on MLU590."""

from tianyi.platforms.MLU_590.a100_noise import load_table, normal_noise
from tianyi.platforms.MLU_590.sana_video_native import main as run_author


def main():
    # The author process switches HF_HOME to a temporary Gemma snapshot.
    load_table("sin")
    load_table("cos")

    import torch
    from torch.nn import functional

    from tianyi.platforms.MLU_590.sana_wm.compat import pad

    randn = torch.randn

    def draw(*args, **kwargs):
        generator = kwargs.get("generator")
        latent = randn(*args, **kwargs)
        if generator is None or latent.device.type != "mlu":
            return latent
        if latent.shape != (1, 128, 11, 22, 40) or latent.dtype != torch.float32:
            raise ValueError(f"Unexpected SANA latent {latent.shape}, {latent.dtype}")
        noise, _ = normal_noise(generator.initial_seed(), latent.numel())
        noise += 0.0  # The CUDA normal transform adds a positive zero mean.
        return torch.from_numpy(noise).view_as(latent).to(latent.device)

    original_pad = functional.pad
    functional.pad = pad
    torch.randn = draw
    try:
        run_author()
    finally:
        torch.randn = randn
        functional.pad = original_pad


if __name__ == "__main__":
    main()
