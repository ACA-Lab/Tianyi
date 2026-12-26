"""Run Juggernaut XL Lightning on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion_xl import run_pretrained

if __name__ == "__main__":
    run_pretrained("juggernaut_xl_lightning", __doc__)
