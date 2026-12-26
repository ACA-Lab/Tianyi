"""Run Redshift Diffusion 768 on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    run_pretrained("redshift_diffusion_768", __doc__)
