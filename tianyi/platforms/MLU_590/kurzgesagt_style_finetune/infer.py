"""Run Kurzgesagt Style Fine-tune on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    run_pretrained("kurzgesagt_style_finetune", __doc__)
