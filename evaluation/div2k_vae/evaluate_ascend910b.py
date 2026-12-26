import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.ascend910b import evaluate

if __name__ == "__main__":
    evaluate("div2k_vae", ["sdxl_vae", "sdxl_vae_fp16_fix", "sd_vae_ft_mse"], "div2k")
