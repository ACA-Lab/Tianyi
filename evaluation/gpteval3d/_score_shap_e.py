"""Score Shap-E views with OpenAI CLIP on MLU590."""

from evaluation.gpteval3d.score import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
