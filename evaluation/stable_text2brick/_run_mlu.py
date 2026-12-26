"""Score BrickGPT with the shared StableText2Brick connectivity test."""

from evaluation.stable_text2brick.evaluate import main
from tianyi.platforms.MLU_590.brickgpt.infer import generate_structure
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0", generate_fn=generate_structure)
