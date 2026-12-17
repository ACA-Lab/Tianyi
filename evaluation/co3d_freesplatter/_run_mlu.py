"""Run the CO3D pose benchmark with FP32 patch embeddings on MLU590."""

from evaluation.co3d_freesplatter.score import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision(convolution_tf32=False)
    main(device="mlu:0")
