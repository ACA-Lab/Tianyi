"""Score NAFNet denoising on the fixed 50 SIDD blocks using ImgEdit Judge."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(benchmark="sidd_denoise")
