"""Score the C500 turntable with the CPU Inception model."""

from evaluation.isotropic3d_gso.score import main

if __name__ == "__main__":
    main(device="cpu")
