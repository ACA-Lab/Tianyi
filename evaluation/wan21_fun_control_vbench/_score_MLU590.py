"""Score a 49-frame Wan Fun Control WebP with the shared VBench judges."""

from evaluation.wan21_fun_control_vbench.evaluate import main

if __name__ == "__main__":
    main(device="cpu")
