"""Score digit samples with the frozen MNIST classifier on MLU590."""

from evaluation.mnist_kid.score import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
