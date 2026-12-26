"""Score LOVEU-TGVE videos with CLIP on MLU590."""

from evaluation.loveu_tgve._benchmark import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
