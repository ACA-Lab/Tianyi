"""Score all 100 shape and color conditions with the MLU590 decoder."""

from evaluation.syn_dragons_control.evaluate import main
from tianyi.platforms.MLU_590.syn_dragons_my.infer import load_decoder

if __name__ == "__main__":
    main(load_decoder)
