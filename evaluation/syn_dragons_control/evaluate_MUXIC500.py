"""Evaluate 100 fixed shape and color conditions on MetaX C500."""

from evaluation.syn_dragons_control.evaluate import main
from tianyi.platforms.MUXI_C500.syn_dragons_my.infer import load_model

if __name__ == "__main__":
    main(load_model)
