"""Generate a dragon egg from shape, color and seed on MetaX C500."""

from tianyi.models.syn_dragons_my.infer import load_model as load_decoder
from tianyi.models.syn_dragons_my.infer import main


def load_model():
    return load_decoder().cuda()


if __name__ == "__main__":
    main(load_model)
