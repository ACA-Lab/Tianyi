"""Generate OmniArt images on MetaX C500."""

from torch_utils.ops import bias_act, upfirdn2d

from tianyi.models.stylegan2_omniart.infer import main


def run():
    # Select NVIDIA's PyTorch implementations instead of the CUDA extensions.
    bias_act._init = lambda: False
    upfirdn2d._init = lambda: False
    main()


if __name__ == "__main__":
    run()
