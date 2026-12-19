"""Generate class-conditioned CIFAR-10 images with R3GAN on MetaX C500."""

from functools import partial
from pathlib import Path

import legacy
from legacy import load_network_pkl

from tianyi.models.r3gan_cifar10 import infer
from tianyi.platforms.MUXI_C500.r3gan_cifar10.convolution import (
    basis,
    first_conv,
    residual_conv,
)


def load_generator(stream):
    networks = load_network_pkl(stream)
    generator = networks["G_ema"]
    first = generator.Model.MainLayers[0]
    projection = first.Layers[0].LinearLayer
    projection.forward = partial(basis, projection)
    for name, module in generator.named_modules():
        if type(module).__name__ == "Convolution":
            conv = (
                first_conv if name.startswith("Model.MainLayers.0.") else residual_conv
            )
            module.forward = partial(conv, module.Layer)

    # The shared loader moves the whole EMA network to the card after loading.
    forward = first.forward

    def run_basis(x):
        if projection.weight.is_cuda:
            first.cpu()
        return forward(x.cpu()).to(x.device)

    first.forward = run_basis
    return networks


if __name__ == "__main__":
    legacy.load_network_pkl = load_generator
    infer.main(Path(infer.__file__).with_name("config.json"))
