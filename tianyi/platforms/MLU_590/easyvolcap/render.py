"""Run the shared EasyVolcap render capture with MLU device bindings."""

import sys

from .compat import (
    configure_precision,
    install_device_api,
    install_render_inputs,
    install_tensor_movement,
)


def main():
    sys.argv.extend(("base_device=mlu", "ignore_breakpoint=True"))
    install_device_api()
    from easyvolcap.dataloaders.datasets import image_based_dataset  # noqa: F401
    from easyvolcap.scripts import main as easyvolcap

    from tianyi.models.easyvolcap import _render  # noqa: F401

    install_render_inputs()
    install_tensor_movement()
    easyvolcap.setup_deterministic = configure_precision(easyvolcap.setup_deterministic)
    easyvolcap.main()


if __name__ == "__main__":
    main()
