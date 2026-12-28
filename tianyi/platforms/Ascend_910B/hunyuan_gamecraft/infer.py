"""Run GameCraft on one 910B."""

import os

from tianyi.models.hunyuan_gamecraft.infer import main


def configure():
    os.environ.update(DISABLE_SP="1", NUM_GPU="1", CPU_OFFLOAD="1")


if __name__ == "__main__":
    configure()
    main(launcher=())
