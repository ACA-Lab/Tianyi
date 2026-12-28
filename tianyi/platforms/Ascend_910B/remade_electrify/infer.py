"""Animate a reference image with Remade Electrify."""

from tianyi.platforms.Ascend_910B.remade_wan import generate_video


def main():
    generate_video("remade_electrify", __doc__)


if __name__ == "__main__":
    main()
