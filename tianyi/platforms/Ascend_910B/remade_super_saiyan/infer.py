"""Animate a reference image with Remade Super Saiyan."""

from tianyi.platforms.Ascend_910B.remade_wan import generate_video


def main():
    generate_video("remade_super_saiyan", __doc__)


if __name__ == "__main__":
    main()
