"""Animate a reference image with Remade Matrix Shot."""

from tianyi.platforms.Ascend_910B.remade_wan import generate_video


def main():
    generate_video("remade_matrix_shot", __doc__)


if __name__ == "__main__":
    main()
