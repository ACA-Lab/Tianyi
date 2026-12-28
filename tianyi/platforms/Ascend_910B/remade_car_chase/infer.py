"""Generate a 49-frame camera move with Remade Car Chase."""

from tianyi.platforms.Ascend_910B.remade_wan import generate_video


def main():
    generate_video("remade_car_chase", __doc__)


if __name__ == "__main__":
    main()
