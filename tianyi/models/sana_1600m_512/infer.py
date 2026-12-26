"""Generate images with SANA-1600M 512px."""

from pathlib import Path

from tianyi.models.sana_native import run


def main():
    run(Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
