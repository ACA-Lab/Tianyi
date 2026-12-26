from pathlib import Path

from tianyi.models.score_sde_ve import run


def main(device="cuda"):
    run(Path(__file__).with_name("config.json"), device)


if __name__ == "__main__":
    main()
