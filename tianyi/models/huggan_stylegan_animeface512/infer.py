from pathlib import Path

from tianyi.models.genforce_stylegan import main

if __name__ == "__main__":
    main(Path(__file__).with_name("config.json"))
