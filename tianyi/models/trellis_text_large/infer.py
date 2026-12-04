"""Generate a mesh from text with TRELLIS Text Large."""

from pathlib import Path

from tianyi.models.trellis_text import main

if __name__ == "__main__":
    main(Path(__file__).with_name("config.json"))
