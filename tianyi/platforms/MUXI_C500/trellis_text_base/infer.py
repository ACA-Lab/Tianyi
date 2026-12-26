"""Generate a mesh from text with TRELLIS Text Base on MetaX C500."""

from pathlib import Path

from tianyi.models.trellis_text import main
from tianyi.models.trellis_text_base import infer as reference

if __name__ == "__main__":
    main(Path(reference.__file__).with_name("config.json"))
