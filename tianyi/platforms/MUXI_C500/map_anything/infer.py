"""Estimate scene depth and cameras with MapAnything on MetaX C500."""

from tianyi.models.map_anything.infer import load_model
from tianyi.models.mapanything import main

if __name__ == "__main__":
    main(load_model)
