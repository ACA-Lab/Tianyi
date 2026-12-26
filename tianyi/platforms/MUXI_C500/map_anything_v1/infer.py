"""Estimate scene depth and cameras with MapAnything v1 on MetaX C500."""

from tianyi.models.map_anything_v1.infer import load_model
from tianyi.models.mapanything import main

if __name__ == "__main__":
    main(load_model)
