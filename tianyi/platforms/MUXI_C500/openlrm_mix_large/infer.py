"""Reconstruct a colored mesh with OpenLRM Mix-Large 1.1 on MetaX C500."""

from tianyi.models import openlrm
from tianyi.models.openlrm_mix_large.infer import load_model

if __name__ == "__main__":
    openlrm.run(load_model)
