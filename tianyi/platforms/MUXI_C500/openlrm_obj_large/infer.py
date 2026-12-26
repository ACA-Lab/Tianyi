"""Reconstruct a colored mesh with OpenLRM Objaverse Large on MetaX C500."""

from tianyi.models import openlrm
from tianyi.models.openlrm_obj_large.infer import load_model

if __name__ == "__main__":
    openlrm.run(load_model)
