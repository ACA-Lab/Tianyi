"""Reconstruct a colored mesh with OpenLRM Objaverse Base on MetaX C500."""

from tianyi.models import openlrm
from tianyi.models.openlrm_obj_base.infer import load_model

if __name__ == "__main__":
    openlrm.run(load_model)
