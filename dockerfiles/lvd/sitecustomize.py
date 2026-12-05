import sys

from diffusers.models.transformers import transformer_2d

# The LVD UNet imports the pre-0.36 module path.
sys.modules["diffusers.models.transformer_2d"] = transformer_2d
