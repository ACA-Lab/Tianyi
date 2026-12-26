"""Sample Spectral Forcing images on MLU590."""

from tianyi.models.spectral_forcing_700m.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main("mlu:0")
