"""Generate a four-second MagiHuman clip on MLU590."""

from tianyi.models.davinci_magihuman_fp8.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main()
