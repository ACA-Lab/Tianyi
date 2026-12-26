"""Remove reflections with WindowSeat on two MLU590 cards."""

from tianyi.models.windowseat.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(accelerator="mlu")
