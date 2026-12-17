"""Generate Matrix-Game clips on one MLU590."""

from tianyi.models.matrix_game.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main()
