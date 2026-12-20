"""Animate a portrait with OmniAvatar on one MLU590."""

from tianyi.models.omniavatar_14b.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main()
