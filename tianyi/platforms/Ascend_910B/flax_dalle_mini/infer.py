"""Generate a 256 × 256 image with Flax Community DALL-E Mini."""

from tianyi.platforms.Ascend_910B.dalle.generate import main
from tianyi.platforms.Ascend_910B.dalle.legacy import Bart

if __name__ == "__main__":
    main("flax_dalle_mini", "legacy", Bart, __doc__)
