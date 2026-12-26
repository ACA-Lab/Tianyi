"""Generate a 256 × 256 image with DALL-E Mini."""

from tianyi.platforms.Ascend_910B.dalle.generate import main
from tianyi.platforms.Ascend_910B.dalle.normformer import Bart

if __name__ == "__main__":
    main("dalle_mini", "mini", Bart, __doc__)
