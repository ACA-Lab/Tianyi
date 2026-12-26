"""Generate image-conditioned AlayaWorld clips on four MetaX C500 cards."""

import os

from tianyi.models.alayaworld.infer import main

if __name__ == "__main__":
    os.environ["ALAYA_USE_FA3"] = "0"
    main()
