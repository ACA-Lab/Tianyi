"""Generate MuseV ReferenceNet clips on one Ascend 910B."""

import os

from tianyi.models.musev.infer import main

if __name__ == "__main__":
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    main()
