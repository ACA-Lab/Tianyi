"""Run the MistoLine FLUX.dev workflow with C500 projections."""

import shutil
import subprocess
from pathlib import Path

from tianyi.models.mistoline_flux_dev import infer
from tianyi.models.mistoline_flux_dev.infer import prepare_plugin


def prepare_c500_plugin(work, source):
    prepare_plugin(work, source)
    # Patch only this run's node. The A100 loader links to the shared cache.
    plugin = work / "custom_nodes" / "MistoControlNetFlux"
    cache = plugin.resolve()
    plugin.unlink()
    shutil.copytree(cache, plugin)
    patch = Path(__file__).with_name("mistoline.patch")
    subprocess.run(["patch", "-p1", "--fuzz=0", "-i", patch], cwd=plugin, check=True)


if __name__ == "__main__":
    infer.prepare_plugin = prepare_c500_plugin
    infer.main()
