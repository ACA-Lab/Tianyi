"""Apply the ReStyle IC-LoRA to a clip on MLU590."""

import os

from tianyi.models.ltx23_restyle.infer import main
from tianyi.platforms.MLU_590.ltx_restoration import prepare_server


def prepare_restyle(work, config):
    prepare_server(work, config)
    # Keep the same LoRA layers resident as the 40 GB A100 run.
    budget = work / "weight_budget"
    budget.write_text("27856441285")
    os.environ["TIANYI_LTX_WEIGHT_BUDGET"] = str(budget)


if __name__ == "__main__":
    main(prepare_restyle)
