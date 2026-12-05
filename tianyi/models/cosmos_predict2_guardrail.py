"""Load the native Cosmos Predict2 guardrail from its pinned Hugging Face snapshots."""

import json
from functools import partial
from pathlib import Path
from unittest.mock import patch

from cosmos_guardrail import cosmos_guardrail
from huggingface_hub import snapshot_download


class CosmosSafetyChecker(cosmos_guardrail.CosmosSafetyChecker):
    def to(self, *args, **kwargs):
        # Accelerate expects Module.to() to return the module.
        super().to(*args, **kwargs)
        return self


def load_guardrail():
    config = json.loads(Path(__file__).with_suffix(".json").read_text())
    guardrail = snapshot_download(**config["guardrail"])
    qwen = snapshot_download(**config["guardrail_text"])
    with (
        patch.object(cosmos_guardrail, "snapshot_download", return_value=guardrail),
        patch.object(
            cosmos_guardrail, "Qwen3Guard", partial(cosmos_guardrail.Qwen3Guard, qwen)
        ),
    ):
        return CosmosSafetyChecker()
