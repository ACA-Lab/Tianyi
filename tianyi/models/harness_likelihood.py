"""Score a continuation using the same Hugging Face backend as MMLU."""

import argparse
import json

from huggingface_hub import snapshot_download
from lm_eval.api.instance import Instance
from lm_eval.models.huggingface import HFLM


def main(config_path, **model_overrides):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--continuation", required=True)
    args = parser.parse_args()
    config = json.loads(config_path.read_text())
    model_args = {**config.get("model_args", {}), **model_overrides}
    model = HFLM(
        pretrained=snapshot_download(**config["checkpoint"]),
        dtype="bfloat16",
        max_length=config["max_length"],
        batch_size=1,
        device="cuda:0",
        **model_args,
    )
    request = Instance(
        request_type="loglikelihood",
        doc={},
        arguments=(args.prompt, args.continuation),
        idx=0,
    )
    log_probability, _ = model.loglikelihood([request])[0]
    print(log_probability)
