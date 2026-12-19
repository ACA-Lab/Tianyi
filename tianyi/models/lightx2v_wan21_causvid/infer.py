"""Generate three causal video fragments with the original Wan2.1 CausVid runner."""

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import torch.nn.functional as F
from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import read_requests


def wan_sdpa(q, k, v, **kwargs):
    if q.ndim == 3:
        q, k, v = (x.permute(1, 0, 2).unsqueeze(0) for x in (q, k, v))
        output = F.scaled_dot_product_attention(q, k, v)
        return output.squeeze(0).permute(1, 0, 2).reshape(output.shape[2], -1)
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    output = F.scaled_dot_product_attention(q, k, v)
    return output.transpose(1, 2).reshape(output.shape[0], output.shape[2], -1)


def generate(checkpoint, negative_prompt, request):
    import lightx2v.attentions as attention
    from lightx2v.models.runners.wan.wan_causal_runner import WanCausalRunner
    from lightx2v.utils.set_config import set_config
    from lightx2v.utils.utils import seed_all

    target = Path(request["output"])
    target.parent.mkdir(parents=True, exist_ok=True)
    args = argparse.Namespace(
        model_cls="wan2.1_causal",
        task="t2v",
        model_path=checkpoint,
        image_path=None,
        prompt=request["prompt"],
        negative_prompt=negative_prompt,
        save_video_path=str(target),
        config_json=str(Path(__file__).with_name("sampling.json")),
    )
    options = set_config(args)
    options.seed = request["seed"]
    attention.torch_sdpa = wan_sdpa
    seed_all(options.seed)
    WanCausalRunner(options).run_pipeline()


def main(generate_fn=generate):
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = snapshot_download(**config["checkpoint"])
    context = get_context("spawn")
    for request in requests:
        worker = context.Process(
            target=generate_fn, args=(checkpoint, config["negative_prompt"], request)
        )
        worker.start()
        worker.join()
        if worker.exitcode:
            raise SystemExit(worker.exitcode)


if __name__ == "__main__":
    main()
