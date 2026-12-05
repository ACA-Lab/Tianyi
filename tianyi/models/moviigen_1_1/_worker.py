"""Sample MoviiGen clips with two FSDP and Ulysses ranks."""

import json
import os
import sys
from pathlib import Path


class CachedContexts:
    def __init__(self, contexts):
        self.contexts = contexts

    def __call__(self, texts, device):
        return [self.contexts[text].to(device, copy=True) for text in texts]


def encode_prompts(prompts, config, checkpoint, device):
    import torch
    from wan.modules.t5 import T5EncoderModel

    encoder = T5EncoderModel(
        text_len=config.text_len,
        dtype=config.t5_dtype,
        device=device,
        checkpoint_path=str(checkpoint / config.t5_checkpoint),
        tokenizer_path=str(checkpoint / config.t5_tokenizer),
    )
    with torch.inference_mode():
        return {
            prompt: encoder([prompt], device)[0].cpu().contiguous()
            for prompt in prompts
        }


def main():
    batch, checkpoint = map(Path, sys.argv[1:])
    requests = json.loads(batch.read_text())
    config = json.loads(Path(__file__).with_name("config.json").read_text())

    import torch
    import torch.distributed as dist

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    from wan import WanT2V
    from wan.configs import WAN_CONFIGS
    from wan.utils.utils import cache_video
    from xfuser.core.distributed import (
        init_distributed_environment,
        initialize_model_parallel,
    )

    model_config = WAN_CONFIGS["t2v-14B"]
    dist.init_process_group(backend="nccl")
    try:
        init_distributed_environment(rank=rank, world_size=dist.get_world_size())
        initialize_model_parallel(
            sequence_parallel_degree=2, ulysses_degree=2, ring_degree=1
        )
        contexts = [None]
        if rank == 0:
            prompts = dict.fromkeys(
                [model_config.sample_neg_prompt, *(row["prompt"] for row in requests)]
            )
            contexts[0] = encode_prompts(prompts, model_config, checkpoint, device)
            torch.cuda.empty_cache()
        dist.broadcast_object_list(contexts, src=0, device=device)
        model = WanT2V(
            config=model_config,
            checkpoint_dir=checkpoint,
            rank=rank,
            device_id=local_rank,
            dit_fsdp=True,
            use_usp=True,
            t5_cpu=True,
        )
        model.text_encoder = CachedContexts(contexts[0])

        for row in requests:
            video = model.generate(
                row["prompt"], seed=row["seed"], **config["sampling"]
            )
            if rank == 0:
                output = Path(row["output"])
                output.parent.mkdir(parents=True, exist_ok=True)
                saved = cache_video(
                    video[None],
                    save_file=str(output),
                    fps=model_config.sample_fps,
                    nrow=1,
                    normalize=True,
                    value_range=(-1, 1),
                )
                if saved is None:
                    raise RuntimeError(f"Could not encode {output}")
            dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
