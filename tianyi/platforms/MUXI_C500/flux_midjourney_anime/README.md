# FLUX MidJourney Anime on MetaX C500

The [FLUX MidJourney Anime LoRA](https://huggingface.co/brushpenbob/flux-midjourney-anime)
generates anime illustrations with FLUX.1-dev. It uses FP16 with model CPU offload at 512 × 512
with 20 FlowMatch Euler steps, guidance 3.5 and a 256-token limit.

## Inference

Follow the [C500 setup](../README.md#setup). The runner downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face. The runner adds the `egmid,` prefix automatically.

```sh
bash tianyi/platforms/MUXI_C500/flux_midjourney_anime/run.sh \
  --prompt 'a coastal railway station at sunset' --seed 42 --output /outputs/sample.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the first 100 prompts
with CPU seeds 42–141. The score averages single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_midjourney_anime
```
