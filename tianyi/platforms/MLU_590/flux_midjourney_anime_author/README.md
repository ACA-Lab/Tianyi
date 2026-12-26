# FLUX MidJourney Anime on MLU590

[FLUX MidJourney Anime](https://huggingface.co/brushpenbob/flux-midjourney-anime/tree/330ecc166d1383b6a6914c8f62ffcf57c50889e3)
adds anime-style illustration to FLUX.1-dev. This [preset](../../../models/flux_midjourney_anime_author/config.json)
adds `egmid` to the start of each prompt.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images) and run from the repository root.
The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face. Both platforms use FP16,
20 FlowMatch Euler steps and guidance 3.5 at 512 × 512.

```sh
bash tianyi/platforms/MLU_590/flux_midjourney_anime_author/run.sh \
    --prompt 'a train passing a mountain lake at dusk' --seed 42 --output /outputs/flux_midjourney_anime.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and CPU seeds 42–141.
The launcher adds the trigger to every prompt. Scoring uses the original object labels.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_midjourney_anime_author
```
