# SoftServe Anime on A100

[SoftServe Anime](https://huggingface.co/alvdansen/softserve_anime/tree/ead1ecbc8f406d3fa1918f61661c7bfec30ce7b3)
is a FLUX.1-dev LoRA for anime-style illustration. This [preset](config.json)
appends `sftsrv style illustration` to each prompt, as recommended by the author.

## Inference

Build the [A100 image](../../../dockerfiles/README.md) and run from the repository root.
The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face. Both platforms use BF16,
20 FlowMatch Euler steps and guidance 3.5 at 512 × 512. The T5 input length is 256.

```sh
bash tianyi/models/softserve_anime_trigger/run.sh \
    --prompt 'a short stack of pancakes on a green plate' --seed 42 --output /outputs/softserve_anime.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts and CPU seeds 42–141.
The model receives the same trigger for every prompt. Scoring uses the original object labels.

```sh
python3 evaluation/geneval/evaluate.py --model softserve_anime_trigger
```
