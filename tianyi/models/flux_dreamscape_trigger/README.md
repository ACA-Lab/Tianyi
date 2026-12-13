# FLUX Dreamscape on A100

[FLUX Dreamscape](https://huggingface.co/bingbangboom/flux_dreamscape/tree/fbd65f4341f61ddb91b1f2192ab704e122b4a5a6)
creates dreamlike illustrations from short descriptions. This [preset](config.json)
adds `in the style of BSstyle004` to the start of each prompt.

## Inference

Build the [A100 image](../../../dockerfiles/README.md) and run from the repository root.
The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face. Both platforms use BF16,
20 FlowMatch Euler steps and guidance 3.5 at 512 × 512.

```sh
bash tianyi/models/flux_dreamscape_trigger/run.sh \
    --prompt 'a sailboat on a lake at dawn' --seed 42 --output /outputs/flux_dreamscape.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts and CPU seeds 42–141.
The model receives the same trigger for every prompt. Scoring uses the original object labels.

```sh
python3 evaluation/geneval/evaluate.py --model flux_dreamscape_trigger
```
