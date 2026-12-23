# A Certain Thing

[A Certain Thing](https://huggingface.co/JosephusCheung/ACertainThing/tree/f29dbc8b2737fa20287a7ded5c47973619b5c012)
is an anime illustration model fine-tuned from A Certain Model. The author's
example uses Euler A, 28 steps and guidance 11.

## Inference

Run from the repository root. The launcher downloads the Diffusers weights
from Hugging Face and loads them in FP16. The [configuration](config.json)
uses 512 × 512 output and an empty negative prompt. The published text
encoder configuration already stops at layer 11 of 12, matching the author's
CLIP skip 2. Both the prompt and the empty negative prompt use that layer.

```sh
bash tianyi/models/a_certain_thing/run.sh \
    --prompt 'an autumn garden, falling leaves, blue sky' \
    --seed 42 --output /outputs/garden.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate.py --model a_certain_thing
```

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged. A CPU generator supplies noise with seeds 42–141. The score averages
the accuracies on 80 single-object and 20 two-object prompts.
