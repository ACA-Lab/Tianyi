# Lumatales-FL on MLU590

[Shakker Labs' Lumatales-FL](https://huggingface.co/Shakker-Labs/Lumatales-FL/tree/8a07771494f995f4a39dd8afde023012195217a5)
adds bold colors and a storybook illustration style to FLUX.1-dev.
The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face.

## Inference

Describe the scene without the trigger. The [shared settings](../../../models/shakker_lumatales_author/config.json)
prepend `gushirensheng\(style\)` to each prompt. The CPU fuses the LoRA at strength 0.9
and draws the initial noise. The MLU590 generates an 800 × 1920 image in
BF16 with 24 steps and guidance 3.5.

```sh
bash tianyi/platforms/MLU_590/shakker_lumatales_author/run.sh \
    --prompt 'a faded red truck beside a cactus on an empty desert road' --seed 42 --output /outputs/example.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md#mlu590) uses the same trigger for the first 100 prompts with seeds 42–141.
The score averages single-object and two-object accuracy.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model shakker_lumatales_author
```
