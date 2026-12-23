# Lumatales-FL on MetaX C500

[Shakker Labs’ Lumatales-FL](https://huggingface.co/Shakker-Labs/Lumatales-FL)
gives FLUX.1-dev images the vivid colors of storybook illustrations.
The runner fuses the LoRA at strength 0.9 and generates 800 × 1920 images
in BF16 with 24 steps and guidance 3.5.

## Inference

Follow the [C500 setup](../README.md#setup). The first run downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face. The runner adds the
trigger phrase automatically.

```sh
bash tianyi/platforms/MUXI_C500/shakker_lumatales/run.sh \
  --prompt 'a red truck on a desert road' --seed 42 --output /outputs/truck.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and CPU seeds 42–141. The score averages single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_lumatales
```
