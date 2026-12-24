# Trainer Sprites on MetaX C500

[Trainer Sprites](https://huggingface.co/sWizad/pokemon-trainer-sprites-pixelart-flux/tree/e48ccabd7d42a7903ddaf867d6359f12420fa33f) is a LoRA for FLUX.1-dev that draws pixel art character sprites.

## Inference

Follow the [C500 setup](../README.md#setup). The first run downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the adapter from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/flux_pokemon_trainer_sprites/run.sh \
  --prompt 'a traveler by a stone bridge' --seed 42 --output /outputs/traveler.png
```

The BF16 pipeline uses 28 FlowMatch Euler steps at 1024 × 1024, guidance 3.5,
a 512-token limit and a CPU generator.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the first 100 prompts
with seeds 42–141 and scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_pokemon_trainer_sprites
```
