# Trainer Sprite Pixel Art on MLU590

This SDXL LoRA draws a full-body trainer as a pixel-art sprite. Describe the
clothing, pose and accessories without a trigger word.

## Inference

From the repository root, run the [MLU590 image](../../../../dockerfiles/README.md).
The launcher downloads the [SDXL base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0)
and the [LoRA](https://huggingface.co/sWizad/pokemon-trainer-sprite-pixelart/tree/3983303618ef72350cae6371239c43a21f14fc18).
The pipeline uses LoRA scale 1.0, 50 Euler steps and guidance 7.5 at 768 × 768.
The seed sets the initial noise on CPU. On MLU590, FP16 attention splits the
scale evenly between queries and keys.

```bash
bash tianyi/platforms/MLU_590/pokemon_trainer_sprite_pixelart/run.sh \
    --prompt 'a mountain guide with a green jacket and a backpack' --seed 42 --output /outputs/pokemon_trainer_sprite_pixelart/guide.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses all 553 prompts
and seeds 42–594. The MLU generates and scores one image per prompt.
The final score averages the six category accuracies.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model pokemon_trainer_sprite_pixelart --full
```
