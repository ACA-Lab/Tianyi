# SD PixelArt SpriteSheet Generator on MLU590

This Stable Diffusion fine-tune generates pixel-art sprite sheets from text prompts. The runner loads the published Diffusers components in FP16. It generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/Onodofthenorth/SD_PixelArt_SpriteSheet_Generator/tree/8229c9b6e928103f0e657cfe6b14d902cb2101d6)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/pixelart_spritesheet_generator/sample.png`.

```sh
bash tianyi/platforms/MLU_590/pixelart_spritesheet_generator/run.sh \
  --prompt 'a pixel-art sprite sheet of a knight with a blue shield' --seed 42 --output /outputs/pixelart_spritesheet_generator/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.34375**, with 47/80 and 2/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model pixelart_spritesheet_generator
```

Images, detector results and `geneval_metrics.json` go to `outputs/pixelart_spritesheet_generator/geneval100-mlu590/`.
