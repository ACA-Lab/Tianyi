# Kohbanye Pixel Art Style on MLU590

[Kohbanye Pixel Art Style](https://huggingface.co/kohbanye/pixel-art-style/tree/6231a110c002a2dbcb845fcc0b69f075aa2cd381) is a Stable Diffusion fine-tune for pixel art. The launcher downloads the pinned Diffusers weights and shares the A100 settings for FP16, 512 × 512 output, 50 PNDM steps, guidance 7.5 and CPU noise generation.

## Inference

```sh
bash tianyi/platforms/MLU_590/kohbanye_pixel_art_style/run.sh --prompt 'pixel art of a bench beside a fountain' --seed 42 --output /outputs/kohbanye_pixel_art_style/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses all 553 prompts with seeds 42–594. The score is the mean accuracy across the six categories.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model kohbanye_pixel_art_style --full
```
