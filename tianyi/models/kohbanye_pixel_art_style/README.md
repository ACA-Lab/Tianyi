# Kohbanye Pixel Art Style

Kohbanye Pixel Art Style generates pixel art from text. The first run downloads the Diffusers checkpoint from Hugging Face.

## Inference

The PNDM sampler generates 512 × 512 images in FP16 with 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/kohbanye/pixel-art-style/tree/6231a110c002a2dbcb845fcc0b69f075aa2cd381) · [Generation settings](config.json)

```bash
bash tianyi/models/kohbanye_pixel_art_style/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/kohbanye_pixel_art_style/bench.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses all 553 prompts with seeds 42–594. The score is the mean accuracy across the six categories.

```sh
python3 evaluation/geneval/evaluate.py --model kohbanye_pixel_art_style --full
```
