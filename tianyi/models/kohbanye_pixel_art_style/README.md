# Kohbanye Pixel Art Style

The archived A100 run loaded the released Diffusers UNet, CLIP text encoder, VAE and PNDM scheduler. It generated 512 × 512 images in FP16 with 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/kohbanye/pixel-art-style/tree/6231a110c002a2dbcb845fcc0b69f075aa2cd381) · [Generation settings](config.json)

```bash
bash tianyi/models/kohbanye_pixel_art_style/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/kohbanye_pixel_art_style/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.65**, with 80 of 80 single-object prompts and 6 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model kohbanye_pixel_art_style
```
