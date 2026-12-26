# Anime Detailer XL LoRA on MetaX C500

Anime Detailer XL LoRA adds detail to anime-style images generated with Animagine XL 2.0. The runner downloads the FP16 base and applies the LoRA at scale 1. It uses 1024 × 1024 images, 50 Euler Ancestral steps, CFG 12, and the same CUDA seed settings as A100. [Animagine XL 2.0 weights](https://huggingface.co/Linaqruf/animagine-xl-2.0/tree/6591f1e6747818b06e323f3f0ea3afea45edf2c8) · [Anime Detailer LoRA](https://huggingface.co/Linaqruf/anime-detailer-xl-lora/tree/0338a735b6076c636726b8c5701ed79832adfbde)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated C500 render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/anime_detailer_xl_lora/run.sh \
  --prompt "Anime illustration of a traveler beside a mountain railway" \
  --seed 42 --output /outputs/anime-detailer-xl.png
```

## Evaluation

The evaluator scores object presence and counts using the 100 GenEval prompts. C500 scored **0.82500** and A100 scored **0.80000**. [GenEval data and evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anime_detailer_xl_lora
```
