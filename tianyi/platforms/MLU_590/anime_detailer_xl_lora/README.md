# Anime Detailer XL LoRA on MLU590

Anime Detailer XL adds fine detail to anime illustrations using Animagine XL 2.0 in FP16. The launcher downloads the pinned base and [author adapter](https://huggingface.co/Linaqruf/anime-detailer-xl-lora/tree/0338a735b6076c636726b8c5701ed79832adfbde). The archived settings use 1024 × 1024 images, Euler ancestral sampling with 50 steps, guidance 12, and LoRA weight 1.0.

```sh
bash tianyi/platforms/MLU_590/anime_detailer_xl_lora/run.sh --prompt 'An anime illustration of a florist in a sunny greenhouse' --seed 42 --output /outputs/anime_detailer.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model anime_detailer_xl_lora
```

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images and scores them on CPU.
