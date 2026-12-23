# Taiyi Stable Diffusion 1B Anime Chinese on MLU590

Taiyi generates anime illustrations from Chinese prompts using a BERT text encoder. The launcher downloads the [pinned Taiyi checkpoint](https://huggingface.co/IDEA-CCNL/Taiyi-Stable-Diffusion-1B-Anime-Chinese-v0.1/tree/dc7a5a44ec7fc89eea323f5191eeda0d29fce90b). Inference uses FP16, 512 × 512 images, 50 requested PNDM steps, guidance 7.5 and CPU-generated noise.

## Inference

```sh
bash tianyi/platforms/MLU_590/taiyi_sd_1b_anime_chinese/run.sh --prompt '动漫风格的插画，雨后的山间小镇' --seed 42 --output /outputs/taiyi_anime.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses all 553 English prompts with seeds 42–594. The score is the mean accuracy across six categories.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model taiyi_sd_1b_anime_chinese --full
```
