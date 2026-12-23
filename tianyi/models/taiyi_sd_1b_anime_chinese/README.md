# Taiyi Stable Diffusion 1B Anime Chinese v0.1

Taiyi generates anime illustrations from Chinese prompts. It uses the released BERT text encoder and tokenizer and the PNDM scheduler. It generates 512 × 512 images in FP16 with 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/IDEA-CCNL/Taiyi-Stable-Diffusion-1B-Anime-Chinese-v0.1/tree/dc7a5a44ec7fc89eea323f5191eeda0d29fce90b) · [Generation settings](config.json)

## Inference

The first run downloads the checkpoint from Hugging Face.

```bash
bash tianyi/models/taiyi_sd_1b_anime_chinese/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/taiyi_sd_1b_anime_chinese/bench.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses all 553 English prompts with seeds 42–594. The score is the mean accuracy across six categories.

```sh
python3 evaluation/geneval/evaluate.py --model taiyi_sd_1b_anime_chinese --full
```
