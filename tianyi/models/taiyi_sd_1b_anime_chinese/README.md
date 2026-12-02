# Taiyi Stable Diffusion 1B Anime Chinese v0.1

The archived A100 benchmark used the released BERT text encoder and tokenizer and the PNDM scheduler. It used the 100 original English GenEval prompts and generated 512 × 512 images in FP16 with 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/IDEA-CCNL/Taiyi-Stable-Diffusion-1B-Anime-Chinese-v0.1/tree/dc7a5a44ec7fc89eea323f5191eeda0d29fce90b) · [Generation settings](config.json)

```bash
bash tianyi/models/taiyi_sd_1b_anime_chinese/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/taiyi_sd_1b_anime_chinese/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.14375**, with 23 of 80 single-object prompts and 0 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model taiyi_sd_1b_anime_chinese
```
