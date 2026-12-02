# Taiyi Stable Diffusion 1B Chinese-EN v0.1

The archived A100 benchmark used the released CLIP text encoder and tokenizer and the PNDM scheduler. It used the 100 original English GenEval prompts and generated 512 × 512 images in FP16 with 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/IDEA-CCNL/Taiyi-Stable-Diffusion-1B-Chinese-EN-v0.1/tree/edfde337ac61b4647c18c6c15f9b6e704dfd54c0) · [Generation settings](config.json)

```bash
bash tianyi/models/taiyi_sd_1b_chinese_en/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/taiyi_sd_1b_chinese_en/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.36875**, with 59 of 80 single-object prompts and 0 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model taiyi_sd_1b_chinese_en
```
