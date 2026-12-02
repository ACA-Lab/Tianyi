# Taiyi Stable Diffusion XL 3.5B

The archived A100 benchmark used the released two CLIP text encoders and tokenizers and the Euler scheduler. It used the 100 original English GenEval prompts and generated 512 × 512 images in FP16 with 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/IDEA-CCNL/Taiyi-Stable-Diffusion-XL-3.5B/tree/8ccffafc8b146b2edd3a9c18c3943b646234f1ab) · [Generation settings](config.json)

```bash
bash tianyi/models/taiyi_sd_xl_3_5b/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/taiyi_sd_xl_3_5b/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.33125**, with 49 of 80 single-object prompts and 1 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model taiyi_sd_xl_3_5b
```
