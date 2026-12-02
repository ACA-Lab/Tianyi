# MyneFactory Base

The archived A100 run loaded the released UNet, CLIP encoder and VAE in FP16. It generated 512 × 512 images with the checkpoint's PNDM scheduler, 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/MyneFactory/MF-Base/tree/7c28bf720344651fe19a51ead7aba87b1b31bfbb) · [Generation settings](config.json)

```bash
bash tianyi/models/mf_base/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/mf_base/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.675**, with 72 of 80 single-object prompts and 9 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model mf_base
```
