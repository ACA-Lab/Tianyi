# PVC

The archived A100 run loaded the released UNet, CLIP encoder and VAE in FP16. It generated 512 × 512 images with the checkpoint's DDIM scheduler, 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/p1atdev/pvc/tree/4b8b034003f1bce987c1865e3010bf6eefcf7d1a) · [Generation settings](config.json)

```bash
bash tianyi/models/pvc/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/pvc/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.39375**, with 51 of 80 single-object prompts and 3 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model pvc
```
