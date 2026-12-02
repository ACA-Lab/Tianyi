# VOXO

The archived A100 run used the released Diffusers checkpoint and DDIM scheduler. It generated 512 × 512 images in FP16 with 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/junjuice0/VOXO/tree/06d7ff684fb153a743891b8c5a3a8b8c77f4c15b) · [Generation settings](config.json)

```bash
bash tianyi/models/voxo/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/voxo/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.79375**, with 79 of 80 single-object prompts and 12 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model voxo
```
