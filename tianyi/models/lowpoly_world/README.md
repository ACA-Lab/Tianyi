# Lowpoly World

The archived A100 run loaded the released UNet, CLIP encoder and VAE in FP16. It generated 512 × 512 images with the checkpoint's PNDM scheduler, 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/MirageML/lowpoly-world/tree/23274b1345db057c77752f50700d132282491591) · [Generation settings](config.json)

```bash
bash tianyi/models/lowpoly_world/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/lowpoly_world/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.60625**, with 77 of 80 single-object prompts and 5 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model lowpoly_world
```
