# PVC v3

The archived A100 run loaded the released UNet, CLIP encoder and VAE in FP16. It generated 512 × 512 images with the checkpoint's PNDM scheduler, 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/p1atdev/pvc-v3/tree/1222cea362bfa36297519969d9b0fcf88ef1c9f6) · [Generation settings](config.json)

```bash
bash tianyi/models/pvc_v3/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/pvc_v3/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.76875**, with 79 of 80 single-object prompts and 11 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model pvc_v3
```
