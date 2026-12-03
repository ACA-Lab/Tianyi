# Silicon29

The A100 evaluation used the publisher’s Silicon29 checkpoint at 512 × 512, with 50 PNDM steps, CFG 7.5 and CPU-seeded noise. The text encoder, U-Net and VAE all run in FP16. The checkpoint and SD 1.5 configuration are downloaded on first use. [Checkpoint](https://huggingface.co/Xynon/SD-Silicon/tree/248976c6a1b70526b9faebaa197ee04104bc56ef/Silicon29)

```bash
GPU_ID=0 tianyi/models/silicon29/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/silicon29.png
```

```bash
python3 evaluation/geneval/evaluate.py --model silicon29
```

The archived run passed 75 of 80 single-object prompts and 7 of 20 two-object prompts, for a category mean of **0.64375**. [GenEval protocol](../../../evaluation/geneval/README.md)
