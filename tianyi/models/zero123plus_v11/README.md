# Zero123++ v1.1

Generate a 640 × 960 image grid with six 320 × 320 views, ordered left to right and top to bottom. The launcher downloads the pinned checkpoint and its pipeline from Hugging Face and runs FP16 inference on one A100 using 28 Euler ancestral steps. [Checkpoint](https://huggingface.co/sudo-ai/zero123plus-v1.1/tree/36df7de980afd15f80b2e1a4e9a920d7020e2654)

Example input · [mug.png](mug.png)

```bash
bash tianyi/models/zero123plus_v11/run.sh \
  --image /workspace/tianyi/models/zero123plus_v11/mug.png --seed 42 --output /outputs/views.png
python3 -m evaluation.gso_zero123plus.evaluate
```

The archived GSO100 run scored **KID 0.0101229** and **FID 176.5939**, averaged across six generated-view distributions. [Evaluation protocol](../../../evaluation/gso_zero123plus/README.md)
