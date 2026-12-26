# Zero123++ v1.1 on MLU590

Zero123++ turns one input image into six 320 × 320 views in a 640 × 960 grid.
This launcher uses FP16, 28 Euler ancestral steps with trailing timesteps, and
guidance 4. [Checkpoint](https://huggingface.co/sudo-ai/zero123plus-v1.1/tree/36df7de980afd15f80b2e1a4e9a920d7020e2654)

## Inference

Example input · [mug.png](../../../models/zero123plus_v11/mug.png)

```sh
bash tianyi/platforms/MLU_590/zero123plus_v11/run.sh \
  --image /workspace/tianyi/models/zero123plus_v11/mug.png --seed 42 \
  --output /outputs/views.png
```

## Evaluation

```sh
python3 evaluation/gso_zero123plus/evaluate_MLU590.py --model zero123plus_v11
```

The evaluator uses 100 public GSO renders. It extracts Inception features for
each grid position and reports mean KID and FID across the six views.
[GSO100 protocol](../../../../evaluation/gso_zero123plus/README.md)
