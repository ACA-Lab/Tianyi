# ZenCtrl GSO-30 identity retrieval

This benchmark uses the [IBRNet renderings](https://github.com/googleinterns/IBRNet#e-google-scanned-objects) of Google Scanned Objects (Google LLC, 2020, CC BY 4.0). Each of 30 objects contributes one subject image and 15 separate gallery views. The archived run used one A100, 8 denoising steps and seeds 42–71.

The evaluator ranks object IDs by the maximum DINOv2-large cosine similarity over their gallery views. The archived top-1 score was **4/30 (0.1333333333)** and the mean reciprocal rank was **0.2752786533**. Training set overlap is unknown.

```bash
scripts/run_a100.sh a100-cu124-zenctrl python -m evaluation.zenctrl_gso30.evaluate \
    --work-dir outputs/zenctrl-gso30
```

Pass `--score-only` to evaluate existing `generated_000.png` through `generated_029.png` files. Query embeddings use CPU and gallery embeddings use the A100.
