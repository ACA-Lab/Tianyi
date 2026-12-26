# One-2-3-45 on MLU590

[One-2-3-45](https://github.com/One-2-3-45/One-2-3-45) reconstructs a colored mesh from a single object photo. SAM isolates the object, Zero123-XL generates eight principal views and 32 nearby views, and SparseNeuS reconstructs the surface.

## Inference

The first run downloads the [model checkpoints](https://huggingface.co/One-2-3-45/code), CLIP ViT-L/14 and U²-Net.

Example input · [mug.png](../../../models/one2345/mug.png)

```sh
bash tianyi/platforms/MLU_590/one2345/run.sh \
  --image /workspace/tianyi/models/one2345/mug.png
```

The default seed is 42. Both DDIM stages use guidance 3, with 75 steps for the principal views and 50 for the nearby views. The runner estimates camera elevation from the generated views and writes `outputs/one2345/mesh.ply` at reconstruction resolution 128.

## Evaluation

```sh
python3 evaluation/one2345_gso/evaluate_MLU590.py --model one2345
```

The evaluation downloads three registered Google Scanned Objects and uses seeds 42, 43 and 44. It samples 20,000 points per mesh, normalizes the bounding boxes and runs 20 rigid ICP iterations. Mean Chamfer-L1 was 0.06178 on MLU590 and 0.06169 on A100. Per-object distances are in `outputs/one2345_gso/metrics.json`.
