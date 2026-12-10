# TRELLIS Image Large

Reconstruct a mesh from an RGBA image with a foreground alpha mask on one A100. The launcher fetches the original TRELLIS checkpoint and Meta's DINOv2 encoder weights. [Public TRELLIS checkpoint](https://huggingface.co/JeffreyXiang/TRELLIS-image-large/tree/25e0d31ffbebe4b5a97464dd851910efc3002d96)

Example input · [mug.png](mug.png)

```sh
bash scripts/run_a100.sh a100-cu124-trellis-image python -m tianyi.models.trellis_image_large.infer --image /workspace/tianyi/models/trellis_image_large/mug.png --output /outputs/mesh.ply
python3 evaluation/hy3d_test_object/evaluate.py --model trellis_image_large
```

The two archived A100 runs use the same checkpoint bytes, view 000 of the selected HY3D-Bench object, seed 42 and 8 steps for each sampling stage. The Microsoft index entry (M001266) scored **0.02382912413690777** Chamfer-L1. The JeffreyXiang mirror entry (M000942) scored **0.02435497088317585** in a separate run. [Dataset and scoring protocol](../../../evaluation/hy3d_test_object/README.md)
