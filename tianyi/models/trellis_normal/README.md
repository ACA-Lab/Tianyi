# TRELLIS Normal v0.1

Reconstruct a mesh from an RGBA camera-space normal map with a foreground mask on one A100. The launcher fetches the Stable-X checkpoint and DINOv2 encoder weights. [Model card](https://huggingface.co/Stable-X/trellis-normal-v0-1)

Example input · [mug-normals.png](mug-normals.png)

```sh
bash scripts/run_a100.sh a100-cu124-trellis-image python -m tianyi.models.trellis_normal.infer --image /workspace/tianyi/models/trellis_normal/mug-normals.png --output /outputs/mesh.ply
python3 evaluation/hy3d_test_object/evaluate.py --model trellis_normal
```

The archived Chamfer-L1 was **0.02581199004596244** for the view-zero camera normal map of the selected HY3D-Bench test object. The evaluation uses seed 42 and 12 steps per sampling stage. [Dataset and scoring protocol](../../../evaluation/hy3d_test_object/README.md)
