# ManiFold

Reconstruct a mesh from a foreground RGBA image on one A100. The launcher fetches the pinned ManiFold checkpoint and Meta's DINOv2 encoder weights. Use `HF_TOKEN` from a Hugging Face account with access to the gated checkpoint. [Model card](https://huggingface.co/SVECTOR-CORPORATION/ManiFold)

Example input · [mug.png](mug.png)

```sh
bash scripts/run_a100.sh a100-cu124-trellis-image python -m tianyi.models.manifold.infer --image /workspace/tianyi/models/manifold/mug.png --output /outputs/mesh.ply
python3 evaluation/hy3d_test_object/evaluate.py --model manifold
```

The archived A100 Chamfer-L1 was **0.024162308829167395** for view 000 of the selected HY3D-Bench object. The run used seed 42 and 8 steps in each sampling stage. [Dataset and scoring protocol](../../../evaluation/hy3d_test_object/README.md)
