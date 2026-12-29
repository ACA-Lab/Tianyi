# ManiFold on Ascend 910B

Use an RGBA image with a foreground mask. Sign in to Hugging Face with access to [ManiFold](https://huggingface.co/SVECTOR-CORPORATION/ManiFold). The first run also downloads [DINOv2](https://github.com/facebookresearch/dinov2).

```sh
bash tianyi/platforms/Ascend_910B/manifold/run.sh \
  --image /workspace/tianyi/models/manifold/mug.png --output /outputs/mesh.ply
python3 -m evaluation.hy3d_test_object.evaluate_ascend910b --model manifold
```

On [HY3D-Bench](../../../../evaluation/hy3d_test_object/), view 000 gave a Chamfer-L1 of **0.024958** on 910B and **0.024162** on A100 with seed 42 and eight steps per stage.
