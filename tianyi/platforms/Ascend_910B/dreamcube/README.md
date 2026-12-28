# DreamCube on Ascend 910B

The first run downloads [DreamCube](https://huggingface.co/KevinHuang/DreamCube/tree/c322e6db838567ac2fc6586d25c7fd381e7f1885). Supply a front view, its radial depth in meters and six prompts in front, right, back, left, up, down order.

```bash
room=/workspace/tianyi/models/dreamcube
bash tianyi/platforms/Ascend_910B/dreamcube/run.sh \
  --front "$room/room-rgb.jpg" --depth "$room/room-radial.exr" \
  --prompts "$room/room-prompts.txt" --output /outputs/cubemap.npz
```

The output contains six 512 × 512 faces in `rgb` and `z_depth`. Seed 42 fixes the DDIM noise. The VAE samples can vary between runs.

Evaluate radial depth on the five unseen faces of three [Holo360D](https://huggingface.co/datasets/ouou123/Holo360D) panoramas.

```bash
python3 -m evaluation.holo360d_depth.evaluate_ascend910b
```
