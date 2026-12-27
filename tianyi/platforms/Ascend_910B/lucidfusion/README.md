# LucidFusion on Ascend 910B

Supply four images in `images/` and matching foreground masks in `masks/`.
The runner downloads the [LucidFusion weights](https://huggingface.co/heye0507/LucidFusion).

```bash
bash tianyi/platforms/Ascend_910B/lucidfusion/run.sh \
  --views /workspace/tianyi/models/lucidfusion/cube-views --seed 42 --output /outputs/pointmaps/00.npz
```

Measure relative pose AUC@20 on 60 view pairs from [IBRNet’s GSO renders](https://drive.google.com/uc?id=1tKHhH-L1viCvTuBO1xg--B_ioK7JUrrE).

```bash
python3 -m evaluation.lucidfusion_gso_pose.evaluate_ascend910b
```
