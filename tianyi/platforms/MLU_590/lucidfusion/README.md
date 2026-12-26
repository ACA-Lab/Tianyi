# LucidFusion on MLU590

[LucidFusion](https://github.com/EnVision-Research/LucidFusion) predicts 3D
coordinates for foreground pixels across multiple views. This entry runs the
coordinate-map stage in FP32 with Cambricon xFormers. The first run downloads
the [UNet, VAE and embeddings](https://huggingface.co/heye0507/LucidFusion/tree/24de1209b45916a250971cb95b6c23198bbfbe12)
from Hugging Face.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images).

Example input · [cube-views](../../../models/lucidfusion/cube-views/)

```sh
bash tianyi/platforms/MLU_590/lucidfusion/run.sh \
  --views /workspace/tianyi/models/lucidfusion/cube-views --seed 42 \
  --output /outputs/pointmaps/00.npz
```

## GSO-10 pose evaluation

The evaluator downloads [IBRNet's GSO renders](https://drive.google.com/uc?id=1tKHhH-L1viCvTuBO1xg--B_ioK7JUrrE)
and derives masks from depth. It estimates camera poses from the predicted
coordinates and known intrinsics, then reports AUC@20° over 60 view pairs
in `outputs/lucidfusion/gso_pose/metrics.json`.

```sh
python3 evaluation/lucidfusion_gso_pose/evaluate_MLU590.py --model lucidfusion
```
