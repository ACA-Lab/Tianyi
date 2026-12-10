# Sat3DGen

Predict a surface model and RGB image from a single satellite tile on one A100. The launcher uses the shared CUDA 12.4 image and fetches the pinned checkpoint from Hugging Face. [Official code](https://github.com/qianmingduowan/Sat3DGen) · [Weights](https://huggingface.co/qian43/Sat3DGen)

Example input · [synthetic-overhead.png](synthetic-overhead.png)

The image is a synthetic overhead block layout.

```bash
tianyi/models/sat3dgen/run.sh --image /workspace/tianyi/models/sat3dgen/synthetic-overhead.png --seed 42
```

Use a zoom-level-20 satellite image as in VIGOR. The launcher writes `prediction.npz` and `pred_satrgb.png`. [Seattle DSM evaluation](../../../evaluation/sat3dgen_dsm/)
