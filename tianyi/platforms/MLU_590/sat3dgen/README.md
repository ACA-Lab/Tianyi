# Sat3DGen on MLU590

Sat3DGen reconstructs a 3D scene from a satellite image. This entry runs its satellite-height branch in FP32 and writes the 256 × 256 depth array used for DSM evaluation. The shared image includes the [author implementation](https://github.com/qianmingduowan/Sat3DGen/tree/70763aff4d9fc5508e67685c906f84d3cebb34fe) and the runner downloads the [checkpoint](https://huggingface.co/qian43/Sat3DGen/tree/fa0ed75aff7f42dcd749764787c0184fcab0b12c) with its bundled DINOv3 weights.

Example input · [synthetic-overhead.png](../../../models/sat3dgen/synthetic-overhead.png)

```bash
bash tianyi/platforms/MLU_590/sat3dgen/run.sh \
  --image /workspace/tianyi/models/sat3dgen/synthetic-overhead.png --seed 42 \
  --output /outputs/surface.npz
```

The evaluation downloads the archived VIGOR Seattle tile and extracts its matching ground-truth DSM. The author metric aligns the two surfaces and reports MAE and RMSE in meters for that sample.

```bash
python3 evaluation/sat3dgen_dsm/evaluate_MLU590.py --model sat3dgen
```
