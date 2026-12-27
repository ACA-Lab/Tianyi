# PartCrafter on Ascend 910B

[PartCrafter](https://huggingface.co/wgsxm/PartCrafter) reconstructs three parts from one image. The example writes the combined mesh to `outputs/mug.obj` and each part to `outputs/mug_parts/`.

```bash
bash tianyi/platforms/Ascend_910B/partcrafter/run.sh --image /workspace/tianyi/models/partcrafter/mug.png --output /outputs/mug.obj
```

Compare the combined mesh with one [HY3D-Bench](https://huggingface.co/datasets/tencent/HY3D-Bench) object using Chamfer distance after ICP alignment.

```bash
python3 -m evaluation.hy3d_test_object.evaluate_ascend910b --model partcrafter
```
