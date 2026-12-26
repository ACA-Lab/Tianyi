# AnySplat on MLU590

AnySplat estimates camera intrinsics and world-to-camera poses from ordered
views of a scene. This launcher downloads the released checkpoint from
[Hugging Face](https://huggingface.co/lhjiang/anysplat/tree/d2e8c343672646041ad4ea518184968f94362f01).
It runs view aggregation in BF16 and the camera head in FP32.

Example inputs · [kitchen-00.jpg](../../../models/anysplat/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/anysplat/kitchen-08.jpg)

```sh
tianyi/platforms/MLU_590/anysplat/run.sh \
  --images /workspace/tianyi/models/anysplat/kitchen-00.jpg \
           /workspace/tianyi/models/anysplat/kitchen-08.jpg \
  --output /outputs/poses.npz
```

The evaluator downloads the fixed CO3D scenes and selects views 0, 2, 4 and 6
from each of the first ten scenes. It reports pose AUC@30° over six pairs per
scene.

```sh
python3 evaluation/co3d_anysplat/evaluate_MLU590.py --model anysplat
```
