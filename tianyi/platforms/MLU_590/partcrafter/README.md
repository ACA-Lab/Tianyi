# PartCrafter on MLU590

[PartCrafter](https://huggingface.co/wgsxm/PartCrafter/tree/69a0ffc1dad5e48e7e5ed91c0609f2b1276eb31f)
reconstructs three object parts from a front view. The [A100 and MLU runners](../../../models/partcrafter/infer.py)
use 1,024 tokens per part, 50 steps, guidance 7 and seed 2239.

## Inference

Use the [shared MLU590 image](../../../../dockerfiles/Dockerfile_MLU590) and
[noise tables](../chronoedit_14b/README.md#inference). The first run downloads the weights from Hugging Face.

Example input · [mug.png](../../../models/partcrafter/mug.png)

```sh
bash tianyi/platforms/MLU_590/partcrafter/run.sh \
  --image /workspace/tianyi/models/partcrafter/mug.png --output /outputs/object.obj
```

The combined mesh is saved as `outputs/object.obj` and the three parts in `outputs/object_parts/`.

## Evaluation

```sh
python3 evaluation/hy3d_test_object/evaluate_MLU590.py --model partcrafter
```

The [HY3D-Bench test](../../../../evaluation/hy3d_test_object/README.md) downloads one
object and its front view. It samples 20,000 points on each mesh and measures
symmetric Chamfer-L1 after rigid alignment. The score covers the combined geometry.
