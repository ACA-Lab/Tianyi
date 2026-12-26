# MASt3R on MLU590

MASt3R estimates the rotation and translation direction from the first camera to the second. It matches descriptors from two images and solves for relative pose with a local Essential Matrix RANSAC solver. The launcher downloads the metric checkpoint from Hugging Face.

## Inference

The launcher processes both image orders at size 512 and writes one pose record to `outputs/pose.jsonl`.

Example inputs · [kitchen-00.jpg](../../../models/mast3r/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/mast3r/kitchen-08.jpg)

```sh
bash tianyi/platforms/MLU_590/mast3r/run.sh \
  --images /workspace/tianyi/models/mast3r/kitchen-00.jpg \
           /workspace/tianyi/models/mast3r/kitchen-08.jpg \
  --output /outputs/pose.jsonl
```

## Evaluation

The evaluator downloads the CO3D test subset and scores four pairs in each of ten scenes. It records the per-scene errors and mean AUC@30° in `outputs/mast3r/co3d-mlu590/metrics.json`. The archived MLU590 run scored **0.840833** with 40 valid pairs.

```sh
python3 evaluation/mast3r_co3d/evaluate_MLU590.py --model mast3r
```
