# Pi3 on MLU590

Pi3 estimates camera poses and dense point maps from RGB images without a
fixed reference view. The launcher downloads the pinned Hugging Face
checkpoint and saves poses, global and per-view point maps, and confidence
scores to an NPZ. It uses BF16 autocast for the backbone and FP32 prediction
heads.
[Author implementation](https://github.com/yyfz/Pi3/tree/9fa3ddb3f8d53041f8b2738df404f62223bbaa7b) · [Checkpoint](https://huggingface.co/yyfz233/Pi3/tree/ae722e7039287d0c8fde9f11f197f804f44b510c)

## Inference

For this example, put three views of the same scene in `outputs/scene/` as `0.jpg`, `1.jpg` and `2.jpg`.

```bash
bash tianyi/platforms/MLU_590/pi3/run.sh \
  --images /outputs/scene/0.jpg /outputs/scene/1.jpg /outputs/scene/2.jpg \
  --output /outputs/pi3.npz
```

## Evaluation

```sh
python3 evaluation/co3d10_pose/evaluate_MLU590.py --model pi3
```

The evaluator downloads the frozen CO3D-10 subset and reports relative
camera-pose AUC@30° across 280 view pairs.
[CO3D-10 protocol](../../../../evaluation/co3d10_pose/README.md)
