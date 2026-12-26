# Pi3X on MLU590

Pi3X estimates camera poses and dense point maps from multiple views.
This launcher uses RGB inputs with the position, depth, and intrinsics
priors disabled. It downloads the pinned Hugging Face checkpoint and saves
poses, point maps, and confidence scores to an NPZ.
[Author implementation](https://github.com/yyfz/Pi3/tree/9fa3ddb3f8d53041f8b2738df404f62223bbaa7b) · [Checkpoint](https://huggingface.co/yyfz233/Pi3X/tree/bb1deea4d7423de5b30691739cb451a3f57dc1d5)

## Inference

Example inputs · [kitchen-00.jpg](../../../models/pi3x/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/pi3x/kitchen-08.jpg)

```bash
bash tianyi/platforms/MLU_590/pi3x/run.sh \
  --images /workspace/tianyi/models/pi3x/kitchen-00.jpg \
           /workspace/tianyi/models/pi3x/kitchen-08.jpg \
  --output /outputs/pi3x.npz
```

## Evaluation

```sh
python3 evaluation/co3d10_pose/evaluate_MLU590.py --model pi3x
```

The evaluator downloads the CO3D-10 subset and reports mean relative
camera-pose AUC@30° across its ten scenes. Inference uses BF16 autocast
with FP32 prediction heads and seed 42.
[CO3D-10 protocol](../../../../evaluation/co3d10_pose/README.md)
