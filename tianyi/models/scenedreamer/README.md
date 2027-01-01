# SceneDreamer

[SceneDreamer](https://github.com/FrozenBurning/SceneDreamer) generates landscapes unconditionally. This entry point uses the authors' released weights, camera mode 4, and a 960 × 540 render with 40 ray samples.

Prepare the [shared terrain inputs](../../../evaluation/scenedreamer_kid/README.md) before evaluation.

```bash
tianyi/models/scenedreamer/run.sh --seed 42 --output-dir /outputs/scenedreamer/seed42
python -m evaluation.scenedreamer_kid.evaluate --terrain-dir outputs/scenedreamer/terrain
```

The evaluation compares the first rendered frame from each of five seeds against five photographs taken in 2025. It computes unbiased polynomial KID from torchvision Inception-v3 features. The reference photos, credits, licenses and source URLs are listed in the [evaluation manifest](../../../evaluation/scenedreamer_kid/references.json).
