# Human3R on MLU590

[Human3R](https://github.com/fanegg/Human3R/tree/402f2b2c7f20514e99cb42e4126c46b4ff75593f)
estimates camera motion from a sequence of RGB frames. The ViT-L/896 model runs
in FP32 on one MLU590. Both platforms use the recurrent TTT3R update, a scene
input size of 512, a reset interval of 100 and seed 42.

## Inference

Build the [shared image](../../../../dockerfiles/README.md#mlu590-images). Pass them in time order from the repository root.

Example inputs · [person-frame-1.jpg](../../../models/human3r/person-frame-1.jpg) · [person-frame-2.jpg](../../../models/human3r/person-frame-2.jpg)

```bash
tianyi/platforms/MLU_590/human3r/run.sh \
  --frames /workspace/tianyi/models/human3r/person-frame-1.jpg \
           /workspace/tianyi/models/human3r/person-frame-2.jpg \
  --output /outputs/poses.npy
```

The first run downloads the [checkpoint](https://huggingface.co/faneggg/human3r/tree/1902f6b702547870994f15413ed4c61b19dca6b6)
and the [SMPL mean parameters](../../../models/human3r/config.json).
`outputs/poses.npy` contains one 4 × 4 camera-to-world matrix per frame.

## Evaluation

```bash
python3 evaluation/tum_walking/evaluate_MLU590.py --model human3r
```

The [TUM RGB-D evaluator](../../../../evaluation/tum_walking/README.md) downloads
Freiburg 3 walking_xyz, matches the first 16 RGB frames to the tracked poses
and aligns the full trajectory once. It writes the absolute trajectory error
in meters and relative pose errors to `outputs/human3r/tum_walking/metrics.json`.
