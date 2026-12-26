# Wan2.2 Animate 14B on MLU590

[Wan2.2 Animate](https://github.com/Wan-Video/Wan2.2/tree/1ea34ff48f87168174e12956e200b1d908b1c5ff) transfers body motion and facial expressions from a driving video to a portrait. The BF16 model runs on four MLU590 cards. Pose detection uses ONNX Runtime on the CPU.

## Inference

Use the [shared image](../../../../dockerfiles/Dockerfile_MLU590) and the [A100 sine and cosine tables](../../../../scripts/build_mlu590_sincos.py) in the shared Hugging Face cache. The first run downloads the [model and pose detectors](https://huggingface.co/Wan-AI/Wan2.2-Animate-14B/tree/cb93a225fbaf1ca100f54e79da8f994995b689b3).

Example inputs · [full-person.jpg](../../../models/wan22_animate/full-person.jpg) · [full-person-motion.mp4](../../../models/wan22_animate/full-person-motion.mp4)

```sh
MLU_CARDS=0,1,2,3 bash tianyi/platforms/MLU_590/wan22_animate/run.sh \
  --image /workspace/tianyi/models/wan22_animate/full-person.jpg \
  --driver /workspace/tianyi/models/wan22_animate/full-person-motion.mp4 \
  --output /outputs/animated.mp4
```

## Evaluation

The A100 and MLU runs use the same pose, face and reference frames. Prepare the four files once on an A100 from the repository root.

```sh
GPU_ID=0 bash scripts/run_a100.sh a100-cu124-wan22-animate python -m evaluation.xdance_pose.prepare_MLU590
```

Copy `outputs/xdance-input/` to the same location on the MLU host. The evaluator checks the decoded frames before generation.

```sh
python3 evaluation/xdance_pose/evaluate_MLU590.py --model wan22_animate
```

The single [X-Dance](https://huggingface.co/datasets/MCG-NJU/X-Dance/tree/da23eb05841d22367d69505bc8deb42a9e9f181f) example uses 62 input frames, seed 50 and 20 UniPC steps. It generates 77 frames at 352 × 640. The scorer compares four frame pairs and writes PCK and mean normalized pose error to `outputs/xdance-input/metrics.json`.
