# Wan2.2 Animate 14B on MetaX C500

Wan2.2 Animate transfers the pose and facial motion from a driving video
to a reference image. The C500 launcher runs the BF16 model on one card
and encodes the prompt on the CPU.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) from
the repository root. Set `MUXI_RENDER_DEVICE` to the assigned render node.
The launcher
downloads the [Wan2.2 Animate weights](https://huggingface.co/Wan-AI/Wan2.2-Animate-14B/tree/cb93a225fbaf1ca100f54e79da8f994995b689b3)
and extracts pose and face tracks with ONNX Runtime.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
```

Example inputs · [full-person.jpg](../../../models/wan22_animate/full-person.jpg) · [full-person-motion.mp4](../../../models/wan22_animate/full-person-motion.mp4)

```bash
tianyi/platforms/MUXI_C500/wan22_animate/run.sh \
  --image /workspace/tianyi/models/wan22_animate/full-person.jpg \
  --driver /workspace/tianyi/models/wan22_animate/full-person-motion.mp4 \
  --output /outputs/animated.mp4
```

## Evaluation

The [X-Dance pose diagnostic](../../../../evaluation/xdance_pose/README.md)
uses one 77-frame clip at 352 × 640. Both platforms use seed 50 and
20 UniPC steps with shift 5 and guidance 1.

```bash
python3 -m evaluation.xdance_pose.evaluate_MUXIC500
```
