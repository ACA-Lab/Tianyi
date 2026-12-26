# StableAnimator

[StableAnimator](https://github.com/Francis-Rings/StableAnimator) animates a reference image with a sequence of pose maps. It uses Stable Video Diffusion XT for motion and a face encoder to preserve the subject's identity.

## Inference

Use the [shared MLU590 image](../../../../dockerfiles/Dockerfile_MLU590) with Cambricon xFormers `0.0.30+mlu0.12.0.pt2.9`.

Example input · [avatar.png](../../../models/stable_animator/avatar.png)

```bash
bash tianyi/platforms/MLU_590/stable_animator/run.sh \
  --image /workspace/tianyi/models/stable_animator/avatar.png --author-poses \
  --output /outputs/animation.mp4
```

The first run downloads the [weights and example poses](https://huggingface.co/FrancisRing/StableAnimator/tree/172658c01f49905d09f33c8872cc701e3f6d9ec5) and the [face preprocessing weights](https://huggingface.co/leonelhs/facexlib/tree/d3ad6bbf8333a8f4286c9cdd71b12dc7cd66fd8a). Replace `--author-poses` with `--poses /outputs/poses` to use your own sequence of RGB maps named `frame_0.png`, `frame_1.png`, and so on.

## VBench I2V

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model stable_animator
```

[Evaluation](../../../../evaluation/vbench_i2v/README.md) pairs each of the 15 reference images with the same 16 poses from the authors' first example. Sampling uses FP16, 512 × 512 pixels, 25 Euler steps and guidance 3. The model receives 7 for FPS conditioning. Videos are saved at 8 fps.
