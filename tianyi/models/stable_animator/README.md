# StableAnimator

Animate a reference image with numbered RGB pose maps on one A100. The launcher
downloads the StableAnimator, SVD-XT and face model weights from the pinned
Hugging Face snapshot. Use `--poses` with a directory of `frame_<number>.png`
files, or `--author-poses` to download the authors' case-1 motion.

Example input · [avatar.png](avatar.png)

```bash
bash tianyi/models/stable_animator/run.sh \
    --image /workspace/tianyi/models/stable_animator/avatar.png --author-poses --output outputs/animation.mp4
python3 -m evaluation.vbench_i2v.evaluate --model stable_animator
```

The archived evaluation combined 15 VBench reference images with the same
16 author pose maps. StableAnimator receives the reference image and poses,
and VBench uses its original annotations. Inference used FP16, 25 steps and
512 × 512 pixels. The model's FPS conditioning was 7, and the MP4s were
encoded at 8 fps. The archived ten-dimension VBench I2V mean was
**0.7484543359255814**. This score measures the fixed-motion setup.

[Author code](https://github.com/Francis-Rings/StableAnimator/tree/020e7f23a768410e0183ce943397d96a609f4ec1) · [Weights and example poses](https://huggingface.co/FrancisRing/StableAnimator/tree/172658c01f49905d09f33c8872cc701e3f6d9ec5) · [Evaluation](../../../evaluation/vbench_i2v/README.md)
