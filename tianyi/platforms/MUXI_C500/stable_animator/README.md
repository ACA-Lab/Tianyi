# StableAnimator on MetaX C500

[StableAnimator](https://github.com/Francis-Rings/StableAnimator/tree/020e7f23a768410e0183ce943397d96a609f4ec1) animates a reference image with RGB pose maps.
The launcher downloads the [model and example poses](https://huggingface.co/FrancisRing/StableAnimator/tree/172658c01f49905d09f33c8872cc701e3f6d9ec5) from Hugging Face.
It runs 25 FP16 steps at 512 × 512 with PyTorch attention on one C500.

## Inference

Build the shared image from the repository root and set `MUXI_RENDER_DEVICE`
to the assigned card’s render node.

For your own motion,
replace `--author-poses` with `--poses /outputs/poses` and supply numbered
`frame_0.png`, `frame_1.png`, … pose maps.

Example input · [avatar.png](../../../models/stable_animator/avatar.png)

```bash
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
bash tianyi/platforms/MUXI_C500/stable_animator/run.sh \
  --image /workspace/tianyi/models/stable_animator/avatar.png --author-poses \
  --output /outputs/animation.mp4
```

## Evaluation

StableAnimator uses the same 16 case-1 pose maps for each of the 15 reference
images. The model uses FPS conditioning 7 and writes 16 frames at 8 fps.
VBench scores all ten dimensions on CPU with the original annotations.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model stable_animator
```

[VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md)
