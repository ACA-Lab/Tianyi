# SHARP CoreML companion on Ascend 910B

Use the [Apple SHARP weights](https://huggingface.co/apple/Sharp) to predict a Gaussian scene. Set the focal length in pixels at the input resolution.

```bash
bash tianyi/platforms/Ascend_910B/sharp_coreml_cuda/run.sh --image /outputs/input.png --focal-pixels 1446.165 --output /outputs/scene.ply
```

For [DTU scan 103](../../../../evaluation/sharp_dtu/), predict from view 15 on the NPU and render view 23 on CPU.

```bash
python3 -m evaluation.sharp_dtu.evaluate_ascend910b
```
