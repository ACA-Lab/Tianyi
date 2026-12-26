# LTX-Video 0.9.7 Depth IC-LoRA

LTX-Video 0.9.7 Depth animates a still image using estimated depth as the visual condition. The shared workflow uses Depth Anything V2 Small on CPU, normalizes each map to its 2nd and 98th percentiles, and repeats it as a 17-frame lossless control clip. The 13B model applies the Depth IC-LoRA with 30 Euler steps and guidance 3. [Model and adapter](https://huggingface.co/Lightricks/LTX-Video-ICLoRA-depth-13b-0.9.7/tree/d66e00210d13c37ea36b93d57efca10a41c2245f) · [Depth estimator](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/tree/5426e4f0f36572d16453bbda7a8389317b1bef99)

## Inference

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node. The launcher downloads the weights from Hugging Face and writes a 17-frame video at 896 × 512 and 24 fps.

Example input · [bear.jpg](../../../models/ltx097_depth_control/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/ltx097_depth_control/run.sh \
  --image /workspace/tianyi/models/ltx097_depth_control/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/ltx-depth.mp4
```

## Evaluation

The separate VBench-I2V evaluator runs the same depth workflow on 15 fixed image and prompt pairs and averages ten metrics on CPU. C500 scored **0.69264** and A100 scored **0.69219**. [Dataset and evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx097_depth_control
```
