# DreamX-World-5B on MetaX C500

[DreamX-World-5B](https://huggingface.co/GD-ML/DreamX-World-5B) animates a still image using a prompt and a camera path. The [A100 configuration](../../../models/dreamx_world_5b/config.json) moves the camera forward at speed 6. The BF16 pipeline generates 33 frames at 1280 × 704 and 16 fps in four denoising steps.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned render node. The runner downloads DreamX from Hugging Face and the [Wan 2.2 components](https://modelscope.cn/models/Wan-AI/Wan2.2-TI2V-5B) from ModelScope.

DreamX uses the [shared A100 rounding table](../pyramid_flow_sd3/README.md#inference) for the initial noise and for each scheduler update. Put `a100-trig.npz` in `outputs/`.

Example input · [bear.jpg](../../../models/dreamx_world_5b/bear.jpg)

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/dreamx_world_5b/run.sh \
  --image /workspace/tianyi/models/dreamx_world_5b/bear.jpg \
  --prompt 'A bear stands in shallow water' \
  --seed 42 --output /outputs/dreamx.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses 15 image and prompt pairs with seeds 42–56. The video writer truncates corrected RGB values to match the scored clips. Keep the rounding table in the same directory. The CPU evaluator reports the mean of ten dimension scores.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model dreamx_world_5b
```
