# DreamX-World-5B-Cam on MetaX C500

[DreamX-World-5B-Cam](https://huggingface.co/GD-ML/DreamX-World-5B-Cam) animates a still image using a prompt and a camera path. The [A100 configuration](../../../models/dreamx_world_5b_cam/config.json) selects the author’s `wk` action at speed 6. One C500 runs the BF16 pipeline with model CPU offload.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the DreamX transformer from Hugging Face and the [Wan 2.2 components](https://modelscope.cn/models/Wan-AI/Wan2.2-TI2V-5B) from ModelScope.

The pipeline uses 20 FlowMatch steps and guidance 3.0 to generate 33 frames at 640 × 352 and 16 fps.

Example input · [source.jpg](../../../models/dreamx_world_5b_cam/source.jpg)

```sh
bash tianyi/platforms/MUXI_C500/dreamx_world_5b_cam/run.sh \
  --image /workspace/tianyi/models/dreamx_world_5b_cam/source.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --seed 42 --output /outputs/coast.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) prepares 15 image and prompt pairs. Each video uses the same camera path and its assigned CPU seed. The evaluator scores ten dimensions on the CPU and reports their mean.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model dreamx_world_5b_cam
```
