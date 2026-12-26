# HunyuanVideo I2V Q4_1 on MetaX C500

HunyuanVideo I2V animates a reference image from a text prompt. This workflow
uses the Q4_1 checkpoint with BF16 sampling and VAE decoding. It runs 20
Euler steps with embedded guidance 6 and exports 57 frames at 720 × 720 and
24 fps. Both platforms use the same ComfyUI graph and H.264 writer.
[Checkpoint](https://huggingface.co/city96/HunyuanVideo-I2V-gguf/tree/820c6e6c020c06b8f257443be74437dde24b1fb6)
· [Workflow](../../../models/hunyuan_video_i2v_q4_1/workflow.json)

[Build the shared image](../README.md#setup) from the repository root. The launcher downloads the pinned weights.

Example input · [bear.jpg](../../../models/hunyuan_video_i2v_q4_1/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/hunyuan_video_i2v_q4_1/run.sh \
  --image /workspace/tianyi/models/hunyuan_video_i2v_q4_1/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/hunyuan-video.mp4
```

Evaluate the same 15 conditions used on A100. The evaluation downloads the
official images and judge weights and computes the ten VBench-I2V dimensions.
[VBench-I2V setup](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model hunyuan_video_i2v_q4_1
```
