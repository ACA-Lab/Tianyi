# LingBot World Base Cam NF4

The launcher uses the publisher's packed NF4 checkpoints and inference code from a pinned Hugging Face revision. The archived run swapped the two experts on one A100, used 40 UniPC steps with guidance 5 and emitted 81 frames at 16 fps. The reference image sets the aspect ratio, with an area budget of 480 × 832 pixels. [Publisher](https://huggingface.co/cahlen/lingbot-world-base-cam-nf4/tree/12a8e992005c076c14e2387d5ae9bb4cf25c05d5)

Example input · [bear.jpg](bear.jpg)

```bash
bash tianyi/models/lingbot_world_base_cam_nf4/run.sh --image /workspace/tianyi/models/lingbot_world_base_cam_nf4/bear.jpg --prompt "A bear stands in shallow water" --output /outputs/result.mp4
python3 -m evaluation.vbench_i2v.evaluate --model lingbot_world_base_cam_nf4
```

The archived VBench I2V score was **0.8836368506904162** for the 15 frozen image and prompt pairs. The run used image and text conditioning with the optional camera input omitted. [VBench I2V protocol](../../../evaluation/vbench_i2v/README.md)
