# LingBot World Base Cam NF4 on MLU590

[LingBot World Base Cam NF4](https://huggingface.co/cahlen/lingbot-world-base-cam-nf4) generates a video from an image and a prompt. One MLU590 runs the high-noise and low-noise experts in turn. The text encoder runs on CPU.

## Inference

The first run downloads the packed weights and model code from Hugging Face.

Example input · [bear.jpg](../../../models/lingbot_world_base_cam_nf4/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/lingbot_world_base_cam_nf4/run.sh \
  --image /workspace/tianyi/models/lingbot_world_base_cam_nf4/bear.jpg \
  --prompt 'A bear stands in shallow water' \
  --output /outputs/result.mp4
```

The clip has 81 frames at 16 fps. The sampler uses 40 UniPC steps, guidance 5 and shift 5. The frame size follows the input aspect ratio within the 480 × 832 pixel budget.

## Evaluation

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model lingbot_world_base_cam_nf4
```

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses 15 image and prompt pairs without camera trajectories. The CPU scorer reports the mean across ten dimensions.
