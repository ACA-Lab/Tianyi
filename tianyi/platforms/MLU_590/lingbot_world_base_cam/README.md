# LingBot World Base Cam on MLU590

[LingBot World](https://github.com/Robbyant/lingbot-world) turns a still image and a prompt into a video. This example lets the model choose the camera motion. Eight MLU590 cards share the text encoder and the two denoisers.

## Inference

Use the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images). The first run downloads the [checkpoint](https://huggingface.co/robbyant/lingbot-world-base-cam/tree/6fc824ffc338d64c97c77e2eb8c0f4cfc24d82bd). To match the A100 noise, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host.

Example input · [source.jpg](../../../models/lingbot_world_base_cam/source.jpg)

```bash
bash tianyi/platforms/MLU_590/lingbot_world_base_cam/run.sh \
  --image /workspace/tianyi/models/lingbot_world_base_cam/source.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --seed 42 --output /outputs/lingbot.mp4
```

The 70-step UniPC sampler uses shift 10 and guidance 5 for both denoisers. The output keeps the input aspect ratio and plays 161 frames at 16 fps.

## Evaluation

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model lingbot_world_base_cam
```

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses the same 15 image and prompt pairs as A100, with seeds 42–56. The square inputs produce 624 × 624 videos. The score averages all ten dimensions.
