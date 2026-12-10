# Wan2.2 I2V A14B MoE Distill LightX2V

Generate a video from an image with the BF16 high- and low-noise distilled checkpoints. The DMD2 schedule uses timesteps 1000, 750, 500 and 250, switches experts after two steps and uses CFG 1. The run requested 720 × 1280. The 15 square references produced 960 × 960 videos with 81 frames at 16 fps. [Distilled weights](https://huggingface.co/lightx2v/Wan2.2-I2V-A14B-Moe-Distill-Lightx2v/tree/82511686812c99b6f307b975cbd57173e031feb9) · [Generation settings](config.json)

Example input · [bear.jpg](bear.jpg)

```bash
bash tianyi/models/wan22_i2v_moe_distill_lightx2v/run.sh --image /workspace/tianyi/models/wan22_i2v_moe_distill_lightx2v/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/wan22_i2v_moe_distill_lightx2v/sample.mp4
```

Three A100 workers generated the clips independently. All 15 decoded and the ten-dimension VBench I2V macro mean was **0.7533426675799622**. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```bash
python3 evaluation/vbench_i2v/evaluate.py --model wan22_i2v_moe_distill_lightx2v
```
