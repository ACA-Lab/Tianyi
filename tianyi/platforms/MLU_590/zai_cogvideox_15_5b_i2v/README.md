# CogVideoX1.5-5B I2V on MLU590

CogVideoX1.5-5B I2V animates an image using a text prompt. The BF16 checkpoint stays on one MLU590 with VAE tiling and slicing enabled. The default generates 81 frames at 1360 × 768 in 50 DDIM steps with guidance 6, then writes H.264 at 8 FPS. [Checkpoint](https://huggingface.co/zai-org/CogVideoX1.5-5B-I2V/tree/46c90528707aebbe69066390b4fe7e7d24c9c2a4) · [Settings](../../../models/zai_cogvideox_15_5b_i2v/config.json)

Example input · [bear.jpg](../../../models/zai_cogvideox_15_5b_i2v/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/zai_cogvideox_15_5b_i2v/run.sh \
  --image /workspace/tianyi/models/zai_cogvideox_15_5b_i2v/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/zai_cogvideox_15_5b_i2v/waterfall.mp4
```

The official 15-image VBench I2V subset scored **0.778073** on MLU590 and **0.779962** on A100.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model zai_cogvideox_15_5b_i2v
```
