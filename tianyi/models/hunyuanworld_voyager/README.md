# HunyuanWorld-Voyager

The runner downloads the [Voyager checkpoint](https://huggingface.co/tencent/HunyuanWorld-Voyager), HunyuanVideo-I2V VAE and text encoders. The archived one-A100 run used 50 Euler steps and 49 input frames. The sampler outputs 45 scored RGB frames at 576 × 320 and 24 FPS after its latent-prefix trim and the crop from the RGB/depth composite.

Example input · [bear.jpg](bear.jpg)

```bash
tianyi/models/hunyuanworld_voyager/run.sh --image /workspace/tianyi/models/hunyuanworld_voyager/bear.jpg \
  --prompt "a brown bear in the water with a fish in its mouth" \
  --seed 42 --output /outputs/generated.mp4
python3 evaluation/vbench_i2v/evaluate.py --model hunyuanworld_voyager --expected-frames 45
```

The evaluator downloads the 15 frozen VBench-I2V images. For each image the runner synthesizes a planar pan and zoom with depth fixed at 1.0. The archived **0.7745984821152426** averages the nine visual VBench-I2V dimensions used for this run. The camera-motion dimension is omitted.
