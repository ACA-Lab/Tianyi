# Zai CogVideoX-5B I2V on MLU590

The model takes an RGB source image and a prompt, then generates 49 frames at 720 × 480 and 8 fps. It uses BF16, 50 DDIM steps, guidance 6, and keeps the weights on one MLU590 with VAE slicing and tiling. [Hugging Face](https://huggingface.co/zai-org/CogVideoX-5b-I2V/tree/a6f0f4858a8395e7429d82493864ce92bf73af11) · [Configuration](../../../models/zai_cogvideox_5b_i2v/config.json)

Example input · [bear.jpg](../../../models/zai_cogvideox_5b_i2v/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/zai_cogvideox_5b_i2v/run.sh \
  --image /workspace/tianyi/models/zai_cogvideox_5b_i2v/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/zai_cogvideox_5b_i2v/sample.mp4
```

The 15-clip VBench I2V run scored **0.870889** on MLU590 and **0.868582** on A100, averaged across 10 dimensions.

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model zai_cogvideox_5b_i2v
```
