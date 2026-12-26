# Wan2.1 I2V 14B 720P on C500

[Wan2.1 I2V](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-720P-Diffusers) animates an image from a text prompt. The unquantized transformer and text encoder use BF16, while the image encoder and VAE use FP32. The C500 launcher uses PyTorch attention and offloads one transformer block at a time.

Example input · [bear.jpg](../../../models/wan21_i2v_14b_720p/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/wan21_i2v_14b_720p/run.sh \
  --image /workspace/tianyi/models/wan21_i2v_14b_720p/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/wan21_i2v_14b_720p/sample.mp4
```

The [VBench-I2V evaluation](../../../../evaluation/vbench_i2v/README.md) uses 50 UniPC steps and guidance 5. The 720p area budget gives 960 × 960 for the 15 square images. Each clip has 81 frames at 16 fps. The ten-dimension mean was **0.785212** on C500 and **0.783036** on A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_i2v_14b_720p
```
