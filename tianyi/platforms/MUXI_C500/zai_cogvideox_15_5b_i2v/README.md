# CogVideoX1.5-5B I2V on MetaX C500

[CogVideoX1.5-5B I2V](https://huggingface.co/zai-org/CogVideoX1.5-5B-I2V) animates a reference image using a text prompt. It runs 50 DDIM steps with guidance 6 in BF16. C500 uses MACA FlashAttention in the video transformer and shares the [A100 settings](../../../models/zai_cogvideox_15_5b_i2v/config.json) for sequential CPU offload, VAE slicing and tiling.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the checkpoint. The output has 81 frames at 1360 × 768 and 8 fps.

Example input · [bear.jpg](../../../models/zai_cogvideox_15_5b_i2v/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/zai_cogvideox_15_5b_i2v/run.sh \
  --image /workspace/tianyi/models/zai_cogvideox_15_5b_i2v/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses 15 image and prompt pairs with device seeds 42–56. The final score averages ten dimensions, including camera motion.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model zai_cogvideox_15_5b_i2v
```
