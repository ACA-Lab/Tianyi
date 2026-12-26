# AnimateLCM-I2V on MetaX C500

[AnimateLCM-I2V](https://huggingface.co/wangfuyun/AnimateLCM-I2V/tree/d02310350d90c0cce3222beb5e6b280c0236bb28)
animates a reference image with a motion adapter and a spatial LoRA on
[Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14).
The [A100 configuration](../../../models/animatelcm_i2v/config.json) sets
both motion scale and LoRA alpha to 0.8. Four LCM steps at guidance 1 produce
16 frames at 512 × 512 and 8 fps.

## Inference

[Build the shared C500 image](../whitebox_cartoonizer/README.md#inference) and
set `MUXI_RENDER_DEVICE` to the allocated card. The first run downloads the
weights from Hugging Face. The launcher enables MACA's A100-compatible random
stream for the VAE and the sampler.

Example input · [bear.jpg](../../../models/animatelcm_i2v/bear.jpg)

```sh
tianyi/platforms/MUXI_C500/animatelcm_i2v/run.sh \
  --image /workspace/tianyi/models/animatelcm_i2v/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/animatelcm.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses the 15 reference
images in order. The VAE shares a random stream seeded once at 42. Denoising
uses a separate generator for each clip with seeds 42–56. The ten-dimension
mean was 0.696789 on C500 and 0.696766 on A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model animatelcm_i2v
```
