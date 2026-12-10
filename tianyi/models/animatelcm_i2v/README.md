# AnimateLCM-I2V

The SD 1.5 pipeline uses the AnimateLCM motion checkpoint, image encoder and spatial LoRA. It generates 16 frames at 512 × 512 and 8 fps in four LCM steps. The author sets motion scale and spatial LoRA alpha to 0.8. The UNet reads the original SD 1.5 tensors from safetensors. [Motion checkpoint and LoRA](https://huggingface.co/wangfuyun/AnimateLCM-I2V/tree/d02310350d90c0cce3222beb5e6b280c0236bb28) · [Base](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14) · [Author code](https://github.com/G-U-N/AnimateLCM/tree/9a5a314f4294340c76f4b49638d78f98d1c6e763/animatelcm_sd15)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/animatelcm_i2v/run.sh --image /workspace/tianyi/models/animatelcm_i2v/bear.jpg --prompt "a brown bear in the water with a fish in its mouth" --seed 42 --output /outputs/animatelcm.mp4
```

Run `M002215-i2v-06` used one A100 and all 15 image/prompt pairs. The mean over the ten VBench I2V dimensions was **0.696766**. [VBench I2V evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model animatelcm_i2v
```
