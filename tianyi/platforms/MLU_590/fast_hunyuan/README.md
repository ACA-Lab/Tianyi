# FastHunyuan on MLU590

FastHunyuan uses the published distilled HunyuanVideo checkpoint and Tencent's native sampler. It generates 33 frames at 512 × 320 and 24 fps using six reverse Euler flow steps, shift 17 and embedded guidance 7. The shared image fetches the transformer, VAE and both text encoders from Hugging Face. [Checkpoint](https://huggingface.co/FastVideo/FastHunyuan/tree/7113d8031b751b8734bdc08d60d2cbe27b16dca2) · [Sampling settings](../../../models/fast_hunyuan/config.json)

## Inference

The denoiser runs in BF16 on MLU. Sequential CPU offload moves weights for the FP16 VAE and text encoders to the MLU when needed. The native H.264 writer saves the result as an MP4.

```sh
bash tianyi/platforms/MLU_590/fast_hunyuan/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/fast_hunyuan/swimming.mp4
```

## Evaluation

VBench checks all 33 frames for each of the 15 fixed prompts. It runs 16 dimensions on MLU590, with CPU grid sampling in AMT. The archived mean was **0.665948**. [VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model fast_hunyuan
```
