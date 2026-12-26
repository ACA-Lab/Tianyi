# NVIDIA ChronoEdit 14B Upscaler

M001407 uses a BF16 denoiser, a float32 CLIP vision encoder, UniPC flow shift 5, model CPU offload and Wan VAE tiling. The upscaler fuses the original LoRA at strength 1 into the transformer. [Upscaler](https://huggingface.co/nvidia/ChronoEdit-14B-Diffusers-Upscaler-Lora/tree/80dad01baaa04f227a9222e37b5029656105f42e) [Base model](https://huggingface.co/nvidia/ChronoEdit-14B-Diffusers/tree/26b33e0d056203dc30c733ad02b86ac225eb17d5)

Example input · [bench-128.png](bench-128.png)

```sh
bash tianyi/models/chronoedit_14b_upscaler/run.sh \
  --image /workspace/tianyi/models/chronoedit_14b_upscaler/bench-128.png \
  --prompt 'Sharpen the details of the wooden bench.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model chronoedit_14b_upscaler
```

The archived workflow resized each RGB source to 384 × 256 with Lanczos, generated five 768 × 512 frames at 50 steps and CFG 5 with temporal reasoning disabled, and scored the final frame. Run `M001407-edit-43` used CUDA seeds 42–91 on one A100. The ImgEdit Judge mean over 50 edits was **3.27/5 = 0.654**, including 12 responses with a score-order violation. [Evaluation protocol](../../../evaluation/imgedit/README.md)
