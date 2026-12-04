# Apple SDXL Base (CUDA)

M000153 identifies Apple's Core ML distribution. The A100 run used the upstream Stability AI SDXL Base 1.0 Diffusers FP16 weights linked in the Apple model card. [Apple model card](https://huggingface.co/apple/coreml-stable-diffusion-xl-base) · [ModelScope weights](https://modelscope.cn/models/stabilityai/stable-diffusion-xl-base-1.0/files)

The pipeline generated 1024 × 1024 images on one A100 with 30 Euler steps, guidance scale 7.5, a CUDA generator and the SDXL invisible watermarker. [Pinned revision and settings](config.json)

```bash
bash tianyi/models/apple_sdxl_base_cuda/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sdxl.png
python3 evaluation/geneval/evaluate.py --model apple_sdxl_base_cuda
```

Run `M000153-t2i-07` scored **0.875** on all 100 prompts. [GenEval100 protocol](../../../evaluation/geneval/README.md)
