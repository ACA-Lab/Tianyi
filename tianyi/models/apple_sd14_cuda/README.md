# Apple SD 1.4 (CUDA)

M000152 identifies Apple's Core ML distribution. The A100 run used the upstream Diffusers weights linked in the Apple model card, loaded in FP16. [Apple model card](https://huggingface.co/apple/coreml-stable-diffusion-v1-4) · [ModelScope weights](https://modelscope.cn/models/CompVis/stable-diffusion-v1-4/files)

The pipeline generated 512 × 512 images on one A100 with 50 PNDM steps, guidance scale 7.5 and a seeded CUDA generator. [Pinned revision and settings](config.json)

```bash
bash tianyi/models/apple_sd14_cuda/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/apple_sd14_cuda.png
python3 evaluation/geneval/evaluate.py --model apple_sd14_cuda
```

Run `M000152-t2i-03` scored **0.65** on all 100 prompts. [GenEval100 protocol](../../../evaluation/geneval/README.md)
