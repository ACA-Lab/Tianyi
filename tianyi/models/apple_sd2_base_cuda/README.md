# Apple SD 2 Base (CUDA)

M000151 identifies Apple's Core ML distribution. The A100 run used the upstream Diffusers weights linked in the Apple model card, loaded in FP16. [Apple model card](https://huggingface.co/apple/coreml-stable-diffusion-2-base) · [ModelScope weights](https://modelscope.cn/models/stabilityai/stable-diffusion-2-base/files)

The pipeline generated 512 × 512 images on one A100 with 50 PNDM steps, guidance scale 7.5 and a seeded CUDA generator. [Pinned revision and settings](config.json)

```bash
bash tianyi/models/apple_sd2_base_cuda/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/apple_sd2_base_cuda.png
python3 evaluation/geneval/evaluate.py --model apple_sd2_base_cuda
```

Run `M000151-t2i-08` scored **0.66875** on all 100 prompts. [GenEval100 protocol](../../../evaluation/geneval/README.md)
