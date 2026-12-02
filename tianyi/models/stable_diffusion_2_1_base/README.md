# Stable Diffusion 2.1 Base

Generate a 512 × 512 image from a text prompt on one NVIDIA A100. The benchmark used the FP16 text encoder, UNet and VAE with the PNDM scheduler, 20 denoising steps and guidance scale 7.5. The launcher downloads the pinned Hugging Face copy. All 12 inference files match the archived ModelScope release by SHA-256. [ModelScope release](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1-base/files?Revision=e7d7cb159deb9e35d3a5bf401c189d395fccfda2) · [Hugging Face release](https://huggingface.co/sd2-community/stable-diffusion-2-1-base/tree/4e63672c03103b6c636b8fb4119ba982469b2955) · [Generation settings](config.json)

```bash
bash tianyi/models/stable_diffusion_2_1_base/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/stable_diffusion_2_1_base/bench.png
```

Run all 100 GenEval prompts from the repository root. The official evaluator marked 76 of 80 single-object prompts and 7 of 20 two-object prompts correct. The mean of the two category accuracies was **0.65**. [GenEval dataset and evaluation procedure](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model stable_diffusion_2_1_base
```
