# DeciDiffusion v1.0

The archived A100 run used Deci’s FlexibleUNet architecture and its separate released weights. It generated 512 × 512 images with 50 DDIM steps, guidance scale 7.5, the author’s guidance rescale of 0.7, FP16 denoising, FP32 VAE decoding and a seeded CPU generator. [Model release](https://huggingface.co/Deci/DeciDiffusion-v1-0/tree/99d0c312e8e00e1bfb1aa89ad52b2a34f5829c2d) · [Code license](https://huggingface.co/Deci/DeciDiffusion-v1-0/blob/99d0c312e8e00e1bfb1aa89ad52b2a34f5829c2d/LICENSE-MODEL.md) · [Weights license](https://huggingface.co/Deci/DeciDiffusion-v1-0/blob/99d0c312e8e00e1bfb1aa89ad52b2a34f5829c2d/LICENSE-WEIGHTS.md) · [Generation settings](config.json)

```bash
bash tianyi/models/deci_diffusion_v1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/deci_diffusion_v1/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.65**, with 80 of 80 single-object prompts and 6 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model deci_diffusion_v1
```
