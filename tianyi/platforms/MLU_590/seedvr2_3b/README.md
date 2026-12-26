# SeedVR2 3B on MLU590

SeedVR2 3B restores images in one diffusion step using the released video VAE and text embeddings. The diffusion transformer keeps the original FP32 weights and uses BF16 autocast during denoising, as on A100. [Model weights](https://huggingface.co/ByteDance-Seed/SeedVR2-3B/tree/37255ff8cccfb01071b87f635a5948ca8d53117c)

## Inference

Run from the repository root with the shared MLU590 image. The VAE and diffusion transformer take turns on the MLU, with the inactive component stored in CPU memory.

Example input · [bench-128.png](../../../models/seedvr2_3b/bench-128.png)

```sh
bash tianyi/platforms/MLU_590/seedvr2_3b/run.sh \
  --image /workspace/tianyi/models/seedvr2_3b/bench-128.png \
  --output /outputs/restored.png --seed 42
```

## Evaluation

The evaluator downloads the official DIV2K validation data, restores 100 fixed 16×16 inputs to 64×64 and reports RGB PSNR and SSIM. The aligned MLU590 run measured 23.4648 dB and 0.5810, compared with 23.2483 dB and 0.5770 on A100. [Dataset and scoring](../../../../evaluation/div2k_seedvr/README.md)

```sh
python3 evaluation/div2k_seedvr/evaluate_MLU590.py --model seedvr2_3b
```
