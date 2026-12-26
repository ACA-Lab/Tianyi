# Stable Diffusion 2.1 Base on MLU590

Stable Diffusion 2.1 Base is a text-to-image model. The runner uses the same EMA checkpoint and ComfyUI graph as the A100 entry under `coreml_sd21_base_cuda`. It generates 512 × 512 images with 50 Euler steps, CFG 7.5, and seeded CPU noise. The FP16 denoiser and text encoder and the BF16 VAE run on one MLU590. [ModelScope checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1-base/files)

```sh
bash tianyi/platforms/MLU_590/coreml_sd21_base_cuda/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/sd21.png
```

The archived GenEval score over 100 prompts was **0.73125** on both platforms. The MLU590 evaluation generates the images on MLU and runs the GenEval detector on CPU. [Evaluation protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model coreml_sd21_base_cuda
```
