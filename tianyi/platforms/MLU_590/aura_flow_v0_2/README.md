# AuraFlow v0.2 on MLU590

[AuraFlow v0.2](https://huggingface.co/fal/AuraFlow-v0.2/tree/ea13150f559b7f85d2c5959297f7de10325584b4) is a text-to-image diffusion transformer. The launcher downloads the pinned Diffusers checkpoint from Hugging Face. It uses the A100 evaluation settings of 512 × 512 output, 20 denoising steps, guidance 3.5 and CPU-seeded noise. The text encoder and denoiser run in FP16, with an FP32 VAE decode.

## Inference

```sh
bash tianyi/platforms/MLU_590/aura_flow_v0_2/run.sh --prompt 'a ceramic teapot beside an open window' --seed 42 --output /outputs/teapot.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model aura_flow_v0_2
```

The 100-prompt GenEval scores were 0.81250 on MLU590 and 0.81875 on A100.
