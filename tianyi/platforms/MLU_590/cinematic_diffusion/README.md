# Cinematic Diffusion on MLU590

[Cinematic Diffusion](https://huggingface.co/ckpt/Cinematic-Diffusion/tree/b4025d22469ae21b605baa59f00acba62166989f) is a Stable Diffusion checkpoint for cinematic imagery. The launcher downloads the pinned Diffusers components from Hugging Face. It uses the A100 sampling settings of FP16, 512 × 512 output, 20 PNDM steps and guidance 7.5.

## Inference

```sh
bash tianyi/platforms/MLU_590/cinematic_diffusion/run.sh --prompt 'a misty street at dawn' --seed 42 --output /outputs/street.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model cinematic_diffusion
```

The archived 100-prompt GenEval scores were 0.66250 on MLU590 and 0.64375 on A100.
