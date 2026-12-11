# Future Diffusion on MLU590

[Future Diffusion](https://huggingface.co/nitrosocke/Future-Diffusion) is a Stable Diffusion 2.0 fine-tune for futuristic 3D illustrations. The launcher downloads the pinned Diffusers weights, including the bundled VAE. The A100 and MLU590 launchers use FP16, 512 × 512 output, 50 DDIM steps, guidance 7.5 and a CPU noise generator.

## Inference

```sh
bash tianyi/platforms/MLU_590/future_diffusion/run.sh --prompt 'future style city market at night' --seed 42 --output /outputs/future_diffusion/market.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model future_diffusion
```

The archived GenEval scores over 100 prompts were 0.68125 on MLU590 and 0.71250 on A100.
