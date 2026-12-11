# FLUX The Point LoRA on MLU590

[The Point](https://huggingface.co/alvdansen/the-point-flux/tree/e37a513324a1f8921e70ee3474080173b26a8cc5) is an illustration LoRA for FLUX.1-dev. MLU590 holds the pipeline on one card and applies the adapter without fusing it. The denoiser runs in FP16 and the VAE decodes in FP32.

## Inference

```sh
bash tianyi/platforms/MLU_590/the_point_flux/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Inference downloads the pinned adapter from Hugging Face and FLUX.1-dev from ModelScope. Both platforms use 1024 × 1024 output, 28 FlowMatch Euler steps, guidance 3.5 and CPU-seeded noise.

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model the_point_flux
```

GenEval scores one image for each of the first 100 prompts. The archived A100 and MLU590 runs both scored 0.81875.
