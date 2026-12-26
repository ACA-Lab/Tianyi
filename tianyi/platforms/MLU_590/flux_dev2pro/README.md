# Flux-Dev2Pro on MLU590

[Flux-Dev2Pro](https://huggingface.co/ashen0209/Flux-Dev2Pro) fine-tunes the FLUX.1-dev transformer for LoRA training. The launcher downloads the pinned transformer from Hugging Face and the FLUX.1-dev text encoders, tokenizers, scheduler and VAE from ModelScope. It uses BF16 model offload, 1024 × 1024 output, 50 FlowMatch Euler steps and guidance 3.5, matching the A100 evaluation settings.

## Inference

```sh
bash tianyi/platforms/MLU_590/flux_dev2pro/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_dev2pro
```

The archived 100-prompt GenEval scores were 0.79375 on MLU590 and 0.78125 on A100.
