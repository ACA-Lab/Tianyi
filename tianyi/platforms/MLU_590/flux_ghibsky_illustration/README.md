# FLUX Ghibsky Illustration LoRA on MLU590

[Ghibsky Illustration](https://huggingface.co/aleksa-codes/flux-ghibsky-illustration/tree/0b7df1ab6b8e34c814be68c13a64b57f37213aeb) gives FLUX.1-dev an illustrated look. The launcher downloads the original v1 adapter from Hugging Face and the base from ModelScope. Model CPU offload moves each component to the MLU for its forward pass. The denoiser runs in FP16 and the VAE decodes in FP32.

## Inference

```sh
bash tianyi/platforms/MLU_590/flux_ghibsky_illustration/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The A100 and MLU590 launchers share the 1024 × 1024 size, 28 FlowMatch Euler steps, guidance 3.5 and CPU-seeded noise.

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_ghibsky_illustration
```

GenEval scores one image per prompt for the first 100 prompts. Both archived runs scored 0.84375.
