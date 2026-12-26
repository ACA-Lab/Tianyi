# Mochi 1 Transformer 42 on MLU590

Mochi 1 Transformer 42 is a text-to-video model with a 42-layer denoiser. It uses BF16 weights and the FastMochi text encoder, VAE and scheduler. The pipeline stays resident on one MLU590 and uses VAE tiling. It generates 85 frames at 848 × 480 and 30 fps with 64 steps and guidance 4.5. [Denoiser](https://huggingface.co/NimVideo/mochi-1-transformer-42/tree/91c1e1cdeb2c3975f77e3f596df6a709363dbc63) · [Base components](https://huggingface.co/FastVideo/FastMochi-diffusers/tree/92d7fc43102e9ba52d47d49fbab23e79a0d7fdfa)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. This command writes `outputs/mochi-42.mp4` with the default output mount.

```sh
bash tianyi/platforms/MLU_590/mochi_1_transformer_42/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/mochi-42.mp4
```

## Evaluation

The evaluator generates one clip for each of the 15 VBench prompts on MLU590 and averages the 16 CPU judge scores. The archived run scored **0.600172**. [Prompts and judges](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model mochi_1_transformer_42
```

The run saves the videos and `vbench_metrics.json` under `outputs/mochi_1_transformer_42/vbench-t2v15-mlu590/`.
