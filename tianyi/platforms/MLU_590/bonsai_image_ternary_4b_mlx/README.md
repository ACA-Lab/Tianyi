# Bonsai Image Ternary 4B MLX on MLU590

[PrismML's text-to-image model](https://huggingface.co/prism-ml/bonsai-image-ternary-4B-mlx-2bit/tree/2c24c81b934a658ba5590cf39088ba929985b4a8)
pairs a 2-bit transformer with a 4-bit text encoder. The MLU adapter reads
the packed MLX weights directly and runs both projections with Triton.
It uses the same [sampling settings](../../../models/bonsai_image_ternary_4b_mlx/config.json)
as the A100 version, with four FlowMatch Euler steps and guidance 1.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the checkpoint from Hugging Face. The VAE decodes
the 1024 × 1024 image in overlapping tiles and saves it to `outputs/bench.png`.

```bash
bash tianyi/platforms/MLU_590/bonsai_image_ternary_4b_mlx/run.sh \
    --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model bonsai_image_ternary_4b_mlx
```

The [GenEval run](../../../../evaluation/geneval/README.md) uses the first
100 prompts with seeds 42–141. The CPU scorer gives equal weight to the
single-object and two-object groups. The archived scores were **0.91875**
on MLU590 and **0.925** on A100.

On hosts without a Docker bridge, run `export TIANYI_GENEVAL_NETWORK=host`
in the shell before evaluation so the scorer can download its weights.
