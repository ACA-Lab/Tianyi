# BigLoveKlein1 FP8 on MLU590

[BigLoveKlein1 FP8](https://huggingface.co/Granddyser/flux-klein-9b-Biglove-Collection/tree/6f20a399ba143d389eb3a84621294d1a1253d18f) is a text-to-image checkpoint based on FLUX.2 Klein 9B. The shared graph generates 768 × 768 images using Euler, four steps and guidance 1. The launcher joins the same four BF16 text-encoder shards used for the A100 evaluation. Allow 16.4 GB for the temporary merged encoder under `outputs`, in addition to the downloaded files.

## Inference

Accept access to [FLUX.2 Klein Base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) and export `HF_TOKEN` before downloading.

```bash
tianyi/platforms/MLU_590/biglove_klein_1_fp8/run.sh \
    --prompt 'A photo of a bench.' --seed 42 --output /outputs/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model biglove_klein_1_fp8
```

Both archived runs scored 1.0 on the same 100 GenEval prompts.
