# Shuttle 3 Diffusion on MLU590

[Shuttle 3](https://huggingface.co/shuttleai/shuttle-3-diffusion/tree/7b614c4766aa486b7a1af9234cfce94255b1623b)
is a text-to-image model based on FLUX. The author's example uses four
FlowMatch Euler steps at 1024 × 1024 with guidance 3.5 and a 256-token T5 limit.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/README.md).
The launcher downloads the checkpoint from Hugging Face. Both text encoders,
the transformer and the VAE run in BF16 on one card.

```bash
bash tianyi/platforms/MLU_590/shuttle_3_diffusion/run.sh \
    --prompt 'a weathered wooden bench in a snowy park' --seed 42 --output /outputs/shuttle_3.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with one image per prompt. Seeds 42–141 determine the initial noise on the CPU.
The detector allows TF32 for convolutions only, matching the A100 scorer.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model shuttle_3_diffusion
```
