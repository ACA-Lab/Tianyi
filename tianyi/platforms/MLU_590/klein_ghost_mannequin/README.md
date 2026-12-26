# FLUX.2 Klein Ghost Mannequin on MLU590

Ghost Mannequin is a rank-256 LoRA for product photos of clothing on an
invisible form. It runs on FLUX.2 Klein Base 9B in BF16. Diffusers moves
each component to the MLU when needed and stores idle weights in host memory.

## Inference

Accept the [base model terms](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B)
and give the container Hugging Face access. After rebuilding the shared
MLU590 image, run from the repository root. The first run downloads the
base and the [LoRA](https://huggingface.co/nhathoangfoto/FLUX.2-klein-ghost-mannequin/tree/76c45c81ce3bedb4774e89cefd34fe3f96273b67).

```bash
bash tianyi/platforms/MLU_590/klein_ghost_mannequin/run.sh \
    --prompt 'a navy cotton jacket on an invisible mannequin, white background' \
    --seed 42 --output /outputs/klein_ghost_mannequin/jacket.png
```

Both platforms use the [same settings](../../../models/klein_ghost_mannequin/config.json)
for 1024 × 1024 images, 25 steps and guidance 3. The LoRA weight is 0.85.
The MLU adapter computes rotary frequencies on the CPU and uses Philox to
approximate CUDA's initial noise.

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model klein_ghost_mannequin
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged and seeds 42–141. The CPU scorer matched 78/80 single-object and
14/20 two-object prompts on MLU590. Mean accuracy was **0.83750** on MLU590
and **0.83125** on A100.
