# Dungeons-and-Diffusion on MLU590

[Dungeons-and-Diffusion](https://huggingface.co/0xJustin/Dungeons-and-Diffusion) generates fantasy character illustrations from text. The MLU590 and A100 runners use the same [Diffusers checkpoint and sampling settings](../../../models/dungeons_and_diffusion/config.json). Both generate 512 × 512 images in FP16 with 20 PNDM steps and guidance 7.5.

## Inference

The runner downloads the pinned weights from Hugging Face. To reproduce the A100 initial noise, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host. Run from the repository root.

```bash
bash tianyi/platforms/MLU_590/dungeons_and_diffusion/run.sh \
    --prompt 'a wizard studying a map in a torchlit dungeon' --seed 42 \
    --output /outputs/dungeons_and_diffusion/wizard.png
```

## GenEval

The [evaluator](../../../../evaluation/geneval/README.md) generates one image per prompt on MLU590 using seeds 42–141 and scores the 100 images on CPU. GenEval averaged **0.58750** on MLU590 and **0.59375** on A100 across the single-object and two-object categories.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model dungeons_and_diffusion
```
