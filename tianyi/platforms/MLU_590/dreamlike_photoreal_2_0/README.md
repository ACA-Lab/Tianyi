# Dreamlike Photoreal 2.0 on MLU590

[Dreamlike Photoreal 2.0](https://huggingface.co/dreamlike-art/dreamlike-photoreal-2.0/tree/d9e27ac81cfa72def39d74ca673219c349f0a0d5) is a photorealistic Stable Diffusion 1.5 fine-tune. The launcher downloads the pinned Diffusers snapshot from Hugging Face. Both platforms use FP16, 512 × 512 output, 25 DDIM steps and guidance 7.5.

## Inference

```sh
bash tianyi/platforms/MLU_590/dreamlike_photoreal_2_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model dreamlike_photoreal_2_0
```

The archived GenEval scores over 100 prompts were 0.62500 on MLU590 and 0.63125 on A100.
