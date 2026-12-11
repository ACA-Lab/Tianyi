# Dreamlike Photoreal 1.0 on MLU590

[Dreamlike Photoreal 1.0](https://huggingface.co/dreamlike-art/dreamlike-photoreal-1.0/tree/16ce9084bcc3688f687f7292536dd1a9d292bed6) is a photorealistic Stable Diffusion 1.5 fine-tune. The launcher downloads the pinned Diffusers snapshot from Hugging Face. Both platforms use FP16, 512 × 512 output, 20 DDIM steps and guidance 7.5.

## Inference

```sh
bash tianyi/platforms/MLU_590/dreamlike_photoreal_1_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model dreamlike_photoreal_1_0
```

The archived GenEval scores over 100 prompts were 0.55000 on MLU590 and 0.53750 on A100.
