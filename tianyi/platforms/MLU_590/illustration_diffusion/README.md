# Illustration Diffusion on MLU590

[Illustration Diffusion](https://huggingface.co/ogkalu/Illustration-Diffusion/tree/d422f88702aafe2a62b3943aad1e094972c7a7fa) is a Stable Diffusion 1.5 fine-tune for illustrated images. The launcher downloads the original checkpoint, CLIP encoder and SD 1.5 YAML from their pinned Hugging Face revisions. [Weights and settings](../../../models/illustration_diffusion/config.json)

## Inference

```sh
bash tianyi/platforms/MLU_590/illustration_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Both platforms use FP16, 512 × 512 output, 20 requested PNDM steps and guidance 7.5.

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model illustration_diffusion
```

The archived GenEval scores over 100 prompts were 0.63750 on MLU590 and 0.66250 on A100.
