# Chilled Remix v2 on MLU590

[Chilled Remix v2](https://huggingface.co/sazyou-roukaku/chilled_remix/tree/65baca89a69b349ce6d477e60ba497e718ba0ea1) is a Stable Diffusion 1.5 checkpoint for portrait and general text-to-image generation. The launcher downloads the original checkpoint, CLIP encoder and SD 1.5 YAML from their pinned Hugging Face revisions. [Weights and settings](../../../models/chilled_remix/config.json)

## Inference

```sh
bash tianyi/platforms/MLU_590/chilled_remix/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Both platforms use FP16, 512 × 512 output, 20 requested KDPM2 Ancestral steps and guidance 7.5.

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model chilled_remix
```

The archived GenEval scores over 100 prompts were 0.75000 on MLU590 and 0.73750 on A100.
