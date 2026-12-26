# AB4.5 on MLU590

[AB4.5](https://huggingface.co/aioe/AB4.5_AC0.2/tree/eefa5b2fc8779beb5e225df8c3dec7785d99b30c) merges Anything v4.5 and Basil Mix for character illustrations with realistic textures. The launcher downloads the FP16 checkpoint, CLIP text encoder, tokenizer and SD 1.5 YAML from the [same revisions as A100](../../../models/ab4_5/config.json).

## Inference

```sh
bash tianyi/platforms/MLU_590/ab4_5/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ab4_5/bench.png
```

The model runs on MLU590. The CPU generates the initial and per-step noise so A100 and MLU590 use the same draws.

The default settings are 512 × 512 pixels, 30 KDPM2 Ancestral steps, Karras sigmas and guidance 13. The author's CLIP Skip 2 selects the penultimate layer (`clip_skip=1` in Diffusers). The default negative prompt is `(worst quality, low quality:1.2),`.

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model ab4_5
```

GenEval uses the first 100 prompts with seeds 42 through 141. The score averages single-object and two-object accuracy.
