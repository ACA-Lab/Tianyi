# Drawatoon v1 on MLU590

[Drawatoon v1](https://huggingface.co/fumeisama/drawatoon-v1/tree/7cc95bd28a2e5d7dc25da27e768dad8acc04b77d) is a PixArt-based model for illustrated layouts. The text-to-image entry uses the author's transformer with empty layout and reference inputs. It downloads the pinned Hugging Face components and uses BF16, 512 × 512 output, 30 denoising steps and guidance 4.5.

## Inference

```sh
bash tianyi/platforms/MLU_590/drawatoon_v1/run.sh --prompt 'a hand-drawn city park in autumn' --seed 42 --output /outputs/park.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model drawatoon_v1
```

The 100-prompt GenEval scores were 0.56875 on MLU590 and 0.55625 on A100.
