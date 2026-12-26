# GPT-Eval3D for Shap-E

Tianyi uses 25 fixed prompts from the 110 text-to-3D prompts in GPT-Eval3D (2024) tournament-v0. The subset bounds the evaluation to 500 renders on one A100 and keeps the archived inputs reproducible. The evaluator downloads the original prompts and runs 64 steps with guidance 15 and CUDA seed 1457 for each prompt. [GPT-Eval3D](https://github.com/3DTopia/GPTEval3D)

OpenAI CLIP ViT-L/14 measures prompt-to-view alignment. The evaluator averages cosine similarity multiplied by 100 over the 20 native 64×64 views per prompt, then averages the 25 prompt scores. The archived A100 result was **20.356953125000004**. The same CUDA 12.4 image provides generation and scoring. [OpenAI CLIP](https://github.com/openai/CLIP)

```sh
python3 evaluation/gpteval3d/evaluate.py --output-dir outputs/shap_e/gpteval3d
```

The output directory contains per-prompt views and `metrics.json` with all view scores.

## MetaX C500

Run the same 25 prompts with the shared C500 image.

```sh
python3 -m evaluation.gpteval3d.evaluate_MUXIC500 --model shap_e
```

Both sets of archived outputs were scored on one C500 using FP16 OpenAI CLIP.
C500 scored **20.2305** and A100 scored **20.3543**.
