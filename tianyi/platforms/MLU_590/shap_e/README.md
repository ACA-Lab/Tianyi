# Shap-E on MLU590

[Shap-E](https://huggingface.co/openai/shap-e) generates a 3D representation from a text prompt. The renderer saves 20 RGB views around the object, each at 64 × 64 pixels.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/). The first run downloads the OpenAI checkpoint from Hugging Face. Inference uses FP16, 64 Heun steps and guidance 15.

```sh
bash tianyi/platforms/MLU_590/shap_e/run.sh --prompt 'A wooden chair with a straight backrest' --output /outputs/chair
```

The views appear in `outputs/chair/` as `frame_00.png` through `frame_19.png`.

## Evaluation

```sh
python3 evaluation/gpteval3d/evaluate_MLU590.py --model shap_e
```

The evaluator fetches the [GPT-Eval3D prompts](https://github.com/3DTopia/GPTEval3D) and uses the same 25 prompts and seed 1457 as A100. OpenAI CLIP ViT-L/14 scores all 500 views. The mean score and per-view results are in `outputs/shap_e/gpteval3d/metrics.json`.
