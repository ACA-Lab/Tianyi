# Shap-E

Generate 20 views of an object on one 910B. The runner downloads [Shap-E](https://huggingface.co/openai/shap-e) from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/shap_e/run.sh \
    --prompt 'A wooden chair with a straight backrest' --output /outputs/chair
```

The [GPT-Eval3D](../../../../evaluation/gpteval3d/) subset uses 25 prompts from the [tournament](https://github.com/3DTopia/GPTEval3D/tree/0bd0630464be1779008d85310b810d677a4d598f/data/tournament-v0). The evaluator downloads OpenAI CLIP ViT-L/14 and scores the native 64 × 64 views.

```bash
python -m evaluation.gpteval3d.evaluate_ascend910b --model shap_e
```
