# Qwen Image Edit Causal (M001129)

Runs the author's block-causal pipeline in BF16. ImgEdit50 uses the fast Qwen2.5-VL Judge processor from the archived MLU run.

```bash
bash tianyi/platforms/MLU_590/qwen_image_edit_causal/run.sh --image /outputs/input.jpg --prompt 'Make the sky blue' --output /outputs/edited.png
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_image_edit_causal
```

The archived ImgEdit50 Judge score was **0.778**.
