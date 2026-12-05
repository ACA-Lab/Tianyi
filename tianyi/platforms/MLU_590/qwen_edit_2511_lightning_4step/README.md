# Qwen Image Edit 2511 Lightning (M001128)

Applies the four-step Lightning LoRA in BF16 with sequential CPU offload.

```bash
bash tianyi/platforms/MLU_590/qwen_edit_2511_lightning_4step/run.sh --image /outputs/input.jpg --prompt 'Make the sky blue' --output /outputs/edited.png
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_2511_lightning_4step
```

The archived ImgEdit50 Judge score was **0.794**.
