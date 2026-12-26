# Qwen Edit 2511 Studio DeLight on MLU590

[Studio DeLight](https://huggingface.co/prithivMLmods/QIE-2511-Studio-DeLight) is a LoRA for [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) that evens out lighting while preserving the subject and composition. Both checkpoints download from Hugging Face and stay on one MLU590 in BF16.

## Inference

The [A100 entry](../../../models/qwen_edit_studio_delight/infer.py) resizes the RGB image to 512 × 512 and adds the lighting instruction to the prompt. The MLU entry uses the same preprocessing, LoRA weight of 1, 16 steps and true CFG of 4.

Example input · [portrait.jpg](../../../models/qwen_edit_studio_delight/portrait.jpg)

```sh
bash tianyi/platforms/MLU_590/qwen_edit_studio_delight/run.sh \
  --image /workspace/tianyi/models/qwen_edit_studio_delight/portrait.jpg \
  --prompt 'Keep the natural skin texture and soften the shadows.' \
  --seed 42 --output /outputs/delight.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_studio_delight
```

[ImgEdit](../../../../evaluation/imgedit/README.md) scores 50 edits with seeds 42–91. The judge receives each original instruction without the lighting prefix. The mean score was 3.50/5 on MLU590 and 3.42/5 on A100.
