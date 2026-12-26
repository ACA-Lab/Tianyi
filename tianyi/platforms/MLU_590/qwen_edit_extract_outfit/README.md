# Qwen Edit 2511 Extract Outfit on MLU590

[Extract Outfit](https://huggingface.co/prithivMLmods/QIE-2511-Extract-Outfit) is a LoRA for Qwen Image Edit 2511. It turns clothing from a source photo into a flat mockup. The [shared runner](../../../models/qwen_edit_extract_outfit/infer.py) adds the extraction instruction before your prompt.

## Inference

The first run downloads the base model and LoRA from Hugging Face. Both platforms use BF16, LoRA weight 1, 40 steps and true CFG 4.

Example input · [mannequin.png](../../../models/qwen_edit_extract_outfit/mannequin.png)

```bash
bash tianyi/platforms/MLU_590/qwen_edit_extract_outfit/run.sh \
  --image /workspace/tianyi/models/qwen_edit_extract_outfit/mannequin.png \
  --prompt 'Show the yellow shirt on a plain white background.' \
  --seed 42 --output /outputs/mockup.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) scores 50 edits with seeds 42–91. The judge receives the original instruction without the extraction prefix.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_extract_outfit
```
