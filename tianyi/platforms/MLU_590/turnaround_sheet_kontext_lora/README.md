# Turnaround Sheet Kontext LoRA on MLU590

This FLUX.1 Kontext LoRA generates a sheet of views from a character illustration. It uses the complete RGB source, BF16, FlowMatch Euler with 25 steps, guidance 3.5, and a CPU seed. The output is 1024 × 512. The pinned [LoRA](https://huggingface.co/reverentelusarca/kontext-turnaround-sheet-lora-v1/tree/4604deeebcf69f30da0b785cda5ecd0337efb794) and [Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33) download on first use.

## Inference

Use a full-body illustration for the source.

Example input · [avatar.png](../../../models/turnaround_sheet_kontext_lora/avatar.png)

```bash
tianyi/platforms/MLU_590/turnaround_sheet_kontext_lora/run.sh \
  --image /workspace/tianyi/models/turnaround_sheet_kontext_lora/avatar.png \
  --prompt 'Show front, side and back views of this character.' \
  --seed 42 --output /outputs/turnaround.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model turnaround_sheet_kontext_lora
```

The 50 archived ImgEdit cases scored 0.688 on MLU590 and 0.666 on A100.
