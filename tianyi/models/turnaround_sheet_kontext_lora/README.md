# Turnaround Sheet Kontext LoRA

The A100 runner uses the BF16 FLUX.1 Kontext [dev] base with model CPU offload and the released LoRA. The runner passes the complete RGB fixture to the pipeline. The requested output is 1024 × 512. Sampling uses the FlowMatch Euler scheduler, 25 steps, guidance 3.5, a maximum area of 524,288 pixels, disabled automatic resizing and each fixture's CPU seed. The model and Judge both receive the original fixture instruction. [LoRA revision](https://huggingface.co/reverentelusarca/kontext-turnaround-sheet-lora-v1/tree/4604deeebcf69f30da0b785cda5ecd0337efb794) · [Base revision](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Example input · [avatar.png](avatar.png)

```sh
bash tianyi/models/turnaround_sheet_kontext_lora/run.sh \
  --image /workspace/tianyi/models/turnaround_sheet_kontext_lora/avatar.png \
  --prompt 'Show front, side and back views of this character.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model turnaround_sheet_kontext_lora
```

Archived run `M001732-edit-03` generated and scored all 50 images. Its ImgEdit Judge mean was **3.33/5 (0.666)**. The 15 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
