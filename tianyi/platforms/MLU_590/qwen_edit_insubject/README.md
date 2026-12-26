# Qwen Image Edit InSubject on MLU590

InSubject 0.5 is a LoRA for editing an image while preserving the
subject's appearance. The Diffusers workflow uses Qwen Image Edit in
BF16 with a 512 × 512 center crop, 50 steps, and true CFG 4.
[Base weights](https://huggingface.co/Qwen/Qwen-Image-Edit/tree/ac7f9318f633fc4b5778c59367c8128225f1e3de) · [LoRA](https://huggingface.co/peteromallet/Qwen-Image-Edit-InSubject/tree/3d5f8a91cc7b0eaf8eee3648afd58e683b53d117)

Example input · [mannequin.png](../../../models/qwen_edit_insubject/mannequin.png)

```bash
tianyi/platforms/MLU_590/qwen_edit_insubject/run.sh \
  --image /workspace/tianyi/models/qwen_edit_insubject/mannequin.png \
  --prompt 'Make the subject wave.' \
  --seed 42 --output /outputs/edit.png
```

The evaluation uses the 50 fixed ImgEdit image and instruction pairs.
[ImgEdit protocol](../../../../evaluation/imgedit/README.md)

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_insubject
```
