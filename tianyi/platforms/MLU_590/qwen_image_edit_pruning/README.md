# Qwen-Image-Edit-Pruning on MLU590

OPPO's pruned Qwen Image Edit model edits a reference image from a text
instruction. The runner downloads the pinned 13B snapshot from Hugging Face
and uses the same four-step BF16 recipe, true CFG 1 and CPU seed as A100.
[Model weights and recipe](https://huggingface.co/OPPOer/Qwen-Image-Edit-Pruning/tree/76126935bcf30bb1a31217e186aac6caa3482a0b)

Example input · [castle.jpg](../../../models/qwen_image_edit_pruning/castle.jpg)

```bash
tianyi/platforms/MLU_590/qwen_image_edit_pruning/run.sh \
  --image /workspace/tianyi/models/qwen_image_edit_pruning/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

ImgEdit evaluates the same 50 reference images and edit instructions used on A100.
[ImgEdit protocol](../../../../evaluation/imgedit/README.md)

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_image_edit_pruning
```
