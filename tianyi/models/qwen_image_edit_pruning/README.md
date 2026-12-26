# Qwen-Image-Edit-Pruning

M001476 uses BF16 precision and sequential CPU offload on one A100. Its pruned transformer samples with four steps and true CFG 1. The launcher selects the archived Diffusers development version with Transformers 5.8.1. [Checkpoint](https://huggingface.co/OPPOer/Qwen-Image-Edit-Pruning/tree/76126935bcf30bb1a31217e186aac6caa3482a0b) · [Diffusers revision](https://github.com/huggingface/diffusers/tree/1d5d056ecff3a8c1d887a7dd1aa66ca4a0323458)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/qwen_image_edit_pruning/run.sh \
  --image /workspace/tianyi/models/qwen_image_edit_pruning/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate.py --model qwen_image_edit_pruning
```

The archived ImgEdit-Bench run scored 50 original instructions using seeds 42–91. The judge mean was **3.55/5 = 0.71**, including 17 responses with a score-order violation. [Evaluation protocol](../../../evaluation/imgedit/README.md)
