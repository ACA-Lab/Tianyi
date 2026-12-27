# Diffree on Ascend 910B

Diffree predicts both the edit and its mask. The [checkpoint](https://huggingface.co/LiruiZhao/Diffree) and [CLIP tokenizer](https://huggingface.co/openai/clip-vit-large-patch14) download on first use.

```bash
bash tianyi/platforms/Ascend_910B/diffree/run.sh \
  --image /workspace/tianyi/models/diffree/castle.jpg \
  --prompt "add a stop sign" --seed 42 --output /outputs/diffree.png
```

The evaluation downloads [ImgEdit and its judge](https://huggingface.co/datasets/sysuyy/ImgEdit) and scores 50 single-turn edits.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model diffree
```
