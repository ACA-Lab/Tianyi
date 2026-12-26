# VINCIE-3B on MLU590

VINCIE edits an input image from a text instruction. The single-card BF16 entry uses the same weights, 256-pixel resolution setting, 50 Euler steps and CFG 7.5 as A100. It keeps the author's aspect-ratio resize and divisible crop. The DiT runs packed attention with PyTorch SDPA on MLU. [Checkpoint](https://huggingface.co/ByteDance-Seed/VINCIE-3B/tree/1ebf63de1f0eefbe4555efe34a730fd3ade3d56c) · [Author code](https://github.com/ByteDance-Seed/VINCIE/tree/c2f7ea1ef4ad8aaa3f02fd1bb2958c5e5bd5645b)

Example input · [castle.jpg](../../../models/vincie_3b/castle.jpg)

```bash
MLU_CARD=0 bash tianyi/platforms/MLU_590/vincie_3b/run.sh \
  --image /workspace/tianyi/models/vincie_3b/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

The evaluator generates the 50 ImgEdit cases and scores them with the original
ImgEdit v2.2 prompts.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model vincie_3b
```
