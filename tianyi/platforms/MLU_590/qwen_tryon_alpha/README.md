# FoxBaze Qwen Edit virtual try-on on MLU590

This Qwen Edit LoRA transfers clothing from the bottom of a reference
board onto the person at the top. The shared ComfyUI workflow uses an
FP8 backbone with BF16 compute, Euler sampling with 30 steps, and CFG 2.5.
[Author workflow and weights](https://huggingface.co/FoxBaze/Try_On_Qwen_Edit_Lora_Alpha/tree/9ddcc92b6d5e85804055d25d97e841f9b4dfc869)

Example input · [outfit-board.png](../../../models/qwen_tryon_alpha/outfit-board.png)

```bash
bash tianyi/platforms/MLU_590/qwen_tryon_alpha/run.sh \
  --image /workspace/tianyi/models/qwen_tryon_alpha/outfit-board.png \
  --prompt 'Dress the person at the top in the shirt and jeans below.' \
  --seed 42 --output /outputs/try-on.png
```

The evaluator prepares 50 fixed Fashion-TB boards and scores the
generated outfits using the ImgEdit Judge.

```bash
python3 evaluation/fashion_tb/evaluate_MLU590.py --model qwen_tryon_alpha
```
