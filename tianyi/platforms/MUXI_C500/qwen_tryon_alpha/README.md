# FoxBaze Qwen Edit virtual try-on on MetaX C500

FoxBaze's LoRA uses Qwen Image Edit to dress the person at the top of a
reference board in the clothes shown below. Both platforms use the same
FP8 backbone and text encoder, BF16 VAE, LoRA strength 1, flow shift 3
and CFGNorm strength 1. The workflow resizes the board to 832 × 1248 and
uses 30 Euler steps, the simple schedule and CFG 2.5.
[Author's workflow and weights](https://huggingface.co/FoxBaze/Try_On_Qwen_Edit_Lora_Alpha/tree/9ddcc92b6d5e85804055d25d97e841f9b4dfc869)

From the repository root, use the shared C500 image. Give the launcher a
single RGB board with the person above the top and bottom garments.
The first run downloads the pinned weights from Hugging Face.

Example input · [outfit-board.png](../../../models/qwen_tryon_alpha/outfit-board.png)

```sh
bash tianyi/platforms/MUXI_C500/qwen_tryon_alpha/run.sh \
  --image /workspace/tianyi/models/qwen_tryon_alpha/outfit-board.png \
  --prompt 'Dress the person at the top in the shirt and jeans below.' \
  --seed 42 --output /outputs/try-on.png
```

The evaluator builds the 50 Fashion-TB boards and uses the same prompts,
seeds and Judge rubric as A100. The mean normalized Judge score was
0.686 on A100 and 0.696 on C500.
[Fashion-TB dataset and scoring](../../../../evaluation/fashion_tb/README.md)

```sh
python3 -m evaluation.fashion_tb.evaluate_MUXIC500 --model qwen_tryon_alpha
```
