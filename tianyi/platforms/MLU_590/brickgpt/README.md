# BrickGPT on MLU590

[BrickGPT](https://github.com/AvaLovelace1/BrickGPT) turns a text description into a three-dimensional brick structure. The first run downloads the [BrickGPT adapter](https://huggingface.co/AvaLovelace/BrickGPT) from Hugging Face and the [Llama 3.2 1B Instruct base](https://modelscope.cn/models/ModelCloud.AI/Llama3.2-1B-Instruct) from ModelScope.

## Inference

```bash
bash tianyi/platforms/MLU_590/brickgpt/run.sh \
  --prompt 'A circular surface supported by three robust legs beneath.' \
  --seed 42 --output-dir /outputs/brickgpt
```

Open `outputs/brickgpt/generated.ldr` in an LDraw viewer. The same directory contains the brick list in `generated.txt`. The language model runs in FP32 on MLU590. The sampler uses the A100 Philox sequence to choose among the unmasked tokens.

## Evaluation

```bash
python3 evaluation/stable_text2brick/evaluate_MLU590.py --model brickgpt
```

The benchmark selects the same 25 [StableText2Brick](https://huggingface.co/datasets/AvaLovelace/StableText2Brick) test captions and seeds 42–66 as A100. It checks bounds, collisions, floating bricks and connectivity. All 25 structures passed on both platforms. This test uses the author's connectivity check without the Gurobi stability solver.
