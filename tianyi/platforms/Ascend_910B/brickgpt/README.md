# BrickGPT on Ascend 910B

The first run downloads the [BrickGPT adapter](https://huggingface.co/AvaLovelace/BrickGPT)
and [Llama 3.2 1B Instruct](https://modelscope.cn/models/ModelCloud.AI/Llama3.2-1B-Instruct).

```bash
bash tianyi/platforms/Ascend_910B/brickgpt/run.sh \
    --prompt 'A circular surface supported by three robust legs beneath.' \
    --output-dir /outputs/brickgpt
```

To check validity and connectivity on 25 [StableText2Brick](https://huggingface.co/datasets/AvaLovelace/StableText2Brick) prompts, run

```bash
python3 evaluation/stable_text2brick/evaluate_ascend910b.py
```
