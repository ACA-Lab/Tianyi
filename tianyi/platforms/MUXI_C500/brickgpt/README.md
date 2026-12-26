# BrickGPT on MetaX C500

BrickGPT turns a text description into a brick structure in LDraw and plain text. It loads the [BrickGPT adapter](https://huggingface.co/AvaLovelace/BrickGPT/tree/19737def7bfe5950b2a466825ad7c6d74b7eafe3) and the [Llama 3.2 1B Instruct base](https://modelscope.cn/models/ModelCloud.AI/Llama3.2-1B-Instruct). Both platforms use the same model loading defaults, logit masking, temperature 0.6, top-k 20 and the author's connectivity check.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/brickgpt/run.sh \
  --prompt 'A circular surface supported by three robust legs beneath.' \
  --seed 42 --output-dir /outputs/brickgpt
```

The [StableText2Brick evaluation](../../../../evaluation/stable_text2brick/README.md) checks structure validity and connectivity across 25 test captions.

```sh
python3 -m evaluation.stable_text2brick.evaluate_MUXIC500
```
