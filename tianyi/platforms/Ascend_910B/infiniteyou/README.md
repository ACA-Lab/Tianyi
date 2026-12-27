# InfiniteYou on Ascend 910B

The runner downloads [InfiniteYou AES Stage 2](https://huggingface.co/ByteDance/InfiniteYou), [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) and [ArcFace](https://github.com/xinntao/facexlib/releases/tag/v0.1.0).
It uses the author's portrait by default. Pass `--image` to use your own.

```bash
bash tianyi/platforms/Ascend_910B/infiniteyou/run.sh \
    --prompt "A person wearing a blue jacket in a sunlit street." --seed 42 --output /outputs/infiniteyou/portrait.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model infiniteyou
```
