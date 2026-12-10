# HiDream O1 Image Dev 2604

Load the sharded BF16 checkpoint on one A100 and use the author’s two-pass FlashAttention path. The Dev sampler uses the author’s 28 explicit timesteps, shift 1, and noise scales and clipping set to 8. The archived run used 28 steps at guidance 0, generated at 2048 × 2048, and resized the output to 512 × 512 with Lanczos. The author’s sampler adds one to each request seed for CPU noise generation. [Model](https://modelscope.cn/models/HiDream-ai/HiDream-O1-Image-Dev-2604/files?Revision=9c8580d09f0bacc2f7848732393a991157b7ebd3) · [Sampler](https://github.com/HiDream-ai/HiDream-O1-Image/blob/3237a638a5c2c7be106b0175958f4c0db8c2dfbf/models/pipeline.py) · [Configuration](config.json)

```sh
bash tianyi/models/hidream_o1_dev_2604/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hidream_o1_dev_2604/bench.png
```

GenEval accepted 80/80 single-object images and 19/20 two-object images. Mean category accuracy was **0.975**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model hidream_o1_dev_2604
```
