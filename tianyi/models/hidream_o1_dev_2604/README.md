# HiDream O1 Image Dev 2604

Load the sharded BF16 checkpoint on one A100 and use the author’s two-pass FlashAttention path. The Dev sampler uses 28 timesteps, guidance 0, shift 1, and noise scales and clipping set to 8. Its CPU noise generator adds one to each request seed. The pipeline generates a native 2048 × 2048 image and resizes it to the 512 × 512 evaluation size with Lanczos. [Model](https://modelscope.cn/models/HiDream-ai/HiDream-O1-Image-Dev-2604/files?Revision=9c8580d09f0bacc2f7848732393a991157b7ebd3) · [Sampler](https://github.com/HiDream-ai/HiDream-O1-Image/blob/3237a638a5c2c7be106b0175958f4c0db8c2dfbf/models/pipeline.py) · [Configuration](config.json)

```sh
bash tianyi/models/hidream_o1_dev_2604/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hidream_o1_dev_2604/bench.png
```

GenEval accepted 80/80 single-object images and 19/20 two-object images. Mean category accuracy was **0.975**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model hidream_o1_dev_2604
```
