# HiDream O1 Image Dev FP8

Load the FP8 checkpoint as BF16 on one A100 and use the archived attention path with FlashAttention disabled. The Dev sampler uses the author’s 28 explicit timesteps, shift 1, and noise scales and clipping set to 8. The archived run used guidance 0 and resized native 2048 × 2048 images to 1024 × 1024 with Lanczos. The author’s sampler adds one to each request seed for CPU noise generation. [Model](https://modelscope.cn/models/drbaph/HiDream-O1-Image-Dev-FP8/files?Revision=6cfc7861f1e3cfbf22e1eb2f2619005fe9bac0a7) · [Sampler](https://github.com/HiDream-ai/HiDream-O1-Image/blob/3237a638a5c2c7be106b0175958f4c0db8c2dfbf/models/pipeline.py) · [Configuration](config.json)

```sh
bash tianyi/models/hidream_o1_dev_fp8/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hidream_o1_dev_fp8/bench.png
```

GenEval accepted 80/80 single-object images and 19/20 two-object images. Mean category accuracy was **0.975**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model hidream_o1_dev_fp8
```
