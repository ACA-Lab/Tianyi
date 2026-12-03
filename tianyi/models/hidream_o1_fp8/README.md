# HiDream O1 Image FP8

Load the FP8 checkpoint as BF16 on one A100 and use the archived attention path with FlashAttention disabled. The full sampler uses the author’s FlowUniPC schedule and shift 3. The archived run generated 2048 × 2048 images in 50 steps with guidance 5. The author’s sampler adds one to each request seed for CPU noise generation. [Model](https://modelscope.cn/models/drbaph/HiDream-O1-Image-FP8/files?Revision=6a5276e70f621a37e88d8d1a73cf028d2f3afbc4) · [Sampler](https://github.com/HiDream-ai/HiDream-O1-Image/blob/3237a638a5c2c7be106b0175958f4c0db8c2dfbf/models/pipeline.py) · [Configuration](config.json)

```sh
bash tianyi/models/hidream_o1_fp8/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hidream_o1_fp8/bench.png
```

GenEval accepted 79/80 single-object images and 19/20 two-object images. Mean category accuracy was **0.96875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model hidream_o1_fp8
```
